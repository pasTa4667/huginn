"""Mask labels: which snapshot images the teacher may label, and why the others may not.

``eligible_sources`` lists a snapshot's unique (first path per SHA-256), decodable
images, sorted by SHA-256. Every image left out gets a reason:

- ``frozen``: sampled into the frozen background set (its ``eval_hashes``, accepted or
  not), so never labelled, trained on or used for selection;
- ``undecodable``: the shared full decode (``background.decode_full``) or the v1 preview
  fails;
- ``frozen_near_duplicate``: dHash-v1 of the v1 preview, normal or mirrored, within
  Hamming 4 of an accepted frozen image (as in ``dataset.py``).

Images in the orientation or usability test split, found through the usability run's
manifest, stay in but are marked ``train_excluded``: they may go to validation, never to
train. Near-duplicate groups among eligible images (the union of all dHash pairs) are
recorded for the split step. The snapshot, the frozen set and the run are only read.

``run_teacher`` labels every eligible image with the teacher, exactly as the frozen
references were made, in one or more sessions (see its docstring).

``prepare_review`` turns a finished run into a review batch: label choice, automatic
checks, train/validation splits, sheets and a blank review.csv.

``apply_agent_review`` writes the agent's first pass into it. Once a human has checked
every row, ``freeze_dataset`` publishes the label masks without the rejected ones, the
look-alikes of frozen test images and the images without a vehicle.
"""

import csv
import dataclasses
import fcntl
import hashlib
import json
import os
import random
import shutil
import time
from collections import Counter
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps

from . import background
from .background import decode_full
from .background_eval import (
    EDGE_BAND,
    MAX_LEAKAGE,
    MIN_GROUP_IOU,
    _new_id,
    _write_csv,
    background_leakage,
    iou,
    load_frozen_set,
    write_sheets,
)
from .dataset import _dhash, _snapshot_bytes
from .images import decode_image
from .source import _code_provenance, _publish, _safe_absolute, _sha256
from .usability_data import _orientation_splits, _snapshot_inventory, check_human
from .usability_synthetic import Source

NEAR_DUPLICATE = 4  # dHash-v1 Hamming distance, normal or mirrored
REASONS = ("undecodable", "frozen", "frozen_near_duplicate")
TEST_SPLITS = ("orientation", "usability")


@dataclass(frozen=True)
class Eligibility:
    """Eligible rows, excluded rows with reasons, near-duplicate groups and counts."""

    eligible: list[dict]
    excluded: list[dict]
    groups: list[list[str]]
    counts: dict


def _hashes(preview: Image.Image) -> tuple[int, int]:
    """dHash-v1 of the v1 preview, normal and mirrored."""
    return _dhash(preview), _dhash(preview.transpose(Image.Transpose.FLIP_LEFT_RIGHT))


def _checked(directory: Path, name: str, expected: str) -> Path:
    path = directory / name
    if _sha256(path) != expected:
        raise ValueError(f"checksum mismatch: {path}")
    return path


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _usability_examples(run: Path) -> tuple[dict, list[dict]]:
    """A usability run's manifest and the examples of the dataset it was trained on."""
    manifest = _read(run / "manifest.json")
    if manifest.get("kind") != "usability-run":
        raise ValueError(f"not a usability run: {run}")
    dataset = _safe_absolute(manifest["dataset_path"])
    dataset_manifest = _read(
        _checked(dataset, "manifest.json", manifest["dataset_manifest_sha256"])
    )
    if dataset_manifest.get("kind") != "usability-dataset":
        raise ValueError(f"not a usability dataset: {dataset}")
    return manifest, _read(_checked(dataset, "examples.json", dataset_manifest["examples_sha256"]))


def tested_images(usability_run: str | Path) -> dict[str, list[str]]:
    """SHA-256 → the test splits it is in (orientation, usability), via the run's manifest."""
    manifest, examples = _usability_examples(_safe_absolute(usability_run))
    orientation_run = _safe_absolute(manifest["orientation_run_path"])
    run_manifest = _read(
        _checked(orientation_run, "manifest.json", manifest["orientation_manifest_sha256"])
    )
    orientation = _safe_absolute(run_manifest["dataset_path"])
    checksums = _read(
        _checked(orientation, "manifest.json", run_manifest["dataset_manifest_sha256"])
    )["file_sha256"]
    for name in ("examples.json", "splits.json"):
        _checked(orientation, name, checksums[name])
    tested = {
        "orientation": {
            s for s, split in _orientation_splits(orientation).items() if split == "test"
        },
        "usability": {row["sha256"] for row in examples if row["split"] == "test"},
    }
    return {
        sha: [name for name in TEST_SPLITS if sha in tested[name]]
        for sha in sorted(set().union(*tested.values()))
    }


def near_duplicate_groups(
    names: list[str],
    hashes: list[tuple[int, int]],
    same: Callable[[int, int], bool] | None = None,
) -> list[list[str]]:
    """Union of all near-duplicate pairs (normal vs normal or mirrored); groups of 2+, sorted.

    ``same(i, j)``, if given, must also hold for a pair to count.
    """
    normal = np.array([h[0] for h in hashes], dtype=np.uint64)
    mirrored = np.array([h[1] for h in hashes], dtype=np.uint64)
    parent = list(range(len(names)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(names) - 1):
        distance = np.minimum(
            np.bitwise_count(normal[i] ^ normal[i + 1 :]),
            np.bitwise_count(normal[i] ^ mirrored[i + 1 :]),
        )
        for j in i + 1 + np.flatnonzero(distance <= NEAR_DUPLICATE):
            if same is None or same(i, int(j)):
                parent[find(int(j))] = find(i)
    members: dict[int, list[str]] = {}
    for i, name in enumerate(names):
        members.setdefault(find(i), []).append(name)
    return sorted(sorted(group) for group in members.values() if len(group) > 1)


def _nearest(frozen: list[tuple[str, int]], normal: int, mirrored: int) -> dict | None:
    """The closest accepted frozen image within the near-duplicate distance, if any."""
    best = None
    for name, reference in frozen:
        plain, flipped = (reference ^ normal).bit_count(), (reference ^ mirrored).bit_count()
        distance = min(plain, flipped)
        if distance <= NEAR_DUPLICATE and (best is None or distance < best["distance"]):
            best = {"match": name, "distance": distance, "mirrored": flipped < plain}
    return best


def eligible_sources(
    snapshot: str | Path, frozen_set: str | Path, usability_run: str | Path
) -> Eligibility:
    """List the snapshot's eligible images with reasons for the rest (see module docstring)."""
    snapshot, frozen_set = _safe_absolute(snapshot), _safe_absolute(frozen_set)
    _, unique = _snapshot_inventory(snapshot)
    frozen_manifest, items = load_frozen_set(frozen_set)
    frozen_hashes = set(frozen_manifest["eval_hashes"]) | {item["sha256"] for item in items}
    frozen = [
        (item["name"], _dhash(decode_image(frozen_set / "images" / item["name"])))
        for item in sorted(items, key=lambda item: item["name"])
    ]
    tested = tested_images(usability_run)
    eligible, excluded, hashes = [], [], []
    for sha in sorted(unique):
        row = unique[sha]
        base = {
            "name": f"{sha[:16]}{PurePosixPath(row['path']).suffix.lower()}",
            "sha256": sha,
            "path": row["path"],
        }
        if sha in frozen_hashes:
            excluded.append({**base, "reason": "frozen"})
            continue
        raw = _snapshot_bytes(snapshot, row)
        try:
            image = decode_full(raw)
            normal, mirrored = _hashes(decode_image(raw))
        except ValueError as exc:
            excluded.append({**base, "reason": "undecodable", "detail": str(exc).split(": ")[0]})
            continue
        match = _nearest(frozen, normal, mirrored)
        if match:
            excluded.append({**base, "reason": "frozen_near_duplicate", **match})
            continue
        splits = tested.get(sha, [])
        eligible.append(
            {
                **base,
                "width": image.width,
                "height": image.height,
                "train_excluded": bool(splits),
                "test_splits": splits,
            }
        )
        hashes.append((normal, mirrored))
    groups = near_duplicate_groups([row["sha256"] for row in eligible], hashes)
    group_of = {sha: group[0] for group in groups for sha in group}
    for row in eligible:
        row["group"] = group_of.get(row["sha256"], row["sha256"])
    counts = {
        "unique": len(unique),
        "eligible": len(eligible),
        "train_excluded": sum(row["train_excluded"] for row in eligible),
        "test_split": {
            name: sum(name in row["test_splits"] for row in eligible) for name in TEST_SPLITS
        },
        "excluded": {reason: sum(r["reason"] == reason for r in excluded) for reason in REASONS},
        "near_duplicate_groups": len(groups),
    }
    return Eligibility(eligible, excluded, groups, counts)


# --- teacher run ------------------------------------------------------------------

TEACHER_ROOT = "data/vehicles/mask/teacher"
UNFINISHED = ".unfinished"
TEACHER_RULE = "combine_alpha(teacher(flatten_on_white(image)), image), one PNG per SHA-256"
MIN_RUNTIME_IOU = 0.99  # every CoreML mask against the CPU's
MIN_RUNTIME_SPEEDUP = 2.0


@dataclass(frozen=True)
class TeacherSession:
    """One session's outcome: ``path`` is the published run once ``finished``."""

    teacher_id: str
    path: Path
    finished: bool
    done: int
    total: int
    stop: str  # "finished", "limit" or the reason ``should_stop`` returned


def _json_bytes(value) -> bytes:
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()


def _append(path: Path, value: dict) -> None:
    """Append one JSON line and make it durable before the next image starts."""
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _now() -> str:
    return datetime.now(UTC).isoformat()


@contextmanager
def _locked(work: Path):
    """Hold an exclusive lock on an unfinished run for one session."""
    with (work / ".lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"teacher run in use by another session: {work}") from exc
        yield


def teacher_identity() -> dict:
    """The teacher's weights file and SHA-256 (downloads ~1 GB once)."""
    path = background.model_path(background.TEACHER)
    return {"teacher_file": path.name, "teacher_sha256": _sha256(path)}


def _check_teacher(frozen_set: Path, teacher: dict) -> None:
    expected = _read(frozen_set / "manifest.json").get("teacher_sha256")
    if teacher["teacher_sha256"] != expected:
        raise ValueError(
            f"teacher {teacher['teacher_sha256']} differs from the frozen set's "
            f"references ({expected}); masks must be made exactly as they were"
        )


def _settings(snapshot, frozen_set, usability_run, threads, runtime, teacher, eligibility):
    """Everything that decides a mask; every session of a run must agree on it."""
    return {
        "teacher": background.TEACHER,
        **teacher,
        "runtime": runtime,
        "threads": threads,
        "snapshot": str(snapshot),
        "snapshot_manifest_sha256": _sha256(snapshot / "manifest.json"),
        "frozen_set": str(frozen_set),
        "frozen_manifest_sha256": _sha256(frozen_set / "manifest.json"),
        "usability_run": str(usability_run),
        "usability_manifest_sha256": _sha256(usability_run / "manifest.json"),
        "eligibility_sha256": hashlib.sha256(eligibility).hexdigest(),
    }


def _finished_masks(work: Path, eligible: set[str]) -> dict[str, dict]:
    """Progress lines whose masks are intact; a torn last line is dropped (redone)."""
    path = work / "progress.jsonl"
    raw = path.read_bytes() if path.exists() else b""
    end = raw.rfind(b"\n") + 1
    if end != len(raw):
        with path.open("r+b") as stream:
            stream.truncate(end)
    done = {}
    for line in raw[:end].splitlines():
        row = json.loads(line)
        sha = row["sha256"]
        if sha not in eligible or sha in done:
            raise ValueError(f"unexpected progress line: {sha}")
        mask = work / "masks" / f"{sha}.png"
        if not mask.is_file() or _sha256(mask) != row["mask_sha256"]:
            raise ValueError(f"mask checksum mismatch: {mask.name}")
        done[sha] = row
    return done


def _save_mask(mask: Image.Image, target: Path) -> str:
    """Write to a temporary file, make it durable, then rename into place."""
    staged = target.with_name(f".{target.name}.partial")
    with staged.open("wb") as stream:
        mask.save(stream, format="PNG")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(staged, target)
    return _sha256(target)


def _sessions(work: Path, progress: list[dict]) -> list[dict]:
    """Per-session record; a killed session has no stop line and ends at its last image."""
    events = _lines(work / "sessions.jsonl")
    sessions = []
    for start in (e for e in events if e["event"] == "start"):
        number = start["session"]
        rows = [row for row in progress if row["session"] == number]
        stop = next((e for e in events if e["event"] == "stop" and e["session"] == number), None)
        sessions.append(
            {
                "session": number,
                "started_at": start["started_at"],
                "ended_at": stop["ended_at"]
                if stop
                else max([start["started_at"], *(row["finished_at"] for row in rows)]),
                "images": len(rows),
                "seconds": round(sum(row["seconds"] for row in rows), 3),
                "stop": stop["stop"] if stop else None,
                "code_revision": start["code_revision"],
                "code_dirty": start["code_dirty"],
            }
        )
    return sessions


def _timing(seconds: list[float]) -> dict:
    values = np.array(seconds, dtype=np.float64)
    return {
        "seconds": float(values.sum()),
        "per_image_mean": float(values.mean()),
        "per_image_p50": float(np.percentile(values, 50)),
        "per_image_p95": float(np.percentile(values, 95)),
        "per_image_max": float(values.max()),
    }


def _finish(work: Path, destination: Path, config: dict, eligibility: dict) -> None:
    """Write labels and the checksummed manifest, then publish atomically."""
    progress = {row["sha256"]: row for row in _lines(work / "progress.jsonl")}
    labels = [
        {
            "name": row["name"],
            "sha256": row["sha256"],
            "mask": f"{row['sha256']}.png",
            "mask_sha256": progress[row["sha256"]]["mask_sha256"],
            "seconds": progress[row["sha256"]]["seconds"],
            "session": progress[row["sha256"]]["session"],
        }
        for row in eligibility["eligible"]
    ]
    (work / "labels.json").write_bytes(_json_bytes(labels))
    files = ("config.json", "eligibility.json", "labels.json", "progress.jsonl", "sessions.jsonl")
    spec = background.model_spec(background.TEACHER, role="teacher")
    manifest = {
        "format_version": 1,
        "kind": "mask-teacher",
        "teacher_id": config["teacher_id"],
        "created_at": config["created_at"],
        "finished_at": _now(),
        **config["settings"],
        "teacher_licence": spec.licence,
        "rule": TEACHER_RULE,
        "counts": eligibility["counts"],
        "masks": len(labels),
        "timing": _timing([row["seconds"] for row in labels]),
        "sessions": _sessions(work, list(progress.values())),
        "file_sha256": {name: _sha256(work / name) for name in files},
        **_code_provenance(),
    }
    (work / "manifest.json").write_bytes(_json_bytes(manifest))
    (work / ".lock").unlink()
    _publish(work, destination)


def run_teacher(
    snapshot: str | Path | None = None,
    frozen_set: str | Path | None = None,
    usability_run: str | Path | None = None,
    *,
    threads: int | None = None,
    runtime: str | None = None,
    resume: str | None = None,
    output_root: str | Path = TEACHER_ROOT,
    limit: int | None = None,
    should_stop: Callable[[], str | None] | None = None,
    remover=None,
    teacher: dict | None = None,
    log: Callable[[str], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> TeacherSession:
    """Run one session of a teacher run: a new one, or ``resume`` an unfinished one.

    An unfinished run lives in ``<output_root>/.unfinished/<id>/``: ``config.json`` (the
    settings), ``eligibility.json``, ``masks/<sha256>.png``, ``progress.jsonl`` (one line
    per finished image) and ``sessions.jsonl``. A resume recomputes the settings and
    refuses any difference, checks every finished mask, then labels the rest. When all
    are done, ``labels.json`` and the manifest are written and the directory is published
    as ``<output_root>/<id>/``. ``remover`` and ``teacher`` replace the real teacher in
    tests; ``should_stop`` is asked before each image and ends the session cleanly.
    """
    root = _safe_absolute(output_root)
    if resume is None:
        if None in (snapshot, frozen_set, usability_run):
            raise ValueError("a new teacher run needs a snapshot, --exclude and --usability-run")
        teacher_id, config = _new_id()[1], None
        work = root / UNFINISHED / teacher_id
    else:
        teacher_id, work = resume, root / UNFINISHED / resume
        if (root / resume).exists():
            raise ValueError(f"teacher run already finished: {root / resume}")
        if not (work / "config.json").is_file():
            raise ValueError(f"unknown teacher run: {resume}")
        config = _read(work / "config.json")
        first = config["settings"]
        snapshot = snapshot or first["snapshot"]
        frozen_set = frozen_set or first["frozen_set"]
        usability_run = usability_run or first["usability_run"]
        threads = threads or first["threads"]
        runtime = runtime or first["runtime"]
    threads, runtime = threads or 8, runtime or "cpu"
    background.providers(runtime)
    snapshot, frozen_set = _safe_absolute(snapshot), _safe_absolute(frozen_set)
    usability_run = _safe_absolute(usability_run)
    if teacher is None:
        teacher = teacher_identity()
    _check_teacher(frozen_set, teacher)
    eligibility = eligible_sources(snapshot, frozen_set, usability_run)
    eligibility_raw = _json_bytes(dataclasses.asdict(eligibility))
    settings = _settings(
        snapshot, frozen_set, usability_run, threads, runtime, teacher, eligibility_raw
    )
    if config is None:
        # Load the teacher before creating anything, so a failed start leaves no run.
        if remover is None:
            remover = background.create_remover(background.TEACHER, threads, runtime)
        config = {"teacher_id": teacher_id, "created_at": _now(), "settings": settings}
        (work / "masks").mkdir(parents=True)
        (work / "eligibility.json").write_bytes(eligibility_raw)
        (work / "config.json").write_bytes(_json_bytes(config))
    with _locked(work):
        changed = [key for key in settings if settings[key] != config["settings"].get(key)]
        if changed:
            raise ValueError(f"settings differ from the first session: {', '.join(changed)}")
        eligible = eligibility.eligible
        done = _finished_masks(work, {row["sha256"] for row in eligible})
        if remover is None:  # a resume: load the teacher once the run is known to match
            remover = background.create_remover(background.TEACHER, threads, runtime)
        _, unique = _snapshot_inventory(snapshot)
        session = 1 + sum(e["event"] == "start" for e in _lines(work / "sessions.jsonl"))
        _append(
            work / "sessions.jsonl",
            {"event": "start", "session": session, "started_at": _now(), **_code_provenance()},
        )
        stop, count, spent = "finished", 0, 0.0
        for row in (row for row in eligible if row["sha256"] not in done):
            if limit is not None and count >= limit:
                stop = "limit"
                break
            if should_stop is not None and (reason := should_stop()):
                stop = reason
                break
            start = clock()
            image = decode_full(_snapshot_bytes(snapshot, unique[row["sha256"]]))
            mask = background.model_mask(image, remover)
            mask_sha = _save_mask(mask, work / "masks" / f"{row['sha256']}.png")
            seconds = clock() - start
            _append(
                work / "progress.jsonl",
                {
                    "sha256": row["sha256"],
                    "mask_sha256": mask_sha,
                    "seconds": round(seconds, 4),
                    "session": session,
                    "finished_at": _now(),
                },
            )
            count, spent = count + 1, spent + seconds
            if log is not None:
                left = len(eligible) - len(done) - count
                log(
                    f"{len(done) + count}/{len(eligible)} {row['name']} {seconds:.1f} s; "
                    f"about {left * spent / count / 3600:.1f} h left"
                )
        _append(
            work / "sessions.jsonl",
            {
                "event": "stop",
                "session": session,
                "ended_at": _now(),
                "stop": stop,
                "images": count,
            },
        )
        total, finished = len(eligible), len(done) + count == len(eligible)
        if finished:
            _finish(work, root / teacher_id, config, _read(work / "eligibility.json"))
    path = root / teacher_id if finished else work
    return TeacherSession(teacher_id, path, finished, len(done) + count, total, stop)


def load_teacher_run(path: str | Path) -> tuple[dict, list[dict], dict]:
    """Manifest, labels and eligibility of a finished run, verifying every checksum."""
    path = _safe_absolute(path)
    manifest_path = path / "manifest.json"
    if path.parent.name == UNFINISHED or not manifest_path.is_file():
        raise ValueError(f"not a finished teacher run: {path}")
    manifest = _read(manifest_path)
    if manifest.get("kind") != "mask-teacher":
        raise ValueError(f"not a finished teacher run: {path}")
    for name, checksum in manifest["file_sha256"].items():
        _checked(path, name, checksum)
    labels = _read(path / "labels.json")
    for row in labels:
        _checked(path / "masks", row["mask"], row["mask_sha256"])
    return manifest, labels, _read(path / "eligibility.json")


# --- review batch: rules --------------------------------------------------------------

VEHICLE = 128  # alpha at least this is vehicle, as in ``background_eval.iou``
SOLID_ALPHA = 250  # the label's solid body, windows included; soft edges are below
FULL_FRAME = 0.95  # share of the image
MANY_BORDERS = 3
CHECKS = ("empty", "full_frame", "borders")
OUTLINE_SIZE = (112, 112)  # half the model's padded input
VALIDATION_SHARE = 0.15
SPLITS = ("train", "validation")


def mask_checks(alpha: Image.Image) -> dict:
    """Coverage, touched image borders and the automatic checks a label mask fails."""
    vehicle = np.asarray(alpha) >= VEHICLE
    coverage = float(vehicle.mean())
    edges = (vehicle[0], vehicle[-1], vehicle[:, 0], vehicle[:, -1])
    borders = sum(bool(edge.any()) for edge in edges)
    failed = (coverage == 0, coverage >= FULL_FRAME, borders >= MANY_BORDERS)
    return {
        "coverage": coverage,
        "borders": borders,
        "checks": [name for name, hit in zip(CHECKS, failed, strict=True) if hit],
    }


def choose_label(image: Image.Image, mask: Image.Image) -> tuple[Image.Image, str]:
    """The label alpha and where it comes from: ``real_alpha`` or ``teacher``.

    A clean cutout's own alpha is exact, but many carry a ground shadow in it. So it is
    used only if it stays within the leakage bar around the teacher's body mask. The
    teacher's mask never exceeds the original alpha, so it keeps those edges as well.
    """
    alpha = image.getchannel("A")
    if (
        Source("", "", image).clean_alpha
        and background_leakage(alpha, mask, EDGE_BAND) <= MAX_LEAKAGE
    ):
        return alpha, "real_alpha"
    return mask, "teacher"


def outline(mask: Image.Image, size: tuple[int, int] = OUTLINE_SIZE) -> np.ndarray:
    """The mask in the model's padded square frame, reduced, to compare outlines."""
    return np.asarray(ImageOps.pad(mask, size, method=Image.Resampling.BOX, color=0))


def same_outline(a: np.ndarray, b: np.ndarray) -> bool:
    """The two vehicles have one outline, normal or mirrored: IoU as for a passing mask."""
    return max(iou(a, b), iou(a, b[:, ::-1])) >= MIN_GROUP_IOU


def assign_splits(rows: list[dict], seed: int) -> dict[str, str]:
    """SHA-256 → ``train`` or ``validation``, whole groups only.

    A group with a ``train_excluded`` image goes to validation. Seeded further groups
    follow while they fit into validation's share; the rest is train.
    """
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["group"], []).append(row)
    validation = {
        name for name, group in groups.items() if any(row["train_excluded"] for row in group)
    }
    size = sum(len(groups[name]) for name in validation)
    free = sorted(groups.keys() - validation)
    random.Random(seed).shuffle(free)
    for name in free:
        if size + len(groups[name]) <= round(VALIDATION_SHARE * len(rows)):
            validation.add(name)
            size += len(groups[name])
    return {row["sha256"]: SPLITS[row["group"] in validation] for row in rows}


# --- review batch: prepare ------------------------------------------------------------

LABELING_ROOT = "data/vehicles/mask/labeling"
REVIEW_GUIDE = Path(__file__).resolve().parents[3] / "docs" / "vehicle-mask-review-guide.md"
SAMPLE = 200
MAX_FLAGGED = 300  # above this, a seeded part of the flagged masks is reviewed
REVIEW_FIELDS = (
    "row",
    "name",
    "sha256",
    "label_source",
    "checks",
    "status",
    "reason",
    "agent_status",
    "agent_reason",
    "annotator",
    "checked_by",
    "checked_at",
)
REVIEW_CONTEXT = REVIEW_FIELDS[: REVIEW_FIELDS.index("status")]


def _review_context(row: dict) -> dict:
    """The review.csv columns that identify a label; a reviewer never edits them."""
    return {**{key: str(row[key]) for key in REVIEW_CONTEXT}, "checks": " ".join(row["checks"])}


def label_path(batch: Path, manifest: dict, row: dict) -> Path:
    """A label's mask file: real alphas are in the batch, teacher masks stay in their run."""
    root = batch if row["label_source"] == "real_alpha" else Path(manifest["teacher_run"])
    return root / "masks" / row["mask"]


def _open_mask(path: Path) -> Image.Image:
    with Image.open(path) as stored:
        return stored.convert("L")


def _batch_counts(rows: list[dict]) -> dict:
    flagged = [row for row in rows if row["checks"]]
    splits = {}
    for split in SPLITS:
        part = [row for row in rows if row["split"] == split]
        splits[split] = {
            "images": len(part),
            "groups": len({row["group"] for row in part}),
            "train_excluded": sum(row["train_excluded"] for row in part),
            "real_alpha": sum(row["label_source"] == "real_alpha" for row in part),
            "flagged": sum(bool(row["checks"]) for row in part),
        }
    sources = [row["label_source"] for row in rows]
    return {
        "images": len(rows),
        "label_sources": {name: sources.count(name) for name in ("real_alpha", "teacher")},
        "checks": {name: sum(name in row["checks"] for row in rows) for name in CHECKS},
        "splits": splits,
        "review": {
            "rows": sum(row["row"] is not None for row in rows),
            "sampled": sum(row["sampled"] for row in rows),
            "flagged": len(flagged),
            "flagged_reviewed": sum(row["row"] is not None for row in flagged),
        },
    }


def prepare_review(
    teacher_run: str | Path,
    *,
    sample: int = SAMPLE,
    seed: int = 42,
    output_root: str | Path = LABELING_ROOT,
) -> Path:
    """Turn a finished teacher run into a review batch; the run is only read.

    Publishes ``labels.json`` (every image: label source, mask, checks, group, split and
    its review row, if any), ``masks/`` (real alphas only, see ``label_path``), numbered
    ``sheets/``, a blank ``review.csv``, the review guide and a manifest. The review holds
    every flagged mask (at most ``MAX_FLAGGED``) and a seeded sample of all images.

    Groups are the run's near-duplicates that also share an outline. The recorded dHash
    groups are only good enough to keep images away from the frozen set: different cars
    in the same pose chain into one group of thousands.
    """
    run, root = _safe_absolute(teacher_run), _safe_absolute(output_root)
    teacher, labels, eligibility = load_teacher_run(run)
    snapshot = _safe_absolute(teacher["snapshot"])
    for other in (run, snapshot):
        if root == other or root in other.parents or other in root.parents:
            raise ValueError(f"input and output trees overlap: {other}")
    _checked(snapshot, "manifest.json", teacher["snapshot_manifest_sha256"])
    _, unique = _snapshot_inventory(snapshot)
    masks = {row["sha256"]: row for row in labels}

    created, batch_id = _new_id()
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=root) as temporary:
        staged = Path(temporary) / "batch"
        (staged / "masks").mkdir(parents=True)
        rows, hashes, outlines = [], [], []
        for source in eligibility["eligible"]:
            sha = source["sha256"]
            raw = _snapshot_bytes(snapshot, unique[sha])
            mask = _open_mask(run / "masks" / masks[sha]["mask"])
            label, label_source = choose_label(decode_full(raw), mask)
            file, checksum = masks[sha]["mask"], masks[sha]["mask_sha256"]
            if label_source == "real_alpha":
                label.save(staged / "masks" / file)
                checksum = _sha256(staged / "masks" / file)
            rows.append(
                {
                    **{key: source[key] for key in ("name", "sha256", "path", "width", "height")},
                    "label_source": label_source,
                    "mask": file,
                    "mask_sha256": checksum,
                    **mask_checks(label),
                    "train_excluded": source["train_excluded"],
                }
            )
            hashes.append(_hashes(decode_image(raw)))
            outlines.append(outline(mask))
        groups = near_duplicate_groups(
            [row["sha256"] for row in rows],
            hashes,
            lambda i, j: same_outline(outlines[i], outlines[j]),
        )
        group_of = {sha: group[0] for group in groups for sha in group}
        for row in rows:
            row["group"] = group_of.get(row["sha256"], row["sha256"])
        splits = assign_splits(rows, seed)

        chosen = random.Random(seed)
        sampled = chosen.sample(rows, min(sample, len(rows)))
        flagged = [row for row in rows if row["checks"]]
        if len(flagged) > MAX_FLAGGED:
            flagged = chosen.sample(flagged, MAX_FLAGGED)
        names = {row["name"] for row in sampled}
        pool = flagged + [row for row in sampled if row not in flagged]
        numbers = {row["name"]: number for number, row in enumerate(pool, start=1)}
        for row in rows:
            row["split"] = splits[row["sha256"]]
            row["sampled"] = row["name"] in names
            row["row"] = numbers.get(row["name"])

        manifest = {
            "format_version": 1,
            "kind": "mask-review-batch",
            "batch_id": batch_id,
            "created_at": created.isoformat(),
            "teacher_run": str(run),
            "teacher_manifest_sha256": _sha256(run / "manifest.json"),
            "snapshot": str(snapshot),
            "snapshot_manifest_sha256": teacher["snapshot_manifest_sha256"],
            "seed": seed,
            "rules": {
                "checks": (
                    f"vehicle is alpha >= {VEHICLE}; empty: none; full_frame: >= "
                    f"{FULL_FRAME:.0%} of the image; borders: touches {MANY_BORDERS} or more"
                ),
                "label": (
                    f"the clean cutout's own alpha if at most {MAX_LEAKAGE:.1%} of the "
                    f"background beyond {EDGE_BAND} px of the teacher's mask is visible in "
                    "it, else the teacher's mask"
                ),
                "groups": (
                    f"dHash-v1 within {NEAR_DUPLICATE} and teacher masks in the padded "
                    f"frame with IoU >= {MIN_GROUP_IOU}, normal or mirrored; union of pairs"
                ),
                "splits": (
                    "groups with a train_excluded image are validation; seeded groups fill "
                    f"it up to {VALIDATION_SHARE:.0%}; the rest is train"
                ),
            },
            "counts": _batch_counts(rows),
            **_code_provenance(),
        }
        items = []
        for row in pool:
            alpha = _open_mask(label_path(staged, manifest, row))
            text = (
                f"{row['row']}  {row['name']}  {row['width']}x{row['height']}  "
                f"{row['label_source']}  {' '.join(row['checks'])}"
            )
            image = decode_full(_snapshot_bytes(snapshot, unique[row["sha256"]]))
            items.append((text, image, alpha))
        write_sheets(items, staged / "sheets")
        _write_csv(staged / "review.csv", REVIEW_FIELDS, map(_review_context, pool))
        guide = REVIEW_GUIDE.read_bytes()
        (staged / "review-guide.md").write_bytes(guide)
        (staged / "labels.json").write_bytes(_json_bytes(rows))
        manifest["guide_sha256"] = hashlib.sha256(guide).hexdigest()
        manifest["file_sha256"] = {"labels.json": _sha256(staged / "labels.json")}
        (staged / "manifest.json").write_bytes(_json_bytes(manifest))
        destination = root / batch_id
        _publish(staged, destination)
    return destination


# --- agent review ---------------------------------------------------------------------

STATUSES = ("accepted", "rejected")
REJECT_REASONS = ("missing_part", "shadow", "background", "edge", "no_vehicle")


def read_review(batch: Path) -> list[dict]:
    with (batch / "review.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, restval="")
        if tuple(reader.fieldnames or ()) != REVIEW_FIELDS:
            raise ValueError(f"review.csv must have the columns {', '.join(REVIEW_FIELDS)}")
        return list(reader)


def check_decision(status: str, reason: str) -> None:
    """One review decision is consistent: a known status, and a known reason iff rejected."""
    if status not in STATUSES:
        raise ValueError(f"unknown status {status!r}")
    if status == "rejected" and reason not in REJECT_REASONS:
        raise ValueError(f"rejected needs one of the reasons {', '.join(REJECT_REASONS)}")
    if status == "accepted" and reason:
        raise ValueError("accepted cannot have a reason")


def apply_agent_review(batch: str | Path, decisions: dict[str, dict]) -> dict:
    """Write the agent's first pass into review.csv and return its counts.

    ``decisions`` maps every row name to ``{"status", "reason"}``. ``checked_by`` and
    ``checked_at`` are never touched, and a batch with any checked row is refused.
    """
    batch = _safe_absolute(batch)
    rows = read_review(batch)
    names = {row["name"] for row in rows}
    if decisions.keys() - names:
        raise ValueError(f"unknown names: {sorted(decisions.keys() - names)[:5]}")
    if names - decisions.keys():
        raise ValueError(f"{len(names - decisions.keys())} rows have no agent decision")
    if any(row["checked_by"] or row["checked_at"] for row in rows):
        raise ValueError("review already has human-checked rows; agent review refused")
    for row in rows:
        decision = {"reason": "", **decisions[row["name"]]}
        if decision.keys() != {"status", "reason"}:
            raise ValueError(f"{row['name']}: agent decisions may only set status and reason")
        try:
            check_decision(**decision)
        except ValueError as exc:
            raise ValueError(f"{row['name']}: {exc}") from None
        agent = {f"agent_{key}": value for key, value in decision.items()}
        row |= {**decision, **agent, "annotator": "agent"}
    staged = batch / ".review.csv.tmp"
    staged.unlink(missing_ok=True)
    _write_csv(staged, REVIEW_FIELDS, rows)
    staged.replace(batch / "review.csv")
    return _rejections(rows)


def _rejections(rows: list[dict]) -> dict:
    reasons = Counter(row["reason"] for row in rows if row["status"] == "rejected")
    return {
        "rows": len(rows),
        "rejected": reasons.total(),
        "reasons": dict(sorted(reasons.items())),
    }


# --- freeze ---------------------------------------------------------------------------

DATASET_ROOT = "data/vehicles/mask/datasets"
LOOK_ALIKE_IOU = 0.97
LOOK_ALIKE_SIZE = (224, 224)  # the model's padded input
EXCLUSIONS = ("rejected", "late_rejected", "frozen_look_alike", "no_vehicle")
LATE_FIELDS = ("name", "reason", "checked_by", "checked_at")


def frozen_look_alikes(
    masks: Iterable[tuple[str, Image.Image]], references: Iterable[tuple[str, Image.Image]]
) -> dict[str, dict]:
    """Mask name → the frozen reference with its outline, for masks that have one.

    Two IoUs are taken in the padded frame, normal and mirrored, and the higher counts: on
    the soft alphas, and on the vehicle (alpha >= 0.5). See-through windows in only one of
    the two masks lower the first, soft edges the second.
    """
    names, frozen = zip(*((n, outline(m, LOOK_ALIKE_SIZE)) for n, m in references), strict=True)
    frozen = np.stack([*frozen, *(reference[:, ::-1] for reference in frozen)])
    frozen = frozen.reshape(len(frozen), -1)
    kinds = [(others, others.sum(1)) for others in (frozen, frozen >= VEHICLE)]
    found = {}
    for name, image in masks:
        alpha = outline(image, LOOK_ALIKE_SIZE).ravel()
        best = np.zeros(len(frozen))
        for (others, areas), mask in zip(kinds, (alpha, alpha >= VEHICLE), strict=True):
            area = mask.sum()
            # The ratio of the areas bounds the IoU, and skips nearly every comparison.
            near = np.minimum(areas, area) >= LOOK_ALIKE_IOU * np.maximum(areas, area)
            shared = np.minimum(others[near], mask).sum(1)
            union = np.maximum(areas[near] + area - shared, 1)
            best[near] = np.maximum(best[near], shared / union)
        nearest = int(best.argmax())
        if best[nearest] >= LOOK_ALIKE_IOU:
            found[name] = {
                "match": names[nearest % len(names)],
                "iou": float(best[nearest]),
                "mirrored": nearest >= len(names),
            }
    return found


def _checked_review(batch: Path, labels: list[dict]) -> list[dict]:
    """The review's rows, if they are the batch's rows and a human has checked each one."""
    rows = read_review(batch)
    expected = {row["name"]: _review_context(row) for row in labels if row["row"] is not None}
    names = [row["name"] for row in rows]
    if len(set(names)) != len(names) or set(names) != expected.keys():
        raise ValueError("review.csv has missing, unknown or repeated names")
    for row in rows:
        for key, value in expected[row["name"]].items():
            if row[key] != value:
                raise ValueError(f"{row['name']}: {key} was edited")
        check_human(row)
        try:
            check_decision(row["status"], row["reason"])
        except ValueError as exc:
            raise ValueError(f"{row['name']}: {exc}") from None
    return rows


def _late_rejections(content: bytes, labels: list[dict]) -> dict[str, dict]:
    """Name → rejection, for labels a human found wrong after the review."""
    reader = csv.DictReader(content.decode("utf-8").splitlines(), restval="")
    if tuple(reader.fieldnames or ()) != LATE_FIELDS:
        raise ValueError(f"late rejections must have the columns {', '.join(LATE_FIELDS)}")
    rows = list(reader)
    if not rows:
        raise ValueError("no late rejections in the file")
    late = {row["name"]: {key: row[key] for key in LATE_FIELDS[1:]} for row in rows}
    if len(late) != len(rows):
        raise ValueError("late rejections have repeated names")
    unknown = late.keys() - {row["name"] for row in labels}
    if unknown:
        raise ValueError(f"late rejections have unknown names: {sorted(unknown)[:5]}")
    for row in rows:
        check_human(row)
        try:
            check_decision("rejected", row["reason"])
        except ValueError as exc:
            raise ValueError(f"{row['name']}: {exc}") from None
    return late


def freeze_dataset(
    batch: str | Path,
    *,
    approve_review: bool = False,
    late_rejections: str | Path | None = None,
    output_root: str | Path = DATASET_ROOT,
) -> Path:
    """Validate a human-checked review batch and publish the mask dataset.

    Publishes ``examples.json`` (every image kept: its row in the batch's labels.json and
    its review result, if it was reviewed), ``masks/`` (their labels), ``excluded.json``
    (the others, with their reasons), a copy of review.csv and a manifest. The images stay
    in the snapshot. Excluded are rejected masks, look-alikes of a frozen test image (by
    the teacher's mask, see ``frozen_look_alikes``) and images marked ``no_vehicle`` in the
    usability dataset. The batch and the teacher run are only read.

    ``late_rejections`` is a CSV (``LATE_FIELDS``) of labels a human found wrong after the
    review, reviewed or not. They are left out too, and everything else stays the same: the
    splits come from the batch, and the sample's rejection rate counts only the review.
    """
    if not approve_review:
        raise ValueError("freezing needs --approve-review after the human check of every row")
    batch, root = _safe_absolute(batch), _safe_absolute(output_root)
    manifest = _read(batch / "manifest.json")
    if manifest.get("kind") != "mask-review-batch":
        raise ValueError(f"not a mask review batch: {batch}")
    run = _safe_absolute(manifest["teacher_run"])
    for other in (batch, run):
        if root == other or root in other.parents or other in root.parents:
            raise ValueError(f"input and output trees overlap: {other}")
    labels = _read(_checked(batch, "labels.json", manifest["file_sha256"]["labels.json"]))
    masks = {}
    for row in labels:
        path = label_path(batch, manifest, row)
        masks[row["sha256"]] = _checked(path.parent, path.name, row["mask_sha256"])
    review = _checked_review(batch, labels)
    late_file = None if late_rejections is None else Path(late_rejections).read_bytes()
    late = {} if late_file is None else _late_rejections(late_file, labels)

    _checked(run, "manifest.json", manifest["teacher_manifest_sha256"])
    teacher, teacher_labels, _ = load_teacher_run(run)
    frozen_set = _safe_absolute(teacher["frozen_set"])
    _checked(frozen_set, "manifest.json", teacher["frozen_manifest_sha256"])
    _, items = load_frozen_set(frozen_set)
    look_alikes = frozen_look_alikes(
        ((row["sha256"], _open_mask(run / "masks" / row["mask"])) for row in teacher_labels),
        ((i["name"], _open_mask(frozen_set / "references" / i["reference"])) for i in items),
    )
    usability_run = _safe_absolute(teacher["usability_run"])
    _checked(usability_run, "manifest.json", teacher["usability_manifest_sha256"])
    _, usability = _usability_examples(usability_run)
    no_vehicle = {row["sha256"] for row in usability if "no_vehicle" in row["reasons"]}

    results = {
        row["name"]: {key: row[key] for key in REVIEW_FIELDS if key not in REVIEW_CONTEXT}
        for row in review
    }
    examples, excluded = [], []
    for row in labels:
        entry = {**row, "review": results.get(row["name"])}
        late_rejection = late.get(row["name"])
        look_alike = look_alikes.get(row["sha256"])
        hits = (
            entry["review"] is not None and entry["review"]["status"] == "rejected",
            late_rejection is not None,
            look_alike is not None,
            row["sha256"] in no_vehicle,
        )
        reasons = [name for name, hit in zip(EXCLUSIONS, hits, strict=True) if hit]
        if reasons:
            excluded.append(
                {
                    **entry,
                    "reasons": reasons,
                    "look_alike": look_alike,
                    "late_rejection": late_rejection,
                }
            )
        else:
            examples.append(entry)
    sampled = {row["name"] for row in labels if row["sampled"]}
    sample = _rejections([row for row in review if row["name"] in sampled])

    created, dataset_id = _new_id()
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".freeze-", dir=root) as temporary:
        staged = Path(temporary) / "dataset"
        (staged / "masks").mkdir(parents=True)
        for row in examples:
            shutil.copyfile(masks[row["sha256"]], staged / "masks" / row["mask"])
        (staged / "examples.json").write_bytes(_json_bytes(examples))
        (staged / "excluded.json").write_bytes(_json_bytes(excluded))
        shutil.copyfile(batch / "review.csv", staged / "review.csv")
        files = ["examples.json", "excluded.json", "review.csv"]
        if late_file is not None:
            (staged / "late-rejections.csv").write_bytes(late_file)
            files.append("late-rejections.csv")
        inputs = (
            *("snapshot", "snapshot_manifest_sha256"),
            *("frozen_set", "frozen_manifest_sha256"),
            *("usability_run", "usability_manifest_sha256"),
        )
        dataset_manifest = {
            "format_version": 1,
            "kind": "mask-dataset",
            "dataset_id": dataset_id,
            "created_at": created.isoformat(),
            "batch": str(batch),
            "batch_manifest_sha256": _sha256(batch / "manifest.json"),
            "teacher_run": str(run),
            "teacher_manifest_sha256": manifest["teacher_manifest_sha256"],
            **{key: teacher[key] for key in inputs},
            "rules": {
                **manifest["rules"],
                "rejected": "by the human check of the review",
                "late_rejected": "by a human after the review, listed in late-rejections.csv",
                "frozen_look_alike": (
                    f"teacher mask and a frozen reference with IoU >= {LOOK_ALIKE_IOU} in the "
                    f"{LOOK_ALIKE_SIZE[0]} px padded frame, normal or mirrored, on the soft "
                    f"alphas or on alpha >= {VEHICLE}"
                ),
                "no_vehicle": "marked no_vehicle in the usability run's dataset",
            },
            "counts": {
                **_batch_counts(examples),
                "excluded": {
                    name: sum(name in row["reasons"] for row in excluded) for name in EXCLUSIONS
                },
            },
            "sample": {
                **sample,
                "rejection_rate": sample["rejected"] / sample["rows"] if sample["rows"] else None,
            },
            "file_sha256": {name: _sha256(staged / name) for name in files},
            **_code_provenance(),
        }
        (staged / "manifest.json").write_bytes(_json_bytes(dataset_manifest))
        destination = root / dataset_id
        _publish(staged, destination)
    return destination


@dataclass(frozen=True)
class MaskDataset:
    """A frozen mask dataset. Images come from its snapshot; every read is verified."""

    path: Path
    manifest: dict
    examples: list[dict]
    snapshot: Path
    inventory: dict[str, dict]

    def image(self, row: dict) -> bytes:
        return _snapshot_bytes(self.snapshot, self.inventory[row["sha256"]])

    def label(self, row: dict) -> Image.Image:
        return _open_mask(_checked(self.path / "masks", row["mask"], row["mask_sha256"]))


def load_mask_dataset(path: str | Path) -> MaskDataset:
    """A published mask dataset, with its rows and its snapshot's inventory verified."""
    path = _safe_absolute(path)
    manifest = _read(path / "manifest.json")
    if manifest.get("kind") != "mask-dataset":
        raise ValueError(f"not a mask dataset: {path}")
    examples = _read(_checked(path, "examples.json", manifest["file_sha256"]["examples.json"]))
    snapshot = _safe_absolute(manifest["snapshot"])
    _checked(snapshot, "manifest.json", manifest["snapshot_manifest_sha256"])
    return MaskDataset(path, manifest, examples, snapshot, _snapshot_inventory(snapshot)[1])


# --- CoreML EP check ----------------------------------------------------------------


def runtime_decision(ious: list[float], cpu_seconds: float, coreml_seconds: float) -> dict:
    """Use the CoreML EP only if every mask matches the CPU's and it is 2x faster."""
    speedup = cpu_seconds / coreml_seconds
    return {
        "min_iou": min(ious),
        "speedup": speedup,
        "use_coreml": min(ious) >= MIN_RUNTIME_IOU and speedup >= MIN_RUNTIME_SPEEDUP,
        "rule": f"every IoU >= {MIN_RUNTIME_IOU} and at least {MIN_RUNTIME_SPEEDUP:g}x faster",
    }


def compare_runtimes(
    snapshot: str | Path,
    frozen_set: str | Path,
    usability_run: str | Path,
    *,
    threads: int,
    count: int = 20,
    seed: int = 42,
    factory=None,
    log: Callable[[str], None] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> dict:
    """Teacher masks on the CPU and the CoreML EP for ``count`` seeded eligible images.

    One untimed warm-up call per runtime (CoreML compiles on the first one), then one
    timed call per image. Projections scale the mean to every eligible image.
    """
    snapshot = _safe_absolute(snapshot)
    eligibility = eligible_sources(snapshot, frozen_set, usability_run)
    rows = random.Random(seed).sample(eligibility.eligible, min(count, len(eligibility.eligible)))
    _, unique = _snapshot_inventory(snapshot)
    images = [decode_full(_snapshot_bytes(snapshot, unique[row["sha256"]])) for row in rows]
    if factory is None:

        def factory(*, threads, runtime):
            return background.create_remover(background.TEACHER, threads, runtime)

    masks, seconds = {}, {}
    for runtime in ("cpu", "coreml"):
        remover = factory(threads=threads, runtime=runtime)
        background.model_mask(images[0], remover)
        masks[runtime], seconds[runtime] = [], []
        for row, image in zip(rows, images, strict=True):
            start = clock()
            masks[runtime].append(background.model_mask(image, remover))
            seconds[runtime].append(clock() - start)
            if log is not None:
                log(f"{runtime} {row['name']} {seconds[runtime][-1]:.2f} s")
        del remover
    ious = [iou(a, b) for a, b in zip(masks["coreml"], masks["cpu"], strict=True)]
    mean = {runtime: float(np.mean(values)) for runtime, values in seconds.items()}
    return {
        "kind": "mask-teacher-runtime-check",
        "created_at": _now(),
        "teacher": background.TEACHER,
        "threads": threads,
        "seed": seed,
        "eligible": len(eligibility.eligible),
        "images": [
            {
                "name": row["name"],
                "iou": ious[i],
                "cpu_seconds": seconds["cpu"][i],
                "coreml_seconds": seconds["coreml"][i],
            }
            for i, row in enumerate(rows)
        ],
        "mean_seconds": mean,
        "projection_hours": {
            runtime: value * len(eligibility.eligible) / 3600 for runtime, value in mean.items()
        },
        "decision": runtime_decision(ious, mean["cpu"], mean["coreml"]),
        **_code_provenance(),
    }
