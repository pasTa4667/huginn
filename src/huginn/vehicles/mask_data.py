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
"""

import dataclasses
import fcntl
import hashlib
import json
import os
import random
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

from . import background
from .background import decode_full
from .background_eval import _new_id, iou, load_frozen_set
from .dataset import _dhash, _snapshot_bytes
from .images import decode_image
from .source import _code_provenance, _publish, _safe_absolute, _sha256
from .usability_data import _orientation_splits, _snapshot_inventory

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


def tested_images(usability_run: str | Path) -> dict[str, list[str]]:
    """SHA-256 → the test splits it is in (orientation, usability), via the run's manifest."""
    run = _safe_absolute(usability_run)
    manifest = _read(run / "manifest.json")
    if manifest.get("kind") != "usability-run":
        raise ValueError(f"not a usability run: {run}")
    dataset = _safe_absolute(manifest["dataset_path"])
    dataset_manifest = _read(
        _checked(dataset, "manifest.json", manifest["dataset_manifest_sha256"])
    )
    if dataset_manifest.get("kind") != "usability-dataset":
        raise ValueError(f"not a usability dataset: {dataset}")
    examples = _read(_checked(dataset, "examples.json", dataset_manifest["examples_sha256"]))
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


def near_duplicate_groups(names: list[str], hashes: list[tuple[int, int]]) -> list[list[str]]:
    """Union of all near-duplicate pairs (normal vs normal or mirrored); groups of 2+, sorted."""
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
        for j in np.flatnonzero(distance <= NEAR_DUPLICATE):
            parent[find(i + 1 + int(j))] = find(i)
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
