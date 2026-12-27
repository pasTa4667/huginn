"""Research tooling for background removal: evaluation set, references, freeze, benchmark.

Flow: ``sample`` (seeded, stratified, deduplicated copies) → ``reference`` (teacher
drafts, tags, review sheets, review.csv) → human review → ``freeze`` → ``benchmark``.
Every artifact is staged and published atomically under a unique id; sources and
earlier artifacts are never modified.
"""

import csv
import json
import random
import shutil
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from . import background
from .dataset import _snapshot_bytes
from .source import _code_provenance, _publish, _safe_absolute, _sha256

CATEGORIES = ("white", "alpha", "alpha_matte", "other")
TARGETS = {"white": 60, "alpha": 30, "alpha_matte": 15, "other": 35}
NEAR_WHITE = 240  # every RGB channel at least this
WHITE_SHARE = 0.95  # share of border pixels that must be near-white
CATEGORY_RULES = {
    "white": f"opaque; >{WHITE_SHARE:.0%} of 1-px border pixels have all RGB >= {NEAR_WHITE}",
    "alpha": "alpha present; more than half of the 1-px border has alpha < 128",
    "alpha_matte": "alpha present; at most half of the 1-px border has alpha < 128",
    "other": "opaque; non-white border (banners, checkerboards, grey, photos)",
}


def _new_id() -> tuple[datetime, str]:
    created = datetime.now(UTC)
    return created, f"{created:%Y%m%dT%H%M%S.%fZ}-{uuid4().hex}"


def _json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _border(pixels: np.ndarray) -> np.ndarray:
    return np.concatenate([pixels[0], pixels[-1], pixels[1:-1, 0], pixels[1:-1, -1]])


def categorize(image: Image.Image) -> str:
    """Automatic stratum from the 1-px border and the alpha channel (see CATEGORY_RULES)."""
    pixels = np.asarray(image.convert("RGBA"))
    border = _border(pixels)
    if pixels[..., 3].min() < 255:
        return "alpha" if (border[:, 3] < 128).mean() > 0.5 else "alpha_matte"
    near_white = border[:, :3].min(axis=1) >= NEAR_WHITE
    return "white" if near_white.mean() > WHITE_SHARE else "other"


def _inventory(snapshot: Path) -> tuple[dict, list[dict]]:
    for name in ("manifest.json", "inventory.json", "images"):
        _safe_absolute(snapshot / name)
    manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    if _sha256(snapshot / "inventory.json") != manifest["inventory_sha256"]:
        raise ValueError("inventory checksum mismatch")
    inventory = json.loads((snapshot / "inventory.json").read_text(encoding="utf-8"))
    for row in inventory:
        path = PurePosixPath(row["path"])
        if path.is_absolute() or ".." in path.parts or str(path) != row["path"]:
            raise ValueError(f"unsafe inventory path: {row['path']!r}")
    return manifest, inventory


def sample_eval_set(
    snapshot: str | Path,
    *,
    seed: int = 42,
    targets: dict[str, int] | None = None,
    output_root: str | Path = "data/vehicles/background/eval-sets",
) -> Path:
    """Copy a seeded, per-category sample of unique decodable images into a new set.

    Unique files (first path per SHA-256) are visited in a seeded order and
    assigned to the first category with room left, which is a seeded random
    sample within each category. Fails if any category cannot reach its target.
    """
    targets = dict(TARGETS if targets is None else targets)
    if set(targets) != set(CATEGORIES) or min(targets.values()) < 0:
        raise ValueError(f"targets must give a count for each of {', '.join(CATEGORIES)}")
    snapshot, root = _safe_absolute(snapshot), _safe_absolute(output_root)
    if snapshot == root or snapshot in root.parents or root in snapshot.parents:
        raise ValueError("snapshot and output trees overlap")
    snapshot_manifest, inventory = _inventory(snapshot)
    unique = {}
    for row in sorted(inventory, key=lambda row: row["path"]):
        unique.setdefault(row["sha256"], row)
    order = list(unique.values())
    random.Random(seed).shuffle(order)

    selected, counts, undecodable, visited = [], dict.fromkeys(CATEGORIES, 0), 0, 0
    for row in order:
        if counts == targets:
            break
        visited += 1
        raw = _snapshot_bytes(snapshot, row)
        try:
            image = background.decode_full(raw)
        except ValueError:
            undecodable += 1
            continue
        category = categorize(image)
        if counts[category] >= targets[category]:
            continue
        counts[category] += 1
        suffix = PurePosixPath(row["path"]).suffix.lower()
        selected.append(
            {
                "name": f"{row['sha256'][:16]}{suffix}",
                "source_path": row["path"],
                "sha256": row["sha256"],
                "size_bytes": row["size_bytes"],
                "category": category,
                "width": image.width,
                "height": image.height,
                "raw": raw,
            }
        )
    short = [f"{name}: {counts[name]} of {targets[name]}" for name in CATEGORIES]
    if counts != targets:
        raise ValueError(f"not enough unique decodable images per category ({'; '.join(short)})")

    created, set_id = _new_id()
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".sample-", dir=root) as temporary:
        staged = Path(temporary) / "set"
        (staged / "images").mkdir(parents=True)
        for row in selected:
            target = staged / "images" / row["name"]
            with target.open("xb") as stream:
                stream.write(row.pop("raw"))
            if _sha256(target) != row["sha256"]:
                raise ValueError(f"copied bytes do not match: {row['source_path']}")
        selected.sort(key=lambda row: (CATEGORIES.index(row["category"]), row["name"]))
        _json(staged / "samples.json", selected)
        _json(
            staged / "manifest.json",
            {
                "format_version": 1,
                "kind": "background-eval-sample",
                "set_id": set_id,
                "created_at": created.isoformat(),
                "snapshot_path": str(snapshot),
                "snapshot_id": snapshot_manifest.get("snapshot_id"),
                "snapshot_manifest_sha256": _sha256(snapshot / "manifest.json"),
                "inventory_sha256": snapshot_manifest["inventory_sha256"],
                "seed": seed,
                "targets": targets,
                "counts": counts,
                "rules": CATEGORY_RULES,
                "unique_files": len(unique),
                "visited": visited,
                "undecodable": undecodable,
                "samples_sha256": _sha256(staged / "samples.json"),
                **_code_provenance(),
            },
        )
        destination = root / set_id
        _publish(staged, destination)
    return destination


# --- references ---------------------------------------------------------------

REVIEW_FIELDS = ("row", "name", "category", "tags", "status", "reason")
TAGS = ("light_vehicle", "large")
LIGHT_LUMINANCE = 160  # median body luminance above this: white/silver vehicle
LARGE_PIXELS = 1_000_000
SHEET_ROWS = 8
SHEET_CELL = (420, 260)
DARK, LIGHT = (24, 24, 28), (250, 250, 250)


def load_sample_set(eval_set: Path) -> tuple[dict, list[dict]]:
    """Read a sampled set and verify the sample list and every image hash."""
    manifest = json.loads((eval_set / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("kind") != "background-eval-sample":
        raise ValueError(f"not a sampled background evaluation set: {eval_set}")
    if _sha256(eval_set / "samples.json") != manifest["samples_sha256"]:
        raise ValueError("samples.json checksum mismatch")
    samples = json.loads((eval_set / "samples.json").read_text(encoding="utf-8"))
    for row in samples:
        if PurePosixPath(row["name"]).name != row["name"]:
            raise ValueError(f"unsafe sample name: {row['name']!r}")
        if _sha256(eval_set / "images" / row["name"]) != row["sha256"]:
            raise ValueError(f"image checksum mismatch: {row['name']}")
    return manifest, samples


def tags_for(image: Image.Image, reference: Image.Image) -> list[str]:
    """``light_vehicle``: median body luminance is high; ``large``: more than 1 Mpx."""
    tags = []
    body = np.asarray(reference) >= 128
    luminance = np.asarray(background.flatten_on_white(image).convert("L"))
    if body.any() and float(np.median(luminance[body])) > LIGHT_LUMINANCE:
        tags.append("light_vehicle")
    if image.width * image.height > LARGE_PIXELS:
        tags.append("large")
    return tags


def _fit(image: Image.Image, box: tuple[int, int]) -> Image.Image:
    """Scale up or down to fit, so edges of small sources are visible on review sheets."""
    return ImageOps.contain(image, box, Image.Resampling.LANCZOS)


def write_sheets(items: list[tuple[str, Image.Image, Image.Image]], directory: Path) -> None:
    """Numbered sheets: per row the original, the cutout on dark and on light backgrounds.

    ``items`` holds ``(label, original RGBA, alpha)``; the label starts with the row number.
    """
    directory.mkdir(parents=True)
    width, height = SHEET_CELL
    inner = (width - 12, height - 30)
    for start in range(0, len(items), SHEET_ROWS):
        chunk = items[start : start + SHEET_ROWS]
        sheet = Image.new("RGB", (3 * width, len(chunk) * height), (128, 128, 128))
        draw = ImageDraw.Draw(sheet)
        for offset, (label, original, alpha) in enumerate(chunk):
            y = offset * height
            cut = original.convert("RGBA")
            cut.putalpha(alpha)
            for column, (backdrop, shown) in enumerate(
                [((128, 128, 128), original), (DARK, cut), (LIGHT, cut)]
            ):
                x = column * width
                sheet.paste(backdrop, (x, y, x + width, y + height))
                thumb = _fit(shown.convert("RGBA"), inner)
                sheet.paste(thumb, (x + 6, y + 24), thumb)
            draw.rectangle((0, y, 3 * width, y + 20), fill=(0, 0, 0))
            draw.text((6, y + 4), label, fill=(255, 220, 0))
        sheet.save(directory / f"{start // SHEET_ROWS + 1:03}.jpg", quality=92)


def _write_csv(path: Path, fields, rows) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fields} for row in rows)


def draft_references(eval_set: str | Path, *, threads: int = 4, remover=None, log=None) -> Path:
    """Draft teacher reference masks, tags, review sheets and a blank review.csv.

    Writes ``<set>/references/`` atomically and refuses if it already exists.
    Only the teacher-role model is used; ``remover`` overrides it in tests.
    """
    eval_set = _safe_absolute(eval_set)
    _, samples = load_sample_set(eval_set)
    destination = eval_set / "references"
    if destination.exists():
        raise ValueError(f"set already has references: {destination}")
    teacher = background.model_spec(background.TEACHER, role="teacher")
    weights = {}
    if remover is None:
        remover = background.create_remover(teacher.name, threads)
        path = background.model_path(teacher.name)
        weights = {"teacher_file": path.name, "teacher_sha256": _sha256(path)}
    created = datetime.now(UTC)
    with TemporaryDirectory(prefix=".reference-", dir=eval_set) as temporary:
        staged = Path(temporary) / "references"
        staged.mkdir()
        rows, review, items = [], [], []
        for number, sample in enumerate(samples, start=1):
            image = background.decode_full(eval_set / "images" / sample["name"])
            mask = background.model_mask(image, remover)
            reference = f"{PurePosixPath(sample['name']).stem}.png"
            mask.save(staged / reference, format="PNG")
            tags = tags_for(image, mask)
            rows.append(
                {
                    "name": sample["name"],
                    "image_sha256": sample["sha256"],
                    "reference": reference,
                    "reference_sha256": _sha256(staged / reference),
                    "category": sample["category"],
                    "tags": tags,
                }
            )
            review.append(
                {
                    "row": number,
                    "name": sample["name"],
                    "category": sample["category"],
                    "tags": " ".join(tags),
                }
            )
            label = f"{number}  {sample['name']}  {sample['category']}  {' '.join(tags)}"
            items.append((label, image, mask))
            if log is not None:
                log(f"{number}/{len(samples)} {sample['name']}")
        _write_csv(staged / "review.csv", REVIEW_FIELDS, review)
        write_sheets(items, staged / "sheets")
        _json(
            staged / "references.json",
            {
                "format_version": 1,
                "created_at": created.isoformat(),
                "teacher": teacher.name,
                "teacher_licence": teacher.licence,
                **weights,
                "tag_rules": {
                    "light_vehicle": f"median body luminance > {LIGHT_LUMINANCE}",
                    "large": f"more than {LARGE_PIXELS} pixels",
                },
                "references": rows,
                **_code_provenance(),
            },
        )
        _publish(staged, destination)
    return destination


# --- freeze -------------------------------------------------------------------

STATUSES = ("accepted", "excluded")
MIN_ACCEPTED = 120
MIN_PER_CATEGORY = 10
MIN_LIGHT_VEHICLE = 15


def _read_review(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != REVIEW_FIELDS:
            raise ValueError(f"review.csv must have the columns {', '.join(REVIEW_FIELDS)}")
        return list(reader)


def _counts(entries: list[tuple[dict, str]]) -> dict:
    """Accepted/excluded counts overall, per category and per tag."""
    counts = {
        "total": {"accepted": 0, "excluded": 0},
        "category": {name: {"accepted": 0, "excluded": 0} for name in CATEGORIES},
        "tag": {name: {"accepted": 0, "excluded": 0} for name in TAGS},
    }
    for row, status in entries:
        counts["total"][status] += 1
        counts["category"][row["category"]][status] += 1
        for tag in row["tags"]:
            counts["tag"][tag][status] += 1
    return counts


def _minimum_warnings(counts: dict) -> list[str]:
    warnings = []
    if counts["total"]["accepted"] < MIN_ACCEPTED:
        warnings.append(
            f"only {counts['total']['accepted']} accepted images; the spec needs at least "
            f"{MIN_ACCEPTED}"
        )
    for name, value in counts["category"].items():
        if value["accepted"] < MIN_PER_CATEGORY:
            warnings.append(
                f"category {name}: {value['accepted']} accepted, needs {MIN_PER_CATEGORY}"
            )
    light = counts["tag"]["light_vehicle"]["accepted"]
    if light < MIN_LIGHT_VEHICLE:
        warnings.append(f"tag light_vehicle: {light} accepted, needs {MIN_LIGHT_VEHICLE}")
    return warnings


def freeze_eval_set(
    eval_set: str | Path, *, output_root: str | Path = "data/vehicles/background/eval-sets"
) -> Path:
    """Validate the completed review and publish a new frozen set; the draft is untouched.

    Every row needs ``accepted`` or ``excluded`` (with a reason); rows must match the
    sampled images exactly, and image and reference hashes must still match.
    """
    eval_set, root = _safe_absolute(eval_set), _safe_absolute(output_root)
    sample_manifest, samples = load_sample_set(eval_set)
    references = eval_set / "references"
    if not (references / "references.json").is_file():
        raise ValueError(f"set has no references; run `background reference` first: {eval_set}")
    meta = json.loads((references / "references.json").read_text(encoding="utf-8"))
    drafted = {row["name"]: row for row in meta["references"]}
    by_name = {row["name"]: row for row in samples}
    if set(drafted) != set(by_name):
        raise ValueError("references do not match the sampled images")
    for row in drafted.values():
        if row["image_sha256"] != by_name[row["name"]]["sha256"]:
            raise ValueError(f"reference was drafted for other bytes: {row['name']}")
        if PurePosixPath(row["reference"]).name != row["reference"]:
            raise ValueError(f"unsafe reference name: {row['reference']!r}")
        if _sha256(references / row["reference"]) != row["reference_sha256"]:
            raise ValueError(f"reference checksum mismatch: {row['reference']}")

    review = _read_review(references / "review.csv")
    names = [row["name"] for row in review]
    if len(names) != len(set(names)) or set(names) != set(drafted):
        raise ValueError("review.csv has missing or extra rows")
    entries, accepted, excluded = [], [], []
    for row in review:
        draft = drafted[row["name"]]
        if row["category"] != draft["category"] or row["tags"].split() != draft["tags"]:
            raise ValueError(f"row {row['row']}: category or tags were edited")
        status, reason = row["status"].strip(), row["reason"].strip()
        if status not in STATUSES:
            raise ValueError(f"row {row['row']}: status must be accepted or excluded")
        if status == "excluded" and not reason:
            raise ValueError(f"row {row['row']}: excluded without a reason")
        entries.append((draft, status))
        item = {
            "name": draft["name"],
            "sha256": draft["image_sha256"],
            "category": draft["category"],
            "tags": draft["tags"],
        }
        if status == "accepted":
            accepted.append(
                {
                    **item,
                    "reference": draft["reference"],
                    "reference_sha256": draft["reference_sha256"],
                }
            )
        else:
            excluded.append({**item, "reason": reason})
    counts = _counts(entries)

    created, frozen_id = _new_id()
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".freeze-", dir=root) as temporary:
        staged = Path(temporary) / "frozen"
        (staged / "images").mkdir(parents=True)
        (staged / "references").mkdir()
        for item in accepted:
            for folder, name, checksum in (
                ("images", item["name"], item["sha256"]),
                ("references", item["reference"], item["reference_sha256"]),
            ):
                source = eval_set / "images" if folder == "images" else references
                target = staged / folder / name
                with target.open("xb") as stream:
                    stream.write((source / name).read_bytes())
                if _sha256(target) != checksum:
                    raise ValueError(f"copied bytes do not match: {folder}/{name}")
        (staged / "review.csv").write_bytes((references / "review.csv").read_bytes())
        _json(
            staged / "manifest.json",
            {
                "format_version": 1,
                "kind": "background-eval-frozen",
                "frozen_id": frozen_id,
                "created_at": created.isoformat(),
                "source_set": {
                    "path": str(eval_set),
                    "set_id": sample_manifest["set_id"],
                    "manifest_sha256": _sha256(eval_set / "manifest.json"),
                    "references_sha256": _sha256(references / "references.json"),
                    "review_sha256": _sha256(references / "review.csv"),
                },
                "teacher": meta["teacher"],
                "teacher_sha256": meta.get("teacher_sha256"),
                "items": accepted,
                "excluded": excluded,
                "counts": counts,
                "warnings": _minimum_warnings(counts),
                "limitations": (
                    "References are teacher drafts that were accepted or excluded, never "
                    "corrected; excluding teacher failures biases the set towards cases the "
                    "teacher handles."
                ),
                "eval_hashes": sorted(row["sha256"] for row in samples),
                **_code_provenance(),
            },
        )
        destination = root / frozen_id
        _publish(staged, destination)
    return destination


def load_frozen_set(frozen: str | Path) -> tuple[dict, list[dict]]:
    """Read a frozen set, verifying every accepted image and reference hash."""
    frozen = _safe_absolute(frozen)
    manifest = json.loads((frozen / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("kind") != "background-eval-frozen":
        raise ValueError(f"not a frozen background evaluation set: {frozen}")
    for item in manifest["items"]:
        for folder, name, checksum in (
            ("images", item["name"], item["sha256"]),
            ("references", item["reference"], item["reference_sha256"]),
        ):
            if PurePosixPath(name).name != name:
                raise ValueError(f"unsafe name in frozen set: {name!r}")
            if _sha256(frozen / folder / name) != checksum:
                raise ValueError(f"{folder} checksum mismatch: {name}")
    return manifest, manifest["items"]


# --- benchmark: metrics ---------------------------------------------------------

WORST_COUNT = 10


def _pair(alpha, reference) -> tuple[np.ndarray, np.ndarray]:
    alpha, reference = np.asarray(alpha), np.asarray(reference)
    if alpha.shape != reference.shape:
        raise ValueError(f"alpha shape {alpha.shape} does not match reference {reference.shape}")
    return alpha, reference


def iou(alpha, reference) -> float:
    """Intersection over union of the vehicle at alpha >= 0.5."""
    alpha, reference = _pair(alpha, reference)
    found, wanted = alpha >= 128, reference >= 128
    union = (found | wanted).sum()
    return float((found & wanted).sum() / union) if union else 1.0


def alpha_mae(alpha, reference) -> float:
    """Mean absolute alpha error on a 0–1 scale."""
    alpha, reference = _pair(alpha, reference)
    return float(np.abs(alpha.astype(np.int16) - reference.astype(np.int16)).mean() / 255)


EDGE_BAND = 3  # px; soft edges this close to the vehicle do not count as edge leakage


def background_leakage(alpha, reference, band: int = 0) -> float:
    """Share of reference-background pixels the candidate keeps visible (alpha > 0.1).

    With ``band``, background within that many pixels (square neighbourhood) of the
    reference vehicle is ignored, so only halos, banners, badges and shadows further
    out count.
    """
    alpha, reference = _pair(alpha, reference)
    body = reference >= 128
    if band:
        grown = Image.fromarray(body.astype(np.uint8) * 255).filter(
            ImageFilter.MaxFilter(2 * band + 1)
        )
        body = np.asarray(grown) >= 128
    background_pixels = ~body
    if not background_pixels.any():
        return 0.0
    return float((alpha[background_pixels] > 25).mean())


METRICS = ("iou", "mae", "leakage", "edge_leakage")


def _mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def summarize(rows: list[dict]) -> dict:
    """The number of images and their mean IoU, MAE and leakage."""
    return {"count": len(rows), **{key: _mean([row[key] for row in rows]) for key in METRICS}}


def aggregate(images: list[dict], summary=summarize) -> dict:
    """``summary`` of the rows overall, per category and per tag."""
    return {
        "overall": summary(images),
        "category": {
            name: summary([row for row in images if row["category"] == name]) for name in CATEGORIES
        },
        "tag": {name: summary([row for row in images if name in row["tags"]]) for name in TAGS},
    }


def worst(images: list[dict], count: int = WORST_COUNT) -> list[dict]:
    """Lowest IoU first; ties broken by higher leakage."""
    ranked = sorted(images, key=lambda row: (row["iou"], -row["leakage"], row["name"]))
    return [
        {key: row[key] for key in ("name", "category", "tags", *METRICS)} for row in ranked[:count]
    ]


# --- benchmark: runs ------------------------------------------------------------

WARMUP = 3


def _mask_name(item: dict) -> str:
    return f"{PurePosixPath(item['name']).stem}.png"


def run_candidate(frozen: Path, items, name, threads, mask_dir: Path, factory, clock) -> dict:
    """Load, warm up on 3 images, then time bytes → PNG per image and save each alpha."""
    raws = [(frozen / "images" / item["name"]).read_bytes() for item in items]
    started = clock()
    remover = factory(name, threads)
    for raw in raws[:WARMUP]:
        try:
            background.remove_background(raw, remover)
        except background.EmptyMaskError:
            pass
    setup_s = clock() - started
    mask_dir.mkdir(parents=True)
    latencies, empty = [], []
    for item, raw in zip(items, raws, strict=True):
        begin = clock()
        try:
            _, alpha = background.remove_background(raw, remover)
        except background.EmptyMaskError as error:  # a miss to score, not a failed run
            alpha = error.alpha
            empty.append(item["name"])
        latencies.append((clock() - begin) * 1000)
        alpha.save(mask_dir / _mask_name(item), format="PNG")  # outside the timed region
    return {"setup_s": setup_s, "latencies_ms": latencies, "empty": empty}


def score_masks(frozen: Path, items, mask_dir: Path, latencies, empty=()) -> list[dict]:
    images = []
    for item, latency in zip(items, latencies, strict=True):
        with Image.open(frozen / "references" / item["reference"]) as reference:
            reference = np.asarray(reference.convert("L"))
        with Image.open(mask_dir / _mask_name(item)) as alpha:
            alpha = np.asarray(alpha.convert("L"))
        images.append(
            {
                "name": item["name"],
                "category": item["category"],
                "tags": item["tags"],
                "iou": iou(alpha, reference),
                "mae": alpha_mae(alpha, reference),
                "leakage": background_leakage(alpha, reference),
                "edge_leakage": background_leakage(alpha, reference, band=EDGE_BAND),
                "latency_ms": latency,
                "empty": item["name"] in empty,
            }
        )
    return images


def latency_stats(latencies: list[float]) -> dict:
    values = np.asarray(latencies, dtype=float)
    return {
        "mean": float(values.mean()),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


def rss_bytes(max_rss: int, platform: str) -> int:
    """``ru_maxrss`` is bytes on macOS and KiB on Linux."""
    return max_rss if platform == "darwin" else max_rss * 1024


def _peak_rss() -> int:
    import resource
    import sys

    return rss_bytes(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, sys.platform)


def measure_run(frozen: Path, items, name, threads, mask_dir: Path, factory) -> dict:
    """Child-process entry point: one candidate at one thread count."""
    from time import perf_counter

    timing = run_candidate(frozen, items, name, threads, mask_dir, factory, perf_counter)
    return {**timing, "peak_rss_bytes": _peak_rss()}


def _isolated(frozen: Path, items, name, threads, mask_dir: Path, factory) -> dict:
    """Run in a fresh spawned process so thread limits and RSS don't leak between runs."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
        return pool.submit(measure_run, frozen, items, name, threads, mask_dir, factory).result()


def _cpu_name() -> str:
    import platform
    import subprocess

    try:
        if platform.system() == "Darwin":
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return platform.processor() or "unknown"


def environment() -> dict:
    import os
    import platform
    from importlib.metadata import PackageNotFoundError, version

    def package(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    return {
        "machine": platform.machine(),
        "cpu": _cpu_name(),
        "cpu_count": os.cpu_count(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "onnxruntime": package("onnxruntime"),
        "rembg": package("rembg"),
        "numpy": package("numpy"),
        "pillow": package("pillow"),
    }


def model_record(name: str) -> dict:
    """Licence and weights identity for the report; unknown names are never recommendable."""
    if name not in background.MODELS:
        return {"licence": "unknown", "commercial": None}
    spec = background.MODELS[name]
    path = background.model_path(name)
    return {
        "weights": spec.weights,
        "backend": spec.backend,
        "input": spec.input,
        "licence": spec.licence,
        "licence_url": spec.licence_url,
        "commercial": spec.commercial,
        "file": path.name,
        "sha256": _sha256(path),
    }


# --- benchmark: decision rule, summary and sheets --------------------------------

DECISION_THREADS = 4
MIN_IOU = 0.97
MIN_GROUP_IOU = 0.95
MAX_LEAKAGE = 0.005
MAX_P95_MS = 300.0
SHEET_WORST = {True: 20, False: 10}
MASK_HEAD = "none qualifies → mask-head spec next"


def _rejections(run: dict | None, model: dict) -> list[str]:
    if run is None:
        return [f"no successful {DECISION_THREADS}-thread run"]
    reasons = []
    quality = run["quality"]
    overall = quality["overall"]
    if overall["iou"] is None or overall["iou"] < MIN_IOU:
        reasons.append(f"overall IoU {_number(overall['iou'], '.4f')} < {MIN_IOU}")
    for kind in ("category", "tag"):
        for name, group in quality[kind].items():
            if group["count"] and group["iou"] < MIN_GROUP_IOU:
                reasons.append(f"{kind} {name} IoU {group['iou']:.4f} < {MIN_GROUP_IOU}")
    edge = overall["edge_leakage"]
    if edge is None or edge > MAX_LEAKAGE:
        reasons.append(f"leakage beyond {EDGE_BAND} px {_number(edge, '.2%')} > {MAX_LEAKAGE:.1%}")
    if run["latency_ms"]["p95"] > MAX_P95_MS:
        reasons.append(f"p95 {run['latency_ms']['p95']:.0f} ms > {MAX_P95_MS:.0f} ms")
    if model.get("commercial") is not True:
        reasons.append(f"licence {model.get('licence', 'unknown')} is not commercially usable")
    return reasons


def decide(results: dict) -> dict:
    """Fastest candidate (p95 at 2 threads) meeting the quality, latency and licence bars."""
    decisive = {
        run["candidate"]: run
        for run in results["runs"]
        if run["status"] == "ok" and run["threads"] == DECISION_THREADS
    }
    names = list(dict.fromkeys(run["candidate"] for run in results["runs"]))
    rejected = {
        name: _rejections(decisive.get(name), results["models"].get(name, {})) for name in names
    }
    passing = [name for name in names if not rejected[name]]
    recommended = min(passing, key=lambda name: decisive[name]["latency_ms"]["p95"], default=None)
    return {
        "rule": (
            f"fastest by p95 at {DECISION_THREADS} threads with IoU >= {MIN_IOU} overall and "
            f">= {MIN_GROUP_IOU} per category/tag, leakage beyond {EDGE_BAND} px of the "
            f"vehicle <= {MAX_LEAKAGE:.1%}, "
            f"p95 <= {MAX_P95_MS:.0f} ms and a commercially usable licence"
        ),
        "recommended": recommended,
        "outcome": f"recommend {recommended}" if recommended else MASK_HEAD,
        "rejected": {name: reasons for name, reasons in rejected.items() if reasons},
        "pending": (
            f"visual review of the recommended candidate's {SHEET_WORST[True]} worst images "
            "on dark and light backgrounds"
            if recommended
            else None
        ),
    }


def sheet_selection(images: list[dict], *, recommended: bool) -> list[dict]:
    return worst(images, SHEET_WORST[recommended])


def _sheet_run(results: dict, name: str) -> dict | None:
    runs = [run for run in results["runs"] if run["candidate"] == name and run["status"] == "ok"]
    preferred = [run for run in runs if run["threads"] == DECISION_THREADS]
    return (preferred or sorted(runs, key=lambda run: run["threads"]))[0] if runs else None


def write_worst_sheets(results: dict, frozen: Path, staged: Path) -> dict:
    """Dark/light sheets of each candidate's worst images (20 for the recommended one)."""
    sheets = {}
    for name in results["candidates"]:
        run = _sheet_run(results, name)
        if run is None:
            continue
        chosen = sheet_selection(
            run["images"], recommended=name == results["decision"]["recommended"]
        )
        mask_dir = staged / "masks" / f"{name}-t{run['threads']}"
        items = []
        for rank, row in enumerate(chosen, start=1):
            image = background.decode_full(frozen / "images" / row["name"])
            with Image.open(mask_dir / f"{PurePosixPath(row['name']).stem}.png") as alpha:
                alpha = alpha.convert("L")
            label = (
                f"{rank}  {row['name']}  {row['category']}  IoU {row['iou']:.3f}  "
                f"leak {row['leakage']:.2%}  edge-band leak {row['edge_leakage']:.2%}"
            )
            items.append((label, image, alpha))
        write_sheets(items, staged / "sheets" / name)
        sheets[name] = {
            "path": f"sheets/{name}",
            "threads": run["threads"],
            "images": len(items),
        }
    return sheets


def _number(value, pattern: str) -> str:
    return "–" if value is None else format(value, pattern)


def write_summary(results: dict, frozen_manifest: dict) -> str:
    decision = results["decision"]
    lines = [
        f"# Background-removal benchmark {results['report_id']}",
        "",
        f"Frozen set `{results['frozen_set']['frozen_id']}`, teacher "
        f"`{frozen_manifest['teacher']}`, created {results['created_at']}.",
        "",
        "## Decision",
        "",
        f"Rule: {decision['rule']}.",
        "",
    ]
    if decision["recommended"]:
        lines += [
            f"Recommended: **{decision['recommended']}**.",
            "",
            f"Still pending: {decision['pending']} (`sheets/{decision['recommended']}/`).",
        ]
    else:
        lines.append(f"Outcome: **{MASK_HEAD}**.")
    if decision["rejected"]:
        lines += ["", "Rejected:", ""]
        for name, reasons in decision["rejected"].items():
            lines.append(f"- `{name}`: {'; '.join(reasons)}")
    lines += [
        "",
        "## Results",
        "",
        f"| candidate | threads | IoU | min group IoU | leakage | leakage > {EDGE_BAND} px | MAE "
        "| p50 ms | p95 ms | max ms | setup s | peak RSS MiB | licence | status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for run in results["runs"]:
        model = results["models"].get(run["candidate"], {})
        licence = model.get("licence", "unknown")
        if run["status"] != "ok":
            lines.append(
                f"| {run['candidate']} | {run['threads']} | "
                + "– | " * 10
                + f"{licence} | failed: {run['error']} |"
            )
            continue
        quality, latency = run["quality"], run["latency_ms"]
        groups = [
            group["iou"]
            for kind in ("category", "tag")
            for group in quality[kind].values()
            if group["count"]
        ]
        lines.append(
            f"| {run['candidate']} | {run['threads']} "
            f"| {_number(quality['overall']['iou'], '.4f')} "
            f"| {_number(min(groups, default=None), '.4f')} "
            f"| {_number(quality['overall']['leakage'], '.2%')} "
            f"| {_number(quality['overall']['edge_leakage'], '.2%')} "
            f"| {_number(quality['overall']['mae'], '.4f')} | {latency['p50']:.0f} "
            f"| {latency['p95']:.0f} | {latency['max']:.0f} | {run['setup_s']:.1f} "
            f"| {run.get('peak_rss_bytes', 0) / 2**20:.0f} | {licence} | ok |"
        )
    groups = [("category", name) for name in CATEGORIES] + [("tag", name) for name in TAGS]
    lines += [
        "",
        f"## Quality per category and tag (IoU / leakage beyond {EDGE_BAND} px)",
        "",
        "| candidate | " + " | ".join(name for _, name in groups) + " |",
        "|---|" + "---:|" * len(groups),
    ]
    for name in results["candidates"]:
        run = _sheet_run(results, name)
        if run is None:
            continue
        cells = [
            f"{_number(run['quality'][kind][group]['iou'], '.3f')} / "
            f"{_number(run['quality'][kind][group]['edge_leakage'], '.2%')}"
            for kind, group in groups
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    counts = frozen_manifest["counts"]
    lines += [
        "",
        "## Evaluation set",
        "",
        f"Accepted {counts['total']['accepted']}, excluded {counts['total']['excluded']}.",
        "",
        "| group | accepted | excluded |",
        "|---|---:|---:|",
    ]
    for kind in ("category", "tag"):
        for name, value in counts[kind].items():
            lines.append(f"| {kind} {name} | {value['accepted']} | {value['excluded']} |")
    environment = results["environment"]
    lines += [
        "",
        "## Limitations",
        "",
        f"- {frozen_manifest['limitations']}",
        f"- {results['caveat']} Machine: {environment['cpu']} ({environment['cpu_count']} "
        f"logical CPUs), {environment['os']}; local numbers are an estimate only.",
        "- Times cover encoded bytes → decode → mask → crop → PNG encode, single image, after "
        f"{WARMUP} warm-up images; classification and network time are excluded.",
        "",
        "## Environment and models",
        "",
        f"Python {environment['python']}, onnxruntime {environment['onnxruntime']}, "
        f"rembg {environment['rembg']}, numpy {environment['numpy']}, "
        f"Pillow {environment['pillow']}.",
        "",
    ]
    for name, model in results["models"].items():
        lines.append(
            f"- `{name}`: licence {model.get('licence')} ({model.get('licence_url', '–')}), "
            f"file `{model.get('file', '–')}`, sha256 `{model.get('sha256', '–')}`"
        )
    return "\n".join(lines) + "\n"


def _finish(results: dict, frozen: Path, frozen_manifest: dict, staged: Path) -> None:
    results["decision"] = decide(results)
    results["sheets"] = write_worst_sheets(results, frozen, staged)
    _json(staged / "results.json", results)
    (staged / "summary.md").write_text(write_summary(results, frozen_manifest), encoding="utf-8")


def benchmark(
    frozen: str | Path,
    *,
    candidates: list[str] | None = None,
    threads: list[int] = (2, 4),
    output_root: str | Path = "data/vehicles/background/reports",
    factory=None,
    isolate: bool = True,
    clock=None,
) -> Path:
    """Score candidates against a frozen set and publish ``results.json`` under a new id."""
    from time import perf_counter

    frozen = _safe_absolute(frozen)
    frozen_manifest, items = load_frozen_set(frozen)
    if not items:
        raise ValueError("frozen set has no accepted images")
    candidates = list(candidates or background.candidates())
    if factory is None:
        for name in candidates:
            background.model_spec(name, role="candidate")
        factory = background.create_remover
    clock = clock or perf_counter
    models = {name: model_record(name) for name in candidates}  # fail fast on missing weights
    root = _safe_absolute(output_root)
    created, report_id = _new_id()
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".benchmark-", dir=root) as temporary:
        staged = Path(temporary) / "report"
        staged.mkdir()
        runs = []
        for name in candidates:
            for count in threads:
                mask_dir = staged / "masks" / f"{name}-t{count}"
                run = {
                    "candidate": name,
                    "threads": count,
                    "session_options": {"intra_op": count, "inter_op": count},
                    "isolated": isolate,
                }
                try:
                    if isolate:
                        timing = _isolated(frozen, items, name, count, mask_dir, factory)
                    else:
                        timing = run_candidate(frozen, items, name, count, mask_dir, factory, clock)
                        timing["peak_rss_bytes"] = _peak_rss()
                except Exception as exc:  # report per candidate, keep the others running
                    shutil.rmtree(mask_dir, ignore_errors=True)
                    runs.append(
                        {**run, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                    )
                    continue
                images = score_masks(
                    frozen, items, mask_dir, timing["latencies_ms"], timing["empty"]
                )
                runs.append(
                    {
                        **run,
                        "status": "ok",
                        "setup_s": timing["setup_s"],
                        "latency_ms": latency_stats(timing["latencies_ms"]),
                        "peak_rss_bytes": timing["peak_rss_bytes"],
                        "quality": aggregate(images),
                        "worst": worst(images),
                        "images": images,
                    }
                )
        results = {
            "format_version": 1,
            "report_id": report_id,
            "created_at": created.isoformat(),
            "frozen_set": {
                "path": str(frozen),
                "frozen_id": frozen_manifest["frozen_id"],
                "manifest_sha256": _sha256(frozen / "manifest.json"),
                "counts": frozen_manifest["counts"],
            },
            "candidates": candidates,
            "threads": list(threads),
            "runs": runs,
            "models": models,
            "environment": environment(),
            "caveat": (
                "Local thread-limited numbers estimate the target VM; confirm the chosen "
                "candidate on the real instance type before production use."
            ),
            **_code_provenance(),
        }
        _finish(results, frozen, frozen_manifest, staged)
        destination = root / report_id
        _publish(staged, destination)
    return destination


def rescore(
    report: str | Path, *, output_root: str | Path = "data/vehicles/background/reports"
) -> Path:
    """Recompute metrics, decision, summary and sheets from a report's saved masks.

    Latency, RSS and environment are kept; models are not rerun. The source report
    is left unchanged and the result is published under a new id.
    """
    report, root = _safe_absolute(report), _safe_absolute(output_root)
    source = json.loads((report / "results.json").read_text(encoding="utf-8"))
    frozen = _safe_absolute(source["frozen_set"]["path"])
    frozen_manifest, items = load_frozen_set(frozen)
    if _sha256(frozen / "manifest.json") != source["frozen_set"]["manifest_sha256"]:
        raise ValueError("frozen set manifest changed since the benchmark")
    created, report_id = _new_id()
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".rescore-", dir=root) as temporary:
        staged = Path(temporary) / "report"
        staged.mkdir()
        runs = []
        for run in source["runs"]:
            if run["status"] != "ok":
                runs.append(run)
                continue
            folder = f"{run['candidate']}-t{run['threads']}"
            mask_dir = staged / "masks" / folder
            shutil.copytree(report / "masks" / folder, mask_dir)
            by_name = {image["name"]: image for image in run["images"]}
            latencies = [by_name[item["name"]]["latency_ms"] for item in items]
            empty = [name for name, image in by_name.items() if image.get("empty")]
            images = score_masks(frozen, items, mask_dir, latencies, empty)
            runs.append(
                {**run, "quality": aggregate(images), "worst": worst(images), "images": images}
            )
        results = {
            **source,
            "report_id": report_id,
            "created_at": created.isoformat(),
            "rescored_from": {
                "report_id": source["report_id"],
                "path": str(report),
                "results_sha256": _sha256(report / "results.json"),
                "benchmarked_at": source["created_at"],
            },
            "runs": runs,
            **_code_provenance(),
        }
        _finish(results, frozen, frozen_manifest, staged)
        destination = root / report_id
        _publish(staged, destination)
    return destination
