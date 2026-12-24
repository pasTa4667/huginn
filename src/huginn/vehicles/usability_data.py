"""Vehicle image usability data: taxonomy, mining signals, review batches and freezing.

Mining signals only *find* review candidates; labels always come from the review.
"""

import csv
import hashlib
import io
import json
import random
import shutil
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .background import decode_full
from .dataset import _snapshot_bytes
from .images import decode_image
from .source import _code_provenance, _publish, _safe_absolute, _sha256

REASONS = ("multiple_vehicles", "no_vehicle", "cut_off", "too_small", "artifacts")
OTHER = "other"  # reviewer-only catch-all; trains only the overall output
REVIEW_REASONS = (*REASONS, OTHER)
OUTPUTS = (*REASONS, "unusable")
LABELS = ("usable", "unusable")

# The product crops to the vehicle and shows it 180-200 px tall, so the vehicle's height
# in source pixels sets the upscale: < 40 px means > 5x at 200 px, which looks broken.
MIN_VEHICLE_HEIGHT = 40  # px in the source image; shorter vehicles are too_small
EDGE_MARGIN = 2  # px; a box this close to the left/right edge touches it
EDGE_CONTACT = 0.2  # share of the box height on a touched edge that is vehicle/background
FOREGROUND_ALPHA = 128
NEAR_WHITE = 235  # every RGB channel at least this counts as white canvas
LOW_JPEG_QUALITY = 50  # no source is below 30; the lowest few sit at 30-46
BLUR_WIDTH = 256  # px; the vehicle region is resized to this width before measuring blur
BLUR_THRESHOLD = 200.0  # Laplacian variance on grey inside the vehicle box (~0.5% of images)

# IJG standard luminance quantisation table (quality 50); order does not matter here.
_STANDARD_LUMINANCE = (
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
)  # fmt: skip


def edge_touch(box, size: tuple[int, int], margin: float = EDGE_MARGIN) -> tuple[str, ...]:
    """Sides ("left", "right") that the vehicle box touches; top and bottom are ignored."""
    sides = []
    if box[0] <= margin:
        sides.append("left")
    if box[2] >= size[0] - margin:
        sides.append("right")
    return tuple(sides)


def _foreground(image: Image.Image) -> np.ndarray:
    pixels = np.asarray(image.convert("RGBA"))
    return (pixels[..., 3] > FOREGROUND_ALPHA) & (pixels[..., :3].min(axis=2) < NEAR_WHITE)


def edge_contact(image: Image.Image, box) -> float:
    """Largest share of the box's rows whose pixel on a touched side edge is non-white.

    A tightly cropped vehicle touches the edge with a bumper or tyre tip only; a sliced
    vehicle (or a full-bleed photo background) fills much of the edge column.
    """
    sides = edge_touch(box, image.size)
    if not sides:
        return 0.0
    foreground = _foreground(image)
    top, bottom = max(0, int(box[1])), min(image.height, int(np.ceil(box[3])))
    if bottom <= top:
        return 0.0
    columns = {"left": 0, "right": image.width - 1}
    return max(float(foreground[top:bottom, columns[side]].mean()) for side in sides)


def too_small(box) -> bool:
    """The detected vehicle is shorter than MIN_VEHICLE_HEIGHT source pixels."""
    return box[3] - box[1] < MIN_VEHICLE_HEIGHT


def jpeg_quality(image: Image.Image) -> int | None:
    """IJG quality estimated from the luminance quantisation table; None if not a JPEG."""
    tables = getattr(image, "quantization", None)
    if not tables:
        return None
    table = sorted(tables[min(tables)])
    standard = sorted(_STANDARD_LUMINANCE)

    def distance(quality: int) -> int:
        scale = 5000 // quality if quality < 50 else 200 - 2 * quality
        scaled = (min(255, max(1, (value * scale + 50) // 100)) for value in standard)
        return sum(abs(a - b) for a, b in zip(scaled, table, strict=True))

    # Sorted values make the comparison independent of zigzag vs natural order.
    return min(range(1, 101), key=distance)


def blur_score(image: Image.Image, box=None) -> float:
    """Variance of the 4-neighbour Laplacian on grey, inside ``box`` if given.

    The region is first resized to BLUR_WIDTH so large sharp photos and small
    upscaled ones are compared at the same scale.
    """
    grey = image.convert("RGBA")
    flat = Image.alpha_composite(Image.new("RGBA", grey.size, "white"), grey).convert("L")
    if box is not None:
        flat = flat.crop(tuple(int(round(v)) for v in box))
    if flat.width >= 3:
        height = max(1, round(flat.height * BLUR_WIDTH / flat.width))
        flat = flat.resize((BLUR_WIDTH, height), Image.Resampling.LANCZOS)
    pixels = np.asarray(flat, dtype=np.float64)
    if pixels.shape[0] < 3 or pixels.shape[1] < 3:
        return 0.0
    laplacian = (
        pixels[:-2, 1:-1] + pixels[2:, 1:-1] + pixels[1:-1, :-2] + pixels[1:-1, 2:]
        - 4 * pixels[1:-1, 1:-1]
    )  # fmt: skip
    return float(laplacian.var())


MINING_FLAGS = ("cut_off", "too_small", "artifacts")


def mining_flags(size: tuple[int, int], box, *, contact: float, quality, blur: float) -> list:
    """Review-candidate flags for the largest vehicle box (None when nothing was detected)."""
    flags = []
    if box is not None and contact >= EDGE_CONTACT:
        flags.append("cut_off")
    if size[1] < MIN_VEHICLE_HEIGHT or (box is not None and too_small(box)):
        flags.append("too_small")
    if (quality is not None and quality < LOW_JPEG_QUALITY) or blur < BLUR_THRESHOLD:
        flags.append("artifacts")
    return flags


def open_raw(raw: bytes) -> Image.Image:
    """Open encoded bytes lazily, keeping format metadata such as JPEG tables."""
    return Image.open(io.BytesIO(raw))


# --- prepare --------------------------------------------------------------------------

ORIENTATION_DATASET = Path(
    "data/vehicles/datasets/20261201T201037.383566Z-d280e2e052ca46209d533aa61995e557"
)
GUIDE = Path(__file__).resolve().parents[3] / "docs" / "vehicle-usability-labeling-guide.md"
REVIEW_FIELDS = (
    "name",
    "sha256",
    "sheet_row",
    "label",
    "reasons",
    "note",
    "agent_label",
    "agent_reasons",
    "annotator",
    "checked_by",
    "checked_at",
)
# Sheet order of mining flags: likeliest unusable first. undecodable never enters the pool.
FLAG_ORDER = (
    "no_vehicle",
    "multiple_vehicles",
    "cut_off",
    "artifacts",
    "too_small",
    "multiple_vehicles_uncertain",
    "small_vehicle",
)
DARK, LIGHT = (24, 24, 28), (250, 250, 250)
LARGE_CELL = (480, 300)  # flagged rows: one per row, dark and light panels
LARGE_ROWS = 6
GRID_CELL = (200, 160)  # the rest: compact numbered grid
GRID_COLUMNS, GRID_ROWS = 6, 8


def _new_id() -> tuple[datetime, str]:
    created = datetime.now(UTC)
    return created, f"{created:%Y%m%dT%H%M%S.%fZ}-{uuid4().hex}"


def _json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(path: Path, fields, rows) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fields} for row in rows)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _panel(image: Image.Image, size: tuple[int, int], backdrop) -> Image.Image:
    """The image fitted (up or down) into ``size`` and composited on ``backdrop``."""
    panel = Image.new("RGB", size, backdrop)
    thumb = ImageOps.contain(image.convert("RGBA"), size, Image.Resampling.LANCZOS)
    offset = ((size[0] - thumb.width) // 2, (size[1] - thumb.height) // 2)
    panel.paste(thumb, offset, thumb)
    return panel


def write_large_sheets(items: list[tuple[str, Image.Image]], directory: Path, start: int = 1):
    """One image per row on dark and on light; ``items`` holds ``(label, RGBA image)``."""
    directory.mkdir(parents=True, exist_ok=True)
    width, height = LARGE_CELL
    inner = (width - 12, height - 30)
    for first in range(0, len(items), LARGE_ROWS):
        chunk = items[first : first + LARGE_ROWS]
        sheet = Image.new("RGB", (2 * width, len(chunk) * height), (128, 128, 128))
        draw = ImageDraw.Draw(sheet)
        for offset, (label, image) in enumerate(chunk):
            y = offset * height
            for column, backdrop in enumerate((DARK, LIGHT)):
                sheet.paste(_panel(image, inner, backdrop), (column * width + 6, y + 24))
            draw.rectangle((0, y, 2 * width, y + 20), fill=(0, 0, 0))
            draw.text((6, y + 4), label, fill=(255, 220, 0))
        sheet.save(directory / f"{start + first // LARGE_ROWS:03}.jpg", quality=90)
    return start + -(-len(items) // LARGE_ROWS)


def write_grid_sheets(items: list[tuple[str, Image.Image]], directory: Path, start: int = 1):
    """Compact numbered grid on light grey for a fast scan of (mostly) usable images."""
    directory.mkdir(parents=True, exist_ok=True)
    width, height = GRID_CELL
    per_sheet = GRID_COLUMNS * GRID_ROWS
    for first in range(0, len(items), per_sheet):
        chunk = items[first : first + per_sheet]
        lines = -(-len(chunk) // GRID_COLUMNS)
        sheet = Image.new("RGB", (GRID_COLUMNS * width, lines * height), (90, 90, 90))
        draw = ImageDraw.Draw(sheet)
        for offset, (label, image) in enumerate(chunk):
            x, y = offset % GRID_COLUMNS * width, offset // GRID_COLUMNS * height
            sheet.paste(_panel(image, (width - 6, height - 20), LIGHT), (x + 3, y + 17))
            draw.text((x + 4, y + 3), label, fill=(255, 220, 0))
        sheet.save(directory / f"{start + first // per_sheet:03}.jpg", quality=90)
    return start + -(-len(items) // per_sheet)


def _snapshot_inventory(snapshot: Path) -> tuple[dict, dict]:
    """Manifest and first-path-per-SHA-256 unique inventory rows of a snapshot."""
    manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    if _sha256(snapshot / "inventory.json") != manifest["inventory_sha256"]:
        raise ValueError("inventory checksum mismatch")
    unique = {}
    for row in sorted(
        json.loads((snapshot / "inventory.json").read_text(encoding="utf-8")),
        key=lambda row: row["path"],
    ):
        path = PurePosixPath(row["path"])
        if path.is_absolute() or ".." in path.parts or str(path) != row["path"]:
            raise ValueError(f"unsafe inventory path: {row['path']!r}")
        unique.setdefault(row["sha256"], row)
    return manifest, unique


def _orientation_splits(dataset: Path) -> dict[str, str]:
    """SHA-256 → orientation split for every image of the orientation dataset."""
    examples = json.loads((dataset / "examples.json").read_text(encoding="utf-8"))
    splits = json.loads((dataset / "splits.json").read_text(encoding="utf-8"))
    by_id = {row["image_id"]: row["sha256"] for row in examples}
    return {by_id[i]: name for name, ids in splits.items() for i in ids}


SIGNAL_KEYS = (
    "vehicles",
    "significant_vehicles",
    "top_score",
    "vehicle_width",
    "vehicle_height",
    "edge_contact",
    "jpeg_quality",
    "blur",
)


def prepare_batch(
    snapshot: str | Path,
    *,
    mining: str | Path,
    random_count: int = 1000,
    seed: int = 42,
    orientation_dataset: str | Path = ORIENTATION_DATASET,
    guide: str | Path = GUIDE,
    output_root: str | Path = "data/vehicles/usability/labeling",
) -> Path:
    """Publish a review batch: pool.json, blank review.csv, sheets, guide copy, manifest.

    The pool is unique by SHA-256: every mining candidate, every orientation-dataset
    image and ``random_count`` further seeded images. Undecodable images are listed
    in the manifest, never pooled. Sources, the mining run and the dataset are only read.
    """
    if random_count < 0:
        raise ValueError("random count must not be negative")
    snapshot, root = _safe_absolute(snapshot), _safe_absolute(output_root)
    mining, orientation = _safe_absolute(mining), _safe_absolute(orientation_dataset)
    guide = _safe_absolute(guide)
    for other in (snapshot, mining, orientation):
        if root == other or root in other.parents or other in root.parents:
            raise ValueError(f"input and output trees overlap: {other}")
    snapshot_manifest, unique = _snapshot_inventory(snapshot)
    detections = {row["sha256"]: row for row in _read_jsonl(mining / "detections.jsonl")}
    orientation_split = _orientation_splits(orientation)
    unknown = (detections.keys() | orientation_split.keys()) - unique.keys()
    if unknown:
        raise ValueError(f"{len(unknown)} mining/orientation images are not in the snapshot")

    entries: dict[str, dict] = {}

    def add(sha: str, origin: str) -> None:
        entries.setdefault(sha, {"origins": []})["origins"].append(origin)

    for sha in sorted(detections):
        if detections[sha]["flags"]:
            add(sha, "mining")
    for sha in sorted(orientation_split):
        add(sha, "orientation")
    order = sorted(unique)
    random.Random(seed).shuffle(order)
    rows, images, exclusions, drawn = [], {}, [], 0
    for sha in [*entries, *order]:
        if sha in images or any(e["sha256"] == sha for e in exclusions):
            continue
        is_random = sha not in entries
        if is_random and drawn >= random_count:
            continue
        source = unique[sha]
        try:
            image = decode_full(_snapshot_bytes(snapshot, source))
        except ValueError as exc:
            exclusions.append({"sha256": sha, "path": source["path"], "reason": str(exc)})
            continue
        if is_random:
            add(sha, "random")
            drawn += 1
        mined = detections.get(sha, {})
        rows.append(
            {
                "name": f"{sha[:16]}{PurePosixPath(source['path']).suffix.lower()}",
                "sha256": sha,
                "path": source["path"],
                "size_bytes": source["size_bytes"],
                "width": image.width,
                "height": image.height,
                "origins": entries[sha]["origins"],
                "orientation_split": orientation_split.get(sha),
                "mining_flags": [f for f in mined.get("flags", []) if f != "undecodable"],
                **{key: mined.get(key) for key in SIGNAL_KEYS},
            }
        )
        images[sha] = image
    if drawn < random_count:
        raise ValueError(f"only {drawn} of {random_count} random images are decodable")

    def rank(row):
        flags = [FLAG_ORDER.index(f) for f in row["mining_flags"] if f in FLAG_ORDER]
        return (min(flags), row["sha256"]) if flags else (len(FLAG_ORDER), "")

    flagged = sorted((r for r in rows if rank(r)[0] < len(FLAG_ORDER)), key=rank)
    rest = [r for r in rows if rank(r)[0] == len(FLAG_ORDER)]
    random.Random(seed + 1).shuffle(rest)  # interleave orientation and random images
    rows = flagged + rest
    for number, row in enumerate(rows, start=1):
        row["sheet_row"] = number

    def label(row, long):
        text = f"{row['sheet_row']} {row['name']} {row['width']}x{row['height']}"
        return f"{text} {' '.join(row['mining_flags'])}" if long else str(row["sheet_row"])

    created, batch_id = _new_id()
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=root) as temporary:
        staged = Path(temporary) / "batch"
        staged.mkdir()
        _json(staged / "pool.json", rows)
        _write_csv(staged / "review.csv", REVIEW_FIELDS, rows)
        raw_guide = guide.read_bytes()
        (staged / "labeling-guide.md").write_bytes(raw_guide)
        sheets = staged / "sheets"
        page = write_large_sheets([(label(r, True), images[r["sha256"]]) for r in flagged], sheets)
        write_grid_sheets([(label(r, False), images[r["sha256"]]) for r in rest], sheets, page)
        counts = {
            origin: sum(origin in r["origins"] for r in rows)
            for origin in ("mining", "orientation", "random")
        }
        _json(
            staged / "manifest.json",
            {
                "format_version": 1,
                "kind": "usability-review-batch",
                "batch_id": batch_id,
                "created_at": created.isoformat(),
                "snapshot_path": str(snapshot),
                "snapshot_manifest_sha256": _sha256(snapshot / "manifest.json"),
                "inventory_sha256": snapshot_manifest["inventory_sha256"],
                "mining_path": str(mining),
                "mining_detections_sha256": _sha256(mining / "detections.jsonl"),
                "orientation_dataset_path": str(orientation),
                "orientation_manifest_sha256": _sha256(orientation / "manifest.json"),
                "seed": seed,
                "random_requested": random_count,
                "pool_size": len(rows),
                "flagged_rows": len(flagged),
                "origin_counts": counts,
                "flag_counts": {
                    flag: sum(flag in r["mining_flags"] for r in rows) for flag in FLAG_ORDER
                },
                "exclusions": exclusions,
                "sheets": {
                    "flagged": f"rows 1-{len(flagged)}: one per row on dark and light",
                    "rest": f"rows {len(flagged) + 1}-{len(rows)}: compact numbered grid",
                },
                "guide_sha256": hashlib.sha256(raw_guide).hexdigest(),
                "pool_sha256": _sha256(staged / "pool.json"),
                **_code_provenance(),
            },
        )
        destination = root / batch_id
        _publish(staged, destination)
    return destination


# --- agent review ---------------------------------------------------------------------

AGENT_FIELDS = ("label", "reasons", "note")


def read_review(batch: Path) -> list[dict]:
    with (batch / "review.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != REVIEW_FIELDS:
            raise ValueError("review.csv header does not match the review fields")
        return list(reader)


def check_decision(label: str, reasons: list[str], note: str) -> None:
    """One review decision is consistent: known label/reasons, reasons iff unusable."""
    if label not in LABELS:
        raise ValueError(f"unknown label {label!r}")
    unknown = set(reasons) - set(REVIEW_REASONS)
    if unknown:
        raise ValueError(f"unknown reasons {sorted(unknown)}")
    if len(set(reasons)) != len(reasons):
        raise ValueError("repeated reason")
    if label == "unusable" and not reasons:
        raise ValueError("unusable needs at least one reason")
    if label == "usable" and reasons:
        raise ValueError("usable cannot have reasons")
    if OTHER in reasons and not note.strip():
        raise ValueError("'other' needs a note")


def apply_agent_review(batch: str | Path, decisions: dict[str, dict]) -> dict:
    """Write the agent's first pass into review.csv and render agent-sheets/.

    ``decisions`` maps every row name to ``{"label", "reasons", "note"}``. Only the
    label, agent and annotator columns are written; ``checked_by``/``checked_at`` are
    never touched, and a batch with any checked row is refused.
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
    for name, decision in decisions.items():
        if set(decision) - set(AGENT_FIELDS):
            raise ValueError(f"{name}: agent decisions may only set {', '.join(AGENT_FIELDS)}")
        check_decision(
            decision["label"], list(decision.get("reasons", [])), decision.get("note", "")
        )
    for row in rows:
        decision = decisions[row["name"]]
        reasons = " ".join(decision.get("reasons", []))
        row |= {
            "label": decision["label"],
            "reasons": reasons,
            "note": decision.get("note", ""),
            "agent_label": decision["label"],
            "agent_reasons": reasons,
            "annotator": "agent",
        }
    staged = batch / ".review.csv.tmp"
    staged.unlink(missing_ok=True)
    _write_csv(staged, REVIEW_FIELDS, rows)
    staged.replace(batch / "review.csv")

    manifest = json.loads((batch / "manifest.json").read_text(encoding="utf-8"))
    pool = {row["name"]: row for row in json.loads((batch / "pool.json").read_text())}
    flagged = [row for row in rows if row["label"] == "unusable"]
    sheets = batch / "agent-sheets"
    if sheets.exists():
        shutil.rmtree(sheets)
    items = []
    snapshot = Path(manifest["snapshot_path"])
    for row in flagged:
        entry = pool[row["name"]]
        image = decode_full(_snapshot_bytes(snapshot, entry))
        text = (
            f"{row['sheet_row']} {row['name']} {entry['width']}x{entry['height']} {row['reasons']}"
        )
        items.append((text, image))
    write_large_sheets(items, sheets)
    counts = {
        "rows": len(rows),
        "usable": len(rows) - len(flagged),
        "unusable": len(flagged),
        "reasons": {
            reason: sum(reason in row["reasons"].split() for row in flagged)
            for reason in REVIEW_REASONS
        },
    }
    _json(sheets / "summary.json", counts)
    return counts


# --- freeze ---------------------------------------------------------------------------

SPLIT_FRACTIONS = {"train": 0.70, "validation": 0.15, "test": 0.15}
SPLITS = tuple(SPLIT_FRACTIONS)
MINIMUMS = {"usable": 1500, "unusable": 40, "unusable_per_eval_split": 8}  # SPEC; warn only


def check_human(row: dict) -> None:
    """A review row names its human checker and the UTC time of the check."""
    name = row["name"]
    if not row["checked_by"].strip() or not row["checked_at"].strip():
        raise ValueError(f"{name}: not checked (checked_by and checked_at are required)")
    try:
        checked = datetime.fromisoformat(row["checked_at"])
    except ValueError:
        raise ValueError(f"{name}: checked_at is not an ISO time") from None
    offset = checked.utcoffset()
    if offset is None or offset.total_seconds() != 0:
        raise ValueError(f"{name}: checked_at must be UTC")


def _check_row(row: dict) -> None:
    """One human-checked review row: checker, UTC time and a consistent decision."""
    check_human(row)
    name = row["name"]
    try:
        check_decision(row["label"], row["reasons"].split(), row["note"])
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from None


def assign_splits(rows: list[dict], seed: int = 42) -> tuple[dict, dict]:
    """Grouped, stratified 70/15/15 splits; returns ``(splits, group by name)``.

    Rows sharing a SHA-256 or a v1 pixel hash form one group. A group with an
    orientation-dataset image keeps that image's orientation split (the frozen encoder
    never trained on usability validation/test images). Other groups go, largest first
    after a seeded shuffle, to the split that best keeps size and usable/unusable
    fractions on target.
    """
    parent = {row["name"]: row["name"] for row in rows}

    def find(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    first_by_key = {}
    for row in sorted(rows, key=lambda r: r["name"]):
        for key in (("sha", row["sha256"]), ("pixel", row["pixel_sha256"])):
            other = first_by_key.setdefault(key, row["name"])
            a, b = sorted((find(other), find(row["name"])))
            parent[b] = a
    members = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["name"]):
        members[find(row["name"])].append(row)
    groups = {row["name"]: min(r["name"] for r in members[find(row["name"])]) for row in rows}

    totals = Counter(row["label"] for row in rows)
    splits = {name: [] for name in SPLITS}
    assigned = {name: Counter() for name in SPLITS}
    free = []
    for group in sorted(members.values(), key=lambda g: g[0]["name"]):
        pinned = {r["orientation_split"] for r in group if r["orientation_split"]}
        if len(pinned) > 1:
            raise ValueError(f"group {group[0]['name']} spans orientation splits {sorted(pinned)}")
        if pinned:
            (name,) = pinned
            splits[name].extend(r["name"] for r in group)
            assigned[name].update(r["label"] for r in group)
        else:
            free.append(group)
    random.Random(seed).shuffle(free)
    free.sort(key=lambda group: -len(group))
    for group in free:
        counts, size = Counter(r["label"] for r in group), len(group)

        def cost(name, counts=counts, size=size):
            fraction = SPLIT_FRACTIONS[name]
            total = sum(
                ((assigned[name][c] + counts[c] - fraction * totals[c]) ** 2
                 - (assigned[name][c] - fraction * totals[c]) ** 2) / (fraction * totals[c])
                for c in LABELS
                if totals[c]
            )  # fmt: skip
            target = fraction * len(rows)
            current = len(splits[name])
            return total + ((current + size - target) ** 2 - (current - target) ** 2) / target

        name = min(SPLITS, key=cost)
        splits[name].extend(r["name"] for r in group)
        assigned[name].update(counts)
    return {name: sorted(names) for name, names in splits.items()}, groups


def _counts(examples: list[dict]) -> dict:
    unusable = [e for e in examples if e["label"] == "unusable"]
    return {
        "rows": len(examples),
        "usable": len(examples) - len(unusable),
        "unusable": len(unusable),
        "reasons": {r: sum(r in e["reasons"] for e in unusable) for r in REVIEW_REASONS},
    }


def _agreement(examples: list[dict]) -> dict:
    """Agent first pass vs the human-checked label (and reasons where both say unusable)."""
    confusion = Counter(f"{e['agent_label']}->{e['label']}" for e in examples)
    both = [e for e in examples if e["agent_label"] == e["label"] == "unusable"]
    return {
        "label": {"agree": sum(e["agent_label"] == e["label"] for e in examples),
                  "rows": len(examples)},
        "confusion": {f"{a}->{b}": confusion[f"{a}->{b}"] for a in LABELS for b in LABELS},
        "reasons_exact": {
            "agree": sum(set(e["agent_reasons"]) == set(e["reasons"]) for e in both),
            "rows": len(both),
        },
    }  # fmt: skip


def _warnings(examples: list[dict]) -> list[str]:
    counts = _counts(examples)
    warnings = []
    if counts["usable"] < MINIMUMS["usable"]:
        warnings.append(f"{counts['usable']} usable < {MINIMUMS['usable']} (spec minimum)")
    if counts["unusable"] < MINIMUMS["unusable"]:
        warnings.append(f"{counts['unusable']} unusable < {MINIMUMS['unusable']} (spec minimum)")
    for split in ("validation", "test"):
        n = sum(e["split"] == split and e["label"] == "unusable" for e in examples)
        if n < MINIMUMS["unusable_per_eval_split"]:
            minimum = MINIMUMS["unusable_per_eval_split"]
            warnings.append(f"{n} unusable in {split} < {minimum} (spec minimum)")
    return warnings


def freeze_dataset(
    batch: str | Path,
    *,
    approve_review: bool = False,
    output_root: str | Path = "data/vehicles/usability/datasets",
) -> Path:
    """Validate a human-checked review batch and publish a split usability dataset.

    Publishes images/, examples.json, splits.json, a copy of review.csv and a manifest
    (counts per split, label and reason; agent-vs-human agreement; spec warnings).
    The batch and the snapshot are only read; every freeze gets a new id.
    """
    if not approve_review:
        raise ValueError("freezing needs --approve-review after the human check of every row")
    batch, root = _safe_absolute(batch), _safe_absolute(output_root)
    if root == batch or root in batch.parents or batch in root.parents:
        raise ValueError(f"input and output trees overlap: {batch}")
    manifest = json.loads((batch / "manifest.json").read_text(encoding="utf-8"))
    if _sha256(batch / "pool.json") != manifest["pool_sha256"]:
        raise ValueError("pool.json checksum mismatch")
    pool = {r["name"]: r for r in json.loads((batch / "pool.json").read_text(encoding="utf-8"))}
    rows = read_review(batch)
    names = [row["name"] for row in rows]
    if len(set(names)) != len(names) or set(names) != pool.keys():
        raise ValueError("review names do not match pool.json (missing, extra or repeated)")
    for row in rows:
        if row["sha256"] != pool[row["name"]]["sha256"]:
            raise ValueError(f"{row['name']}: hash does not match pool.json")
        _check_row(row)

    snapshot = Path(manifest["snapshot_path"])
    raws, examples = {}, []
    for row in rows:
        entry = pool[row["name"]]
        raw = _snapshot_bytes(snapshot, entry)  # verifies size and SHA-256
        raws[row["name"]] = raw
        examples.append(
            {
                "name": row["name"],
                "sha256": row["sha256"],
                "pixel_sha256": hashlib.sha256(decode_image(raw).tobytes()).hexdigest(),
                "path": entry["path"],
                "width": entry["width"],
                "height": entry["height"],
                "label": row["label"],
                "reasons": row["reasons"].split(),
                "note": row["note"],
                "agent_label": row["agent_label"],
                "agent_reasons": row["agent_reasons"].split(),
                "checked_by": row["checked_by"],
                "checked_at": row["checked_at"],
                "origins": entry["origins"],
                "orientation_split": entry["orientation_split"],
                "mining_flags": entry["mining_flags"],
            }
        )
    splits, groups = assign_splits(examples)
    split_of = {name: split for split, members in splits.items() for name in members}
    for example in examples:
        example |= {"split": split_of[example["name"]], "group": groups[example["name"]]}
    warnings = _warnings(examples)

    created, dataset_id = _new_id()
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".freeze-", dir=root) as temporary:
        staged = Path(temporary) / "dataset"
        (staged / "images").mkdir(parents=True)
        for name, raw in raws.items():
            (staged / "images" / name).write_bytes(raw)
        _json(staged / "examples.json", examples)
        _json(staged / "splits.json", splits)
        shutil.copyfile(batch / "review.csv", staged / "review.csv")
        counts = {"all": _counts(examples)} | {
            split: {**_counts([e for e in examples if e["split"] == split]),
                    "groups": len({e["group"] for e in examples if e["split"] == split})}
            for split in SPLITS
        }  # fmt: skip
        _json(
            staged / "manifest.json",
            {
                "format_version": 1,
                "kind": "usability-dataset",
                "dataset_id": dataset_id,
                "created_at": created.isoformat(),
                "batch_path": str(batch),
                "batch_id": manifest["batch_id"],
                "batch_manifest_sha256": _sha256(batch / "manifest.json"),
                "pool_sha256": manifest["pool_sha256"],
                "review_sha256": _sha256(batch / "review.csv"),
                "snapshot_path": str(snapshot),
                "inventory_sha256": manifest["inventory_sha256"],
                "split_policy": (
                    "orientation-dataset images keep their orientation split (whole group); "
                    "other groups (SHA-256 or v1 pixel hash) seeded 42, largest first, "
                    "greedy towards 70/15/15 by size and usable/unusable"
                ),
                "split_fractions": SPLIT_FRACTIONS,
                "pixel_identity": "v1 SHA-256 EXIF/white-alpha/RGB/Lanczos padded 224-square bytes",
                "counts": counts,
                "agreement": _agreement(examples),
                "minimums": MINIMUMS,
                "warnings": warnings,
                "examples_sha256": _sha256(staged / "examples.json"),
                "splits_sha256": _sha256(staged / "splits.json"),
                **_code_provenance(),
            },
        )
        destination = root / dataset_id
        _publish(staged, destination)
    return destination
