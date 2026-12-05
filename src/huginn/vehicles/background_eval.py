"""Research tooling for background removal: evaluation set, references, freeze, benchmark.

Flow: ``sample`` (seeded, stratified, deduplicated copies) → ``reference`` (teacher
drafts, tags, review sheets, review.csv) → human review → ``freeze`` → ``benchmark``.
Every artifact is staged and published atomically under a unique id; sources and
earlier artifacts are never modified.
"""

import csv
import json
import random
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw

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
    image = image.copy()
    image.thumbnail(box, Image.Resampling.LANCZOS)
    return image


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
            mask = background.combine_alpha(remover(background.flatten_on_white(image)), image)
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
