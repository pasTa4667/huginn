"""Research tooling for background removal: evaluation set, references, freeze, benchmark.

Flow: ``sample`` (seeded, stratified, deduplicated copies) → ``reference`` (teacher
drafts, tags, review sheets, review.csv) → human review → ``freeze`` → ``benchmark``.
Every artifact is staged and published atomically under a unique id; sources and
earlier artifacts are never modified.
"""

import json
import random
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from PIL import Image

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
