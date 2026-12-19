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
"""

import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

from .background import decode_full
from .background_eval import load_frozen_set
from .dataset import _dhash, _snapshot_bytes
from .images import decode_image
from .source import _safe_absolute, _sha256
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
