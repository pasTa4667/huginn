"""Bounded, offline vehicle review batches. Preparation never assigns labels."""

import csv
import hashlib
import io
import json
import os
import random
import stat
import warnings
from collections import Counter, defaultdict, deque
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from uuid import uuid4

from PIL import Image, ImageDraw
from PIL import __version__ as pillow_version

from .images import MAX_BYTES, decode_image
from .source import (
    _code_provenance,
    _copy_file,
    _open_file,
    _publish,
    _safe_absolute,
    _sha256,
    _signature,
)

LABEL_FIELDS = (
    "image_id",
    "path",
    "sha256",
    "label",
    "review_status",
    "annotator_type",
    "annotator_id",
    "annotated_at",
    "exclusion_reason",
    "notes",
    "duplicate_group",
)
PAIR_FIELDS = (
    "first_id",
    "second_id",
    "kind",
    "distance",
    "decision",
    "reviewer",
    "reviewed_at",
    "notes",
)


def _write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fields} for row in rows)


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _dhash(image):
    pixels = list(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).get_flattened_data())
    return sum(
        (pixels[y * 9 + x] > pixels[y * 9 + x + 1]) << (y * 8 + x)
        for y in range(8)
        for x in range(8)
    )


def _duplicate_pairs(candidates, hashes):
    pairs = []
    for later, right in enumerate(candidates):
        for earlier in range(later):
            left = candidates[earlier]
            distance = (hashes[earlier][0] ^ hashes[later][0]).bit_count()
            mirrored = (hashes[earlier][0] ^ hashes[later][1]).bit_count()
            if left["sha256"] == right["sha256"]:
                kind = "byte"
            elif left["pixel_sha256"] == right["pixel_sha256"]:
                kind = "pixel"
            elif min(distance, mirrored) <= 4:
                kind = "perceptual_mirrored" if mirrored < distance else "perceptual"
            else:
                continue
            pairs.append(
                {
                    "first_id": left["image_id"],
                    "second_id": right["image_id"],
                    "kind": kind,
                    "distance": min(distance, mirrored),
                }
            )
    return pairs


def _snapshot_bytes(snapshot, row):
    """Verify inventory identity, retaining at most the shared decoder's byte limit."""
    name = row["path"]
    descriptor = _open_file(snapshot / "images", name)
    with os.fdopen(descriptor, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size != row["size_bytes"]:
            raise ValueError(f"snapshot file size/type mismatch: {name}")
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if checksum != row["sha256"]:
            raise ValueError(f"snapshot file checksum mismatch: {name}")
        stream.seek(0)
        raw = stream.read(MAX_BYTES + 1)
    if info.st_size <= MAX_BYTES and hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError(f"snapshot changed during read: {name}")
    return raw


def _dimensions(raw):
    """Read stored header dimensions only; undecodable headers get their own stratum.

    This is not eligibility validation: only selected files are fully decoded by
    the shared decoder. Raw dimensions deliberately precede EXIF/padding.
    """
    if len(raw) > MAX_BYTES:
        return None, None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as image:
                return image.size
    except (
        OSError,
        SyntaxError,
        ValueError,
        Image.DecompressionBombWarning,
        Image.DecompressionBombError,
    ):
        return None, None


def _candidate_order(inventory, seed):
    """Seeded round robin across folder/extension/stored-dimension strata."""
    rng = random.Random(seed)
    strata = defaultdict(list)
    for row in sorted(inventory, key=lambda row: row["path"]):
        path = PurePosixPath(row["path"])
        strata[
            (str(path.parent), path.suffix.lower(), row.get("width") or 0, row.get("height") or 0)
        ].append(row)
    keys = sorted(strata)
    rng.shuffle(keys)
    for key in keys:
        rng.shuffle(strata[key])
    queues = deque(deque(strata[key]) for key in keys)
    while queues:
        queue = queues.popleft()
        yield queue.popleft()
        if queue:
            queues.append(queue)


def prepare_candidates(
    snapshot: str | Path,
    *,
    candidate_count: int = 1200,
    seed: int = 42,
    output_root: str | Path = "data/vehicles/labeling",
) -> Path:
    """Publish at most 5,000 attempted candidates, exclusions and ID-linked sheets.

    Survey all snapshot headers, stratifying by folder, extension and exact stored
    width/height (unreadable headers form a separate stratum). Verify surveyed and
    selected bytes against the inventory; fully decode only the bounded pool.
    The snapshot is referenced, never modified or accessed through its external origin.
    Pixel identity is SHA-256 over version-1 normalized preview RGB bytes. dHash-v1
    (64 bits, Hamming <=4, normal/mirrored) only suggests pairs, never approves them.
    The O(n²) comparison is intentionally limited to this bounded review pool.
    """
    if not 1 <= candidate_count <= 5000:
        raise ValueError("candidate_count must be between 1 and 5000")
    snapshot, root = _safe_absolute(snapshot), _safe_absolute(output_root)
    if snapshot == root or snapshot in root.parents or root in snapshot.parents:
        raise ValueError("snapshot and output trees overlap")
    for name in ("manifest.json", "inventory.json", "images"):
        _safe_absolute(snapshot / name)
    manifest = json.loads((snapshot / "manifest.json").read_text())
    if _sha256(snapshot / "inventory.json") != manifest["inventory_sha256"]:
        raise ValueError("inventory checksum mismatch")
    inventory = json.loads((snapshot / "inventory.json").read_text())
    seen = set()
    for row in inventory:
        name = row["path"]
        path = PurePosixPath(name)
        if (
            not name
            or path.is_absolute()
            or ".." in path.parts
            or "\\" in name
            or str(path) != name
            or any(ord(c) < 32 for c in name)
            or name in seen
        ):
            raise ValueError("unsafe or duplicate inventory path")
        seen.add(name)
    surveyed = []
    for row in inventory:
        width, height = _dimensions(_snapshot_bytes(snapshot, row))
        surveyed.append({**row, "width": width, "height": height})
    selected = list(_candidate_order(surveyed, seed))[:candidate_count]
    candidates, exclusions, previews, hashes = [], [], [], []
    for row in selected:
        name = row["path"]
        raw = _snapshot_bytes(snapshot, row)
        checksum = row["sha256"]
        image_id = hashlib.sha256((name + "\0" + checksum).encode()).hexdigest()[:16]
        base = {**row, "image_id": image_id}
        try:
            preview = decode_image(raw)
        except ValueError as exc:
            exclusions.append({**base, "reason": str(exc)})
            continue
        pixel_hash = hashlib.sha256(preview.tobytes()).hexdigest()
        candidates.append(
            {**base, "pixel_sha256": pixel_hash, "selection_rank": len(candidates) + 1}
        )
        previews.append(preview)
        hashes.append((_dhash(preview), _dhash(preview.transpose(Image.Transpose.FLIP_LEFT_RIGHT))))
    pairs = _duplicate_pairs(candidates, hashes)
    created = datetime.now(UTC)
    batch_id = f"{created:%Y%m%dT%H%M%S.%fZ}-{uuid4().hex}"
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=root) as temporary:
        staged = Path(temporary) / "batch"
        (staged / "sheets").mkdir(parents=True)
        guide = files("huginn.vehicles").joinpath("labeling-guide.md").read_bytes()
        (staged / "labeling-guide.md").write_bytes(guide)
        _json(staged / "candidates.json", candidates)
        _write_csv(
            staged / "labels.csv",
            LABEL_FIELDS,
            [
                {**row, "review_status": "unreviewed", "duplicate_group": row["image_id"]}
                for row in candidates
            ],
        )
        _write_csv(staged / "exclusions.csv", ("image_id", "path", "sha256", "reason"), exclusions)
        _write_csv(staged / "duplicate_review.csv", PAIR_FIELDS, pairs)
        # 40 readable 224px thumbnails per sheet; each label carries its stable ID.
        for start in range(0, len(previews), 40):
            sheet = Image.new("RGB", (1120, 8 * 248), "#dddddd")
            draw = ImageDraw.Draw(sheet)
            for offset, preview in enumerate(previews[start : start + 40]):
                x, y = offset % 5 * 224, offset // 5 * 248
                sheet.paste(preview, (x, y))
                row = candidates[start + offset]
                draw.text(
                    (x + 3, y + 226), f"{start + offset + 1}: {row['image_id']}", fill="black"
                )
            sheet.save(staged / "sheets" / f"{start // 40 + 1:03}.jpg", quality=95)
        _json(
            staged / "manifest.json",
            {
                "format_version": 1,
                "batch_id": batch_id,
                "created_at": created.isoformat(),
                "snapshot_path": str(snapshot),
                "snapshot_manifest_sha256": _sha256(snapshot / "manifest.json"),
                "inventory_sha256": manifest["inventory_sha256"],
                "seed": seed,
                "candidate_count_requested": candidate_count,
                "attempted": len(selected),
                "eligible": len(candidates),
                "excluded": len(exclusions),
                "suggested_pairs": len(pairs),
                "selection": "v2 seeded folder/extension/width/height round robin; bounded pool",
                "dimension_survey_count": len(surveyed),
                "dimension_coverage": (
                    "exact stored header dimensions across snapshot; unreadable headers form "
                    "a separate stratum; only selected files fully decoded; no cropping"
                ),
                "pixel_identity": "v1 SHA-256 EXIF/white-alpha/RGB/Lanczos padded 224-square bytes",
                "perceptual": "dHash-v1 9x8 gray Lanczos; normal/mirror Hamming <=4",
                "duplicate_policy": "pending visual review; provisional singleton groups",
                "limitations": "bounded pool; dHash misses variants and suggests unrelated images",
                "pillow_version": pillow_version,
                "guide_sha256": hashlib.sha256(guide).hexdigest(),
                "candidates_sha256": _sha256(staged / "candidates.json"),
                **_code_provenance(),
            },
        )
        destination = root / batch_id
        _publish(staged, destination)
    return destination


CLASS_ORDER = ("left", "right")
# Reviewed images without a learnable lateral direction are excluded, not a class;
# at inference, uncertainty is handled by abstention (see training.decide).
EXCLUDED = "excluded"
EXCLUSION_REASONS = frozenset(
    {"front_rear", "ambiguous_crop", "multiple_vehicles", "no_vehicle", "insufficient_evidence"}
)
SPLIT_FRACTIONS = {"train": 0.70, "validation": 0.15, "test": 0.15}
HOLDOUT_ROOT = Path("data/vehicles/datasets/.holdouts")
MAX_METADATA_BYTES = 128 * 1024 * 1024
REVIEW_FILES = ("labels.csv", "exclusions.csv", "duplicate_review.csv", "labeling-guide.md")


def _relative_name(name):
    path = PurePosixPath(name)
    if (
        not name
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in name
        or str(path) != name
        or any(ord(c) < 32 for c in name)
    ):
        raise ValueError(f"unsafe artifact path: {name!r}")
    return name


def _read_bytes(root, name, limit=MAX_METADATA_BYTES):
    _relative_name(name)
    with os.fdopen(_open_file(root, name), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError(f"file type/size limit: {name}")
        raw = stream.read(limit + 1)
        if len(raw) > limit or _signature(info) != _signature(os.fstat(stream.fileno())):
            raise ValueError(f"file changed or size limit: {name}")
    return raw


def _csv_rows(raw, fields, name):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""), strict=True)
    values = list(reader)
    if reader.fieldnames != list(fields) or any(
        None in row or None in row.values() for row in values
    ):
        raise ValueError(f"invalid CSV header/row width: {name}")
    return values


def _utc_time(value):
    timestamp = datetime.fromisoformat(value)
    if timestamp.utcoffset() is None or timestamp.utcoffset().total_seconds() != 0:
        raise ValueError("review timestamp must be UTC")


def _validate_pairs(raw, labels, required):
    by_id = {r["image_id"]: r for r in labels}
    required = {frozenset((p["first_id"], p["second_id"])): p for p in required}
    seen, parents = set(), {i: i for i in by_id}

    def group(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for pair in _csv_rows(raw, PAIR_FIELDS, "duplicate_review.csv"):
        a, b = pair["first_id"], pair["second_id"]
        key = frozenset((a, b))
        if a == b or a not in by_id or b not in by_id or key in seen:
            raise ValueError("invalid or repeated duplicate pair")
        seen.add(key)
        original = required.get(key)
        if original and any(str(original[k]) != pair[k] for k in ("kind", "distance")):
            raise ValueError("modified duplicate suggestion")
        if not original and (not pair["kind"].startswith("manual") or pair["distance"]):
            raise ValueError("additional duplicate pairs must be manual with blank distance")
        if (
            pair["decision"] not in {"same_group", "different"}
            or not pair["reviewer"].strip()
            or not pair["notes"].strip()
        ):
            raise ValueError("unresolved duplicate decision or missing reviewer/notes")
        _utc_time(pair["reviewed_at"])
        same = pair["decision"] == "same_group"
        if same != (by_id[a]["duplicate_group"] == by_id[b]["duplicate_group"]):
            raise ValueError("duplicate decision/group mismatch")
        if original and original["kind"] in {"byte", "pixel"}:
            if not same or by_id[a]["label"] != by_id[b]["label"]:
                raise ValueError("equal byte/pixel identities require one group and label")
        if same:
            parents[group(b)] = group(a)
    if required.keys() - seen:
        raise ValueError("missing original duplicate suggestions")
    roots, names = {}, {}
    for row in labels:
        root, name = group(row["image_id"]), row["duplicate_group"]
        if roots.setdefault(root, name) != name or names.setdefault(name, root) != root:
            raise ValueError("duplicate groups require connected reviewed same-group decisions")


def _validate_batch(batch):
    # Capture every root-level review/lineage/attribution file once; sheets are
    # presentation only. Never read the external origin recorded in a snapshot.
    inputs, remaining = {}, MAX_METADATA_BYTES
    for path in sorted(batch.iterdir()):
        _safe_absolute(path)
        if path.is_dir():
            if path.name != "sheets":
                raise ValueError("unexpected directory in labeling batch")
            continue
        raw = _read_bytes(batch, path.name, remaining)
        inputs[path.name] = raw
        remaining -= len(raw)
    manifest = json.loads(inputs["manifest.json"])
    if manifest["format_version"] != 1:
        raise ValueError("unsupported preparation format")
    for name, key in (
        ("candidates.json", "candidates_sha256"),
        ("labeling-guide.md", "guide_sha256"),
    ):
        if hashlib.sha256(inputs[name]).hexdigest() != manifest[key]:
            raise ValueError(f"preparation checksum mismatch: {name}")
    snapshot = _safe_absolute(manifest["snapshot_path"])
    source_raw = _read_bytes(snapshot, "manifest.json")
    source_manifest = json.loads(source_raw)
    inventory_raw = _read_bytes(snapshot, "inventory.json")
    if (
        hashlib.sha256(source_raw).hexdigest() != manifest["snapshot_manifest_sha256"]
        or hashlib.sha256(inventory_raw).hexdigest() != manifest["inventory_sha256"]
        or source_manifest["inventory_sha256"] != manifest["inventory_sha256"]
        or source_manifest["format_version"] != 1
    ):
        raise ValueError("source manifest/inventory checksum mismatch")
    inventory = {}
    for row in json.loads(inventory_raw):
        name = _relative_name(row["path"])
        if name in inventory:
            raise ValueError("duplicate source inventory path")
        inventory[name] = row
    candidates = json.loads(inputs["candidates.json"])
    if not 1 <= len(candidates) <= 5000 or len(candidates) != manifest["eligible"]:
        raise ValueError("invalid candidate count")
    labels = _csv_rows(inputs["labels.csv"], LABEL_FIELDS, "labels.csv")
    if len(labels) != len(candidates):
        raise ValueError("missing or extra labels")
    seen, hashes = set(), []
    for rank, (candidate, label) in enumerate(zip(candidates, labels, strict=True), 1):
        name = _relative_name(candidate["path"])
        identity = hashlib.sha256((name + "\0" + candidate["sha256"]).encode()).hexdigest()[:16]
        if (
            identity in seen
            or candidate["image_id"] != identity
            or candidate["selection_rank"] != rank
            or any(label[k] != candidate[k] for k in ("image_id", "path", "sha256"))
            or any(candidate[k] != inventory[name][k] for k in ("path", "sha256", "size_bytes"))
        ):
            raise ValueError("modified candidate/label/source context")
        seen.add(identity)
        raw = _snapshot_bytes(snapshot, candidate)
        preview = decode_image(raw)
        if hashlib.sha256(preview.tobytes()).hexdigest() != candidate[
            "pixel_sha256"
        ] or _dimensions(raw) != (candidate["width"], candidate["height"]):
            raise ValueError("candidate pixel/dimension checksum mismatch")
        hashes.append((_dhash(preview), _dhash(preview.transpose(Image.Transpose.FLIP_LEFT_RIGHT))))
        if (
            label["review_status"] != "reviewed"
            or label["label"] not in (*CLASS_ORDER, EXCLUDED)
            or label["annotator_type"] not in {"human", "agent"}
            or not label["annotator_id"].strip()
            or not label["notes"].strip()
            or not label["duplicate_group"].strip()
        ):
            raise ValueError("unreviewed/invalid label, annotation provenance or group")
        _utc_time(label["annotated_at"])
        if label["label"] == EXCLUDED:
            if label["exclusion_reason"] not in EXCLUSION_REASONS:
                raise ValueError("invalid exclusion reason")
        elif label["exclusion_reason"]:
            raise ValueError("directional label cannot have an exclusion reason")
    exclusions = _csv_rows(
        inputs["exclusions.csv"], ("image_id", "path", "sha256", "reason"), "exclusions.csv"
    )
    if len(exclusions) != manifest["excluded"]:
        raise ValueError("modified exclusion count")
    for row in exclusions:
        name = _relative_name(row["path"])
        original = inventory[name]
        identity = hashlib.sha256((name + "\0" + original["sha256"]).encode()).hexdigest()[:16]
        if row["image_id"] != identity or identity in seen or row["sha256"] != original["sha256"]:
            raise ValueError("modified or repeated exclusion context")
        seen.add(identity)
        try:
            decode_image(_snapshot_bytes(snapshot, original))
        except ValueError as exc:
            # Pillow's diagnostic may contain a process-specific BytesIO address.
            if row["reason"].split(": ", 1)[0] != str(exc).split(": ", 1)[0]:
                raise ValueError("modified technical exclusion category") from exc
        else:
            raise ValueError("technical exclusion is a decodable image")
    if len(seen) != manifest["attempted"]:
        raise ValueError("candidate/exclusion count mismatch")
    _validate_pairs(inputs["duplicate_review.csv"], labels, _duplicate_pairs(candidates, hashes))
    # Reviewed exclusions stay in the batch record but never enter the dataset.
    examples = [
        {**candidate, **label}
        for candidate, label in zip(candidates, labels, strict=True)
        if label["label"] != EXCLUDED
    ]
    return inputs, manifest, snapshot, examples


def _counts(examples, splits):
    by_id = {r["image_id"]: r for r in examples}
    return {
        name: {
            "total": len(ids),
            "classes": {c: sum(by_id[i]["label"] == c for i in ids) for c in CLASS_ORDER},
            "groups": len({by_id[i]["duplicate_group"] for i in ids}),
        }
        for name, ids in splits.items()
    }


def _check_readiness(examples, splits):
    totals = Counter(r["label"] for r in examples)
    if any(totals[c] < 50 for c in CLASS_ORDER):
        raise ValueError("readiness requires at least 50 examples per class overall")
    counts = _counts(examples, splits)
    for name, minimum in (("train", 1), ("validation", 10), ("test", 10)):
        if any(counts[name]["classes"][c] < minimum for c in CLASS_ORDER):
            raise ValueError(f"grouped split readiness failed: {name} requires {minimum}/class")
    return counts


def assign_splits(examples, *, test_hashes=None):
    """v1 largest-first seeded greedy class/size squared-error reduction.

    Whole groups only; deterministic sorted IDs break ties after seed-42 shuffle.
    A fixed holdout wins over stratification, never expanding into adjacent groups.
    No optimizer, quota repair, or fallback that weakens the readiness limits.
    """
    examples = sorted(examples, key=lambda r: r["image_id"])
    totals = Counter(r["label"] for r in examples)
    if any(totals[c] < 50 for c in CLASS_ORDER):
        raise ValueError("readiness requires at least 50 examples per class overall")
    grouped = defaultdict(list)
    for row in examples:
        grouped[row["duplicate_group"]].append(row)
    groups = list(grouped.values())
    random.Random(42).shuffle(groups)
    groups.sort(key=lambda group: -len(group))
    splits = {name: [] for name in SPLIT_FRACTIONS}
    assigned = {name: Counter() for name in splits}
    if test_hashes is not None:
        expected = Counter(test_hashes)
        actual = Counter(r["sha256"] for r in examples if r["sha256"] in expected)
        if actual != expected:
            raise ValueError("inherited holdout content is missing or expanded")
        for group in groups:
            held = [r["sha256"] in expected for r in group]
            if any(held) and not all(held):
                raise ValueError("duplicate group crosses the inherited holdout boundary")
            if all(held):
                splits["test"].extend(r["image_id"] for r in group)
                assigned["test"].update(r["label"] for r in group)
        groups = [g for g in groups if g[0]["sha256"] not in expected]
    for group in groups:
        counts = Counter(r["label"] for r in group)
        size = len(group)

        def cost(name, counts=counts, size=size):
            fraction = SPLIT_FRACTIONS[name]
            # Delta in squared error, normalized by the desired class/size counts.
            return sum(
                (
                    (assigned[name][c] + counts[c] - fraction * totals[c]) ** 2
                    - (assigned[name][c] - fraction * totals[c]) ** 2
                )
                / (fraction * totals[c])
                for c in CLASS_ORDER
            ) + (
                (len(splits[name]) + size - fraction * len(examples)) ** 2
                - (len(splits[name]) - fraction * len(examples)) ** 2
            ) / (fraction * len(examples))

        choices = ("train", "validation") if test_hashes is not None else tuple(splits)
        name = min(choices, key=cost)
        splits[name].extend(r["image_id"] for r in group)
        assigned[name].update(counts)
    splits = {name: sorted(ids) for name, ids in splits.items()}
    _check_readiness(examples, splits)
    return splits


def _content_id(hashes):
    return hashlib.sha256(("\n".join(sorted(hashes)) + "\n").encode()).hexdigest()


def _holdout(examples, splits, cohort, ledger_root):
    ids = set(splits["test"])
    hashes = sorted(r["sha256"] for r in examples if r["image_id"] in ids)
    return {
        "cohort_sha256": cohort,
        "holdout_id": _content_id(hashes),
        "test_sha256": hashes,
        "ledger_root": ledger_root,
    }


def _prior_holdout(root, cohort, selected_hashes, parent):
    """Refuse an overlapping changed cohort unless its lineage is explicit."""
    inherited = parent["holdout"] if parent is not None else None
    records = {}
    selected = set(selected_hashes)
    for directory in sorted(root.iterdir()) if root.exists() else ():
        if directory.name.startswith(".pin-"):
            continue
        record = json.loads(_read_bytes(directory, "holdout.json"))
        if _content_id(record["selection_sha256"]) != directory.name:
            raise ValueError("invalid holdout index content identity")
        if set(record["selection_sha256"]) & selected:
            records[directory.name] = record["holdout"]
    if cohort in records:
        if inherited and records[cohort] != inherited:
            raise ValueError("parent conflicts with the pinned holdout")
        inherited = records[cohort]
    if records and inherited is None:
        raise ValueError("overlapping derived cohort requires --parent-dataset")
    if any(holdout != inherited for holdout in records.values()):
        raise ValueError("overlapping cohorts have conflicting holdout lineage")
    return inherited


def _pin_holdout(root, cohort, selected_hashes, proposed):
    """Pin first split even if dataset publication is interrupted; never reserve test use.

    The tiny immutable local index prevents relabel/refreeze/alternate-root resets.
    Atomic no-replace handles concurrent callers; losers inherit the winner.
    A failed freeze may leave a conservative split pin, not a complete dataset.
    """
    root.mkdir(parents=True, exist_ok=True)
    destination = root / cohort
    with TemporaryDirectory(prefix=".pin-", dir=root) as temporary:
        staged = Path(temporary) / "holdout"
        staged.mkdir()
        _json(
            staged / "holdout.json",
            {"selection_sha256": sorted(selected_hashes), "holdout": proposed},
        )
        try:
            _publish(staged, destination)
        except FileExistsError:
            pass
    record = json.loads(_read_bytes(destination, "holdout.json"))
    if record["selection_sha256"] != sorted(selected_hashes):
        raise ValueError("pinned cohort content mismatch")
    return record["holdout"]


def freeze_dataset(
    labeling_directory,
    *,
    output_root="data/vehicles/datasets",
    review_approved=False,
    parent_dataset=None,
):
    """Validate checkpoint-A-attested review and publish independent frozen copies.

    No training/test inference. Derived cohorts must name their parent explicitly;
    the same content set automatically inherits its first pinned holdout, regardless
    of labels, group names, paths, batch IDs or output root. Keep the local holdout
    index and later test-use ledger with backups; neither is tamper protection.
    """
    if not review_approved:
        raise ValueError("checkpoint A review approval required; use --approve-review")
    batch, root = _safe_absolute(labeling_directory), _safe_absolute(output_root)
    pin_root = _safe_absolute(HOLDOUT_ROOT)
    try:
        inputs, preparation, snapshot, examples = _validate_batch(batch)
        for input_root in (batch, snapshot):
            if (
                pin_root == input_root
                or pin_root in input_root.parents
                or input_root in pin_root.parents
            ):
                raise ValueError("holdout index and input trees overlap")
        for input_root in (batch, snapshot, pin_root):
            if root == input_root or root in input_root.parents or input_root in root.parents:
                # The default datasets root intentionally contains its holdout index.
                if input_root == pin_root and root == pin_root.parent:
                    continue
                raise ValueError("input and output trees overlap")
        selected_hashes = [r["sha256"] for r in examples]
        cohort = _content_id(selected_hashes)
        parent = None
        if parent_dataset is not None:
            parent_path = _safe_absolute(parent_dataset)
            if any(path == parent_path or parent_path in path.parents for path in (root, pin_root)):
                raise ValueError("output/index and parent dataset trees overlap")
            parent = load_dataset(parent_path)["manifest"]
        inherited = _prior_holdout(pin_root, cohort, selected_hashes, parent)
        splits = assign_splits(
            examples, test_hashes=inherited["test_sha256"] if inherited else None
        )
        proposed = inherited or _holdout(
            examples, splits, cohort, str(pin_root.parent / ".final-test-evaluations")
        )
        pinned = _pin_holdout(pin_root, cohort, selected_hashes, proposed)
        if pinned != proposed:
            if inherited:
                raise ValueError("concurrent holdout lineage conflict")
            splits = assign_splits(examples, test_hashes=pinned["test_sha256"])
        if _holdout(examples, splits, pinned["cohort_sha256"], pinned["ledger_root"]) != pinned:
            raise ValueError("invalid pinned holdout identity")
        counts = _check_readiness(examples, splits)
    except (KeyError, TypeError, IndexError, UnicodeError, csv.Error) as exc:
        raise ValueError(f"invalid labeling batch: {exc}") from exc
    root.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC)
    dataset_id = f"{now:%Y%m%dT%H%M%S.%fZ}-{uuid4().hex}"
    with TemporaryDirectory(prefix=".freeze-", dir=root) as temporary:
        staged = Path(temporary) / "dataset"
        (staged / "images").mkdir(parents=True)
        (staged / "review").mkdir()
        for row in examples:
            path = _safe_absolute(snapshot / "images" / row["path"])
            checksum = _copy_file(
                snapshot / "images",
                row["path"],
                staged / "images" / row["path"],
                _signature(path.stat()),
            )
            if checksum != row["sha256"] or _sha256(staged / "images" / row["path"]) != checksum:
                raise ValueError("image checksum changed during freeze")
        for name, raw in inputs.items():
            target = staged / name if name in REVIEW_FILES else staged / "review" / name
            target.write_bytes(raw)
        _json(staged / "examples.json", examples)
        _json(staged / "splits.json", splits)
        _json(
            staged / "manifest.json",
            {
                "format_version": 1,
                "dataset_id": dataset_id,
                "frozen_at": now.isoformat(),
                "class_order": list(CLASS_ORDER),
                "selection_content_sha256": cohort,
                "source": {
                    "snapshot_path": str(snapshot),
                    "manifest_sha256": preparation["snapshot_manifest_sha256"],
                    "inventory_sha256": preparation["inventory_sha256"],
                },
                "labeling": {
                    "path": str(batch),
                    "batch_id": preparation["batch_id"],
                    "manifest_sha256": hashlib.sha256(inputs["manifest.json"]).hexdigest(),
                },
                "parent": {
                    "path": str(parent_path),
                    "dataset_id": parent["dataset_id"],
                    "manifest_sha256": _sha256(parent_path / "manifest.json"),
                }
                if parent
                else None,
                "review": {
                    "checkpoint_a_approved": True,
                    "checkpoint_b_approved": False,
                    "basis": "caller attestation; agent labels are not independent human truth",
                },
                "split_settings": {
                    "algorithm": "v1 seeded largest-group-first greedy class/size delta",
                    "seed": 42,
                    "fractions": SPLIT_FRACTIONS,
                    "test_inherited": inherited is not None or pinned != proposed,
                },
                "counts": counts,
                "review_excluded": preparation["eligible"] - len(examples),
                "split_deviations": {
                    name: {
                        c: counts[name]["classes"][c]
                        - fraction * sum(r["label"] == c for r in examples)
                        for c in CLASS_ORDER
                    }
                    for name, fraction in SPLIT_FRACTIONS.items()
                },
                "holdout": pinned,
                "limitations": (
                    "reviewed groups are fallible; residual photo/vehicle/source correlation"
                ),
                "file_sha256": {
                    p.relative_to(staged).as_posix(): _sha256(p)
                    for p in sorted(staged.rglob("*"))
                    if p.is_file()
                },
                **_code_provenance(),
            },
        )
        destination = root / dataset_id
        _publish(staged, destination)
    return destination


def load_dataset(directory):
    """Verify a self-contained dataset without reading its source or decoding images."""
    root = _safe_absolute(directory)
    try:
        manifest = json.loads(_read_bytes(root, "manifest.json"))
        if manifest["format_version"] != 1 or manifest["class_order"] != list(CLASS_ORDER):
            raise ValueError("unsupported dataset format/classes")
        checksums = manifest["file_sha256"]
        required = {
            "examples.json",
            "splits.json",
            *REVIEW_FILES,
            "review/manifest.json",
            "review/candidates.json",
        }
        if (
            not isinstance(checksums, dict)
            or not required <= checksums.keys()
            or "manifest.json" in checksums
        ):
            raise ValueError("incomplete dataset checksums")
        captured = {}
        for name, checksum in checksums.items():
            raw = _read_bytes(
                root, name, MAX_BYTES if name.startswith("images/") else MAX_METADATA_BYTES
            )
            if hashlib.sha256(raw).hexdigest() != checksum:
                raise ValueError(f"dataset checksum mismatch: {name}")
            if name in {"examples.json", "splits.json"}:
                captured[name] = json.loads(raw)
        examples, splits = captured["examples.json"], captured["splits.json"]
        if not isinstance(examples, list) or not isinstance(splits, dict):
            raise ValueError("invalid examples/splits schema")
        by_id = {r["image_id"]: r for r in examples}
        ids = [i for values in splits.values() for i in values]
        if (
            not 1 <= len(examples) <= 5000
            or len(by_id) != len(examples)
            or set(splits) != set(SPLIT_FRACTIONS)
            or Counter(ids) != Counter(by_id.keys())
            or any(r["label"] not in CLASS_ORDER for r in examples)
        ):
            raise ValueError("invalid dataset examples/split membership")
        group_splits = {}
        for name, values in splits.items():
            for identity in values:
                row = by_id[identity]
                if group_splits.setdefault(row["duplicate_group"], name) != name:
                    raise ValueError("duplicate group overlaps splits")
                image_path = "images/" + _relative_name(row["path"])
                if checksums.get(image_path) != row["sha256"]:
                    raise ValueError("missing image checksum/context")
        if _counts(examples, splits) != manifest["counts"]:
            raise ValueError("dataset count mismatch")
        _check_readiness(examples, splits)
        if (
            _holdout(
                examples,
                splits,
                manifest["holdout"]["cohort_sha256"],
                manifest["holdout"]["ledger_root"],
            )
            != manifest["holdout"]
            or _content_id(r["sha256"] for r in examples) != manifest["selection_content_sha256"]
        ):
            raise ValueError("holdout/content identity mismatch")
    except (KeyError, TypeError, IndexError, UnicodeError) as exc:
        raise ValueError(f"invalid frozen dataset: {exc}") from exc
    return {"path": root, "manifest": manifest, "examples": examples, "splits": splits}
