"""Offline review-batch and shared decoder contracts."""

import csv
import hashlib
import json
import random
import shutil
import socket
from collections import Counter

import pytest
from PIL import Image, ImageDraw

from huginn.cli import main
from huginn.vehicles import dataset, images, source


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("network forbidden")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)


@pytest.fixture
def snapshot(tmp_path):
    root = tmp_path / "original"
    root.mkdir()
    image = Image.new("RGB", (80, 40), "white")
    ImageDraw.Draw(image).rectangle((5, 5, 30, 25), fill="red")
    image.save(root / "a.png")
    (root / "b.png").write_bytes((root / "a.png").read_bytes())
    image.save(root / "c.bmp")
    image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(root / "d.png")
    (root / "bad.jpg").write_bytes(b"broken")
    image.save(root / "animated.gif", save_all=True, append_images=[Image.new("RGB", (80, 40))])
    return source.import_snapshot(root, output_root=tmp_path / "sources")


def test_deterministic_blank_review_and_isolation(snapshot, tmp_path):
    before = {p: source._sha256(p) for p in snapshot.rglob("*") if p.is_file()}
    original = snapshot.parent.parent / "original"
    original.rename(original.with_name("external-unavailable"))
    first = dataset.prepare_candidates(
        snapshot, candidate_count=20, output_root=tmp_path / "batches"
    )
    second = dataset.prepare_candidates(
        snapshot, candidate_count=20, output_root=tmp_path / "batches"
    )
    assert first != second
    assert (first / "candidates.json").read_bytes() == (second / "candidates.json").read_bytes()
    labels = rows(first / "labels.csv")
    assert len(labels) == 4
    assert all(r["review_status"] == "unreviewed" and not r["label"] for r in labels)
    assert all(r["image_id"] and r["sha256"] and r["duplicate_group"] for r in labels)
    exclusions = rows(first / "exclusions.csv")
    assert len(exclusions) == 2
    assert any("multiframe" in row["reason"] for row in exclusions)
    assert any("invalid or unsupported" in row["reason"] for row in exclusions)
    pairs = rows(first / "duplicate_review.csv")
    assert {p["kind"] for p in pairs} >= {"byte", "pixel", "perceptual_mirrored"}
    assert all(p["decision"] == "" for p in pairs)
    assert list((first / "sheets").glob("*.jpg"))
    manifest = json.loads((first / "manifest.json").read_text())
    assert manifest["guide_sha256"] == source._sha256(first / "labeling-guide.md")
    assert {p: source._sha256(p) for p in before} == before
    assert (
        main(
            [
                "vehicles",
                "prepare",
                str(snapshot),
                "--candidate-count",
                "4",
                "--output-root",
                str(tmp_path / "cli"),
            ]
        )
        == 0
    )


def test_decoder_transparency_padding_exif_and_limits(tmp_path, monkeypatch):
    path = tmp_path / "alpha.png"
    Image.new("RGBA", (40, 20), (255, 0, 0, 0)).save(path)
    result = images.decode_image(path)
    assert result.mode == "RGB" and result.size == (224, 224)
    assert result.getpixel((112, 112)) == (255, 255, 255)
    image = Image.new("RGB", (40, 20), "red")
    exif = Image.Exif()
    exif[274] = 6
    image.save(path, format="PNG", exif=exif)
    result = images.decode_image(path)
    assert result.getpixel((0, 112)) == (255, 255, 255)
    assert result.getpixel((112, 0)) == (255, 0, 0)
    monkeypatch.setattr(images, "MAX_BYTES", 1)
    with pytest.raises(ValueError, match="compressed"):
        images.decode_image(path)
    monkeypatch.setattr(images, "MAX_BYTES", 100000)
    monkeypatch.setattr(images, "MAX_PIXELS", 1)
    with pytest.raises(ValueError, match="pixels"):
        images.decode_image(path)


@pytest.mark.parametrize("attack", ["hash", "traversal", "symlink"])
def test_tampered_snapshot_rejected(snapshot, tmp_path, attack):
    inventory = json.loads((snapshot / "inventory.json").read_text())
    if attack == "hash":
        (snapshot / "images/a.png").write_bytes(b"tampered")
    elif attack == "symlink":
        target = snapshot / "images/a.png"
        target.unlink()
        target.symlink_to(tmp_path / "outside")
    else:
        inventory[0]["path"] = "../outside"
        raw = json.dumps(inventory).encode()
        (snapshot / "inventory.json").write_bytes(raw)
        manifest = json.loads((snapshot / "manifest.json").read_text())
        manifest["inventory_sha256"] = hashlib.sha256(raw).hexdigest()
        (snapshot / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises((ValueError, OSError)):
        dataset.prepare_candidates(snapshot, candidate_count=20, output_root=tmp_path / "output")
    assert not (tmp_path / "output").exists() or not list((tmp_path / "output").iterdir())


def test_pillow_bomb_warning_is_an_exclusion(tmp_path, monkeypatch):
    path = tmp_path / "image.png"
    Image.new("RGB", (20, 20)).save(path)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 300)
    with pytest.raises(ValueError, match="invalid or unsupported"):
        images.decode_image(path)


def test_overlap_and_seeded_bounded_pool(snapshot, tmp_path):
    with pytest.raises(ValueError, match="overlap"):
        dataset.prepare_candidates(snapshot, output_root=snapshot / "review")
    inventory = [{"path": f"folder{i % 3}/image{i}.png"} for i in range(30)]
    first = list(dataset._candidate_order(inventory, 42))
    assert first == list(dataset._candidate_order(list(reversed(inventory)), 42))
    assert first != list(dataset._candidate_order(inventory, 43))
    assert len({r["path"].split("/")[0] for r in first[:3]}) == 3
    batch = dataset.prepare_candidates(snapshot, candidate_count=2, output_root=tmp_path / "small")
    manifest = json.loads((batch / "manifest.json").read_text())
    assert manifest["attempted"] == 2
    assert manifest["eligible"] + manifest["excluded"] == 2


def test_dimension_strata_represented_before_repeats(tmp_path, monkeypatch):
    original = tmp_path / "original"
    original.mkdir()
    for index in range(12):
        Image.new("RGB", (80, 40), "red").save(original / f"wide{index}.png")
    Image.new("RGB", (40, 80), "blue").save(original / "tall.png")
    Image.new("RGB", (40, 40), "green").save(original / "square.png")
    snapshot = source.import_snapshot(original, output_root=tmp_path / "sources")
    decoded = []
    decode = dataset.decode_image

    def track(raw):
        decoded.append(raw)
        return decode(raw)

    monkeypatch.setattr(dataset, "decode_image", track)
    batch = dataset.prepare_candidates(
        snapshot, candidate_count=3, output_root=tmp_path / "batches"
    )
    candidates = json.loads((batch / "candidates.json").read_text())
    assert {(row["width"], row["height"]) for row in candidates} == {(80, 40), (40, 80), (40, 40)}
    assert len(decoded) == 3  # Header survey must not decode the full snapshot.
    manifest = json.loads((batch / "manifest.json").read_text())
    assert manifest["dimension_survey_count"] == 14
    assert "width/height" in manifest["selection"]


def test_dimension_order_is_seeded_and_inventory_order_independent():
    inventory = [
        {"path": f"image{i}.png", "width": 80 if i % 2 else 40, "height": 40} for i in range(30)
    ]
    first = list(dataset._candidate_order(inventory, 42))
    assert first == list(dataset._candidate_order(list(reversed(inventory)), 42))
    assert first != list(dataset._candidate_order(inventory, 43))
    for seed in range(10):
        selected = list(dataset._candidate_order(inventory, seed))[:2]
        assert len({(row["width"], row["height"]) for row in selected}) == 2


def test_dimension_survey_does_not_drop_invalid_headers(snapshot, tmp_path):
    batch = dataset.prepare_candidates(
        snapshot, candidate_count=20, output_root=tmp_path / "batches"
    )
    assert any(row["path"] == "bad.jpg" for row in rows(batch / "exclusions.csv"))
    for raw in (b"broken", b""):
        assert dataset._dimensions(raw) == (None, None)


def test_dimension_survey_checks_even_unselected_files(snapshot, tmp_path, monkeypatch):
    monkeypatch.setattr(
        dataset,
        "_candidate_order",
        lambda inventory, seed: (row for row in inventory if row["path"] != "a.png"),
    )
    (snapshot / "images/a.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="mismatch"):
        dataset.prepare_candidates(snapshot, candidate_count=1, output_root=tmp_path / "batches")
    assert not (tmp_path / "batches").exists()


def test_bounds_and_publication_failure(snapshot, tmp_path, monkeypatch):
    for count in (0, 5001):
        with pytest.raises(ValueError):
            dataset.prepare_candidates(snapshot, candidate_count=count)

    def fail(*args):
        raise OSError("publication failed")

    monkeypatch.setattr(dataset, "_publish", fail)
    with pytest.raises(OSError, match="publication"):
        dataset.prepare_candidates(snapshot, output_root=tmp_path / "output")
    assert not list((tmp_path / "output").iterdir())


@pytest.fixture
def reviewed_batch(tmp_path, monkeypatch):
    """Seventy-two independent images/class plus 72 reviewed exclusions, one cross-label group."""
    monkeypatch.setattr(dataset, "HOLDOUT_ROOT", tmp_path / "holdouts", raising=False)
    root = tmp_path / "original"
    root.mkdir()
    rng = random.Random(19)
    for index in range(216):
        image = Image.frombytes("RGB", (12, 8), rng.randbytes(12 * 8 * 3))
        image.save(root / f"{index:03}.png")
    snap = source.import_snapshot(root, output_root=tmp_path / "sources")
    batch = dataset.prepare_candidates(snap, candidate_count=216, output_root=tmp_path / "batches")
    labels = rows(batch / "labels.csv")
    for index, row in enumerate(labels):
        row.update(
            label=("left", "right", "excluded")[index % 3],
            review_status="reviewed",
            annotator_type="agent",
            annotator_id="synthetic-test-session",
            annotated_at="2026-01-01T00:00:00+00:00",
            exclusion_reason="front_rear" if index % 3 == 2 else "",
            notes="Synthetic fixture, not a visual annotation.",
        )
    labels[1]["duplicate_group"] = labels[0]["duplicate_group"]
    dataset._write_csv(batch / "reviewed.csv", dataset.LABEL_FIELDS, labels)
    (batch / "reviewed.csv").replace(batch / "labels.csv")
    pairs = [
        dict(
            first_id=labels[0]["image_id"],
            second_id=labels[1]["image_id"],
            kind="manual",
            distance="",
            decision="same_group",
            reviewer="test",
            notes="Same vehicle fixture",
            reviewed_at="2026-01-01T00:00:00Z",
        )
    ]
    (batch / "duplicate_review.csv").unlink()
    dataset._write_csv(batch / "duplicate_review.csv", dataset.PAIR_FIELDS, pairs)
    (batch / "ATTRIBUTION.md").write_text("Synthetic fixture authorship.\n")
    return batch


def freeze(batch, tmp_path, **kwargs):
    return dataset.freeze_dataset(
        batch, review_approved=True, output_root=tmp_path / "datasets", **kwargs
    )


def test_freeze_is_self_contained_grouped_and_reproducible(reviewed_batch, tmp_path):
    first = freeze(reviewed_batch, tmp_path)
    second = freeze(reviewed_batch, tmp_path)
    assert first != second
    examples = json.loads((first / "examples.json").read_text())
    splits = json.loads((first / "splits.json").read_text())
    manifest = json.loads((first / "manifest.json").read_text())
    assert splits == json.loads((second / "splits.json").read_text())
    assert manifest["holdout"] == json.loads((second / "manifest.json").read_text())["holdout"]
    assert manifest["class_order"] == ["left", "right"]
    assert manifest["review_excluded"] == 72
    assert manifest["review"]["checkpoint_a_approved"] is True
    assert manifest["review"]["checkpoint_b_approved"] is False
    assert manifest["split_settings"]["fractions"] == dict(train=0.70, validation=0.15, test=0.15)
    assert manifest["split_settings"]["seed"] == 42
    assert manifest["split_deviations"]
    assert len(examples) == 144
    assert all(r["label"] != "excluded" for r in examples)
    by_id = {r["image_id"]: r for r in examples}
    groups = {name: {by_id[i]["duplicate_group"] for i in ids} for name, ids in splits.items()}
    assert not groups["train"] & (groups["test"] | groups["validation"])
    assert not groups["validation"] & groups["test"]
    for name in splits:
        counts = Counter(by_id[i]["label"] for i in splits[name])
        assert min(counts.values()) >= (1 if name == "train" else 10)
        assert counts == manifest["counts"][name]["classes"]
    for name in ("labels.csv", "exclusions.csv", "duplicate_review.csv", "labeling-guide.md"):
        assert (first / name).read_bytes() == (reviewed_batch / name).read_bytes()
    assert (first / "review/ATTRIBUTION.md").read_bytes() == (
        reviewed_batch / "ATTRIBUTION.md"
    ).read_bytes()
    snap = json.loads((reviewed_batch / "manifest.json").read_text())["snapshot_path"]
    for row in examples:
        image = first / "images" / row["path"]
        original = source._safe_absolute(snap) / "images" / row["path"]
        assert source._sha256(image) == row["sha256"]
        assert image.stat().st_ino != original.stat().st_ino
    for name, checksum in manifest["file_sha256"].items():
        assert source._sha256(first / name) == checksum
    assert {p.relative_to(first).as_posix() for p in first.rglob("*") if p.is_file()} == {
        "manifest.json",
        *manifest["file_sha256"],
    }
    shutil.rmtree(source._safe_absolute(snap))
    shutil.rmtree(reviewed_batch)
    assert len(dataset.load_dataset(first)["examples"]) == 144


def test_freeze_requires_approval_before_reading(tmp_path, capsys):
    with pytest.raises(ValueError, match="checkpoint A"):
        dataset.freeze_dataset(tmp_path / "missing", output_root=tmp_path / "output")
    assert main(["vehicles", "freeze", str(tmp_path / "missing")]) == 1
    assert "checkpoint A" in capsys.readouterr().err
    assert not (tmp_path / "output").exists()


def change_csv(batch, name, fields, change):
    values = rows(batch / name)
    change(values)
    (batch / name).unlink()
    dataset._write_csv(batch / name, fields, values)


@pytest.mark.parametrize(
    "attack",
    [
        "unreviewed",
        "missing_label",
        "duplicate_id",
        "context",
        "authorship",
        "time",
        "reason",
        "group",
        "pending_pair",
        "missing_pair",
        "different_same_group",
        "source_manifest",
        "image",
        "guide",
        "candidates",
        "traversal",
        "symlink",
        "header",
    ],
)
def test_freeze_rejects_invalid_review(reviewed_batch, tmp_path, attack):
    label_changes = {
        "unreviewed": ("review_status", "unreviewed"),
        "missing_label": ("label", ""),
        "context": ("sha256", "0" * 64),
        "authorship": ("annotator_id", ""),
        "time": ("annotated_at", "2026-01-01"),
        "reason": ("exclusion_reason", "invented"),
        "group": ("duplicate_group", "separate"),
        "traversal": ("path", "../outside.png"),
    }
    if attack in label_changes:
        key, value = label_changes[attack]
        change_csv(
            reviewed_batch, "labels.csv", dataset.LABEL_FIELDS, lambda r: r[0].update({key: value})
        )
    elif attack == "duplicate_id":
        change_csv(reviewed_batch, "labels.csv", dataset.LABEL_FIELDS, lambda r: r.append(r[0]))
    elif attack in {"pending_pair", "missing_pair", "different_same_group"}:

        def change(values):
            if attack == "missing_pair":
                values.clear()
            else:
                values[0]["decision"] = "" if attack == "pending_pair" else "different"

        change_csv(reviewed_batch, "duplicate_review.csv", dataset.PAIR_FIELDS, change)
    elif attack == "header":
        (reviewed_batch / "labels.csv").write_text("bad,header\n")
    elif attack == "symlink":
        (reviewed_batch / "labels.csv").unlink()
        (reviewed_batch / "labels.csv").symlink_to(tmp_path / "original/000.png")
    elif attack == "source_manifest":
        m = json.loads((reviewed_batch / "manifest.json").read_text())
        (source._safe_absolute(m["snapshot_path"]) / "manifest.json").write_text("{}")
    elif attack == "image":
        m = json.loads((reviewed_batch / "manifest.json").read_text())
        (source._safe_absolute(m["snapshot_path"]) / "images/000.png").write_bytes(b"altered")
    else:
        target = "labeling-guide.md" if attack == "guide" else "candidates.json"
        (reviewed_batch / target).write_text("altered")
    with pytest.raises((ValueError, OSError)):
        freeze(reviewed_batch, tmp_path)
    assert not (tmp_path / "datasets").exists() or not list((tmp_path / "datasets").iterdir())


def test_readiness_does_not_split_groups_or_lower_minima(reviewed_batch, tmp_path):
    labels = [r for r in rows(reviewed_batch / "labels.csv") if r["label"] != "excluded"]
    with pytest.raises(ValueError, match="50"):
        dataset.assign_splits(labels[:99])
    for row in labels:
        row["duplicate_group"] = row["label"]
    with pytest.raises(ValueError, match="readiness"):
        dataset.assign_splits(labels)


def test_holdout_inherited_on_relabel_and_derived_versions(reviewed_batch, tmp_path):
    first = freeze(reviewed_batch, tmp_path)
    first_manifest = json.loads((first / "manifest.json").read_text())
    splits = json.loads((first / "splits.json").read_text())

    def relabel(values):
        for row in values:
            if row["label"] in {"left", "right"}:
                row["label"] = "right" if row["label"] == "left" else "left"

    change_csv(reviewed_batch, "labels.csv", dataset.LABEL_FIELDS, relabel)
    relocated = tmp_path / "relocated"
    shutil.copytree(first, relocated)
    second = dataset.freeze_dataset(
        reviewed_batch, review_approved=True, output_root=tmp_path / "elsewhere"
    )
    assert json.loads((second / "splits.json").read_text())["test"] == splits["test"]
    assert (
        json.loads((second / "manifest.json").read_text())["holdout"] == first_manifest["holdout"]
    )
    third = freeze(reviewed_batch, tmp_path, parent_dataset=relocated)
    assert json.loads((third / "manifest.json").read_text())["holdout"] == first_manifest["holdout"]
    # A new grouping may not drag additional images into an already fixed holdout.
    labels = rows(reviewed_batch / "labels.csv")
    test_row = next(r for r in labels if r["image_id"] in splits["test"])
    train_row = next(r for r in labels if r["image_id"] in splits["train"])
    train_row["duplicate_group"] = test_row["duplicate_group"]
    with pytest.raises(ValueError, match="holdout"):
        dataset.assign_splits(labels, test_hashes=first_manifest["holdout"]["test_sha256"])


def test_atomic_failure_and_no_overwrite(reviewed_batch, tmp_path, monkeypatch):
    real_publish = dataset._publish

    def fail(staged, destination):
        if staged.name == "dataset":
            raise OSError("publication failed")
        real_publish(staged, destination)

    monkeypatch.setattr(dataset, "_publish", fail)
    with pytest.raises(OSError, match="publication failed"):
        freeze(reviewed_batch, tmp_path)
    assert not list((tmp_path / "datasets").iterdir())
    monkeypatch.setattr(dataset, "_publish", real_publish)
    monkeypatch.setattr(dataset, "uuid4", lambda: type("ID", (), {"hex": "fixed"})())
    # Fix the clock so two publications have the same destination ID.
    clock = dataset.datetime
    now = clock.now(dataset.UTC)

    class FixedClock:
        now = staticmethod(lambda tz: now)
        fromisoformat = staticmethod(clock.fromisoformat)

    monkeypatch.setattr(dataset, "datetime", FixedClock)
    first = freeze(reviewed_batch, tmp_path)
    before = source._sha256(first / "manifest.json")
    with pytest.raises(FileExistsError):
        freeze(reviewed_batch, tmp_path)
    assert source._sha256(first / "manifest.json") == before


def test_freeze_cli_and_frozen_integrity(reviewed_batch, tmp_path, capsys):
    assert (
        main(
            [
                "vehicles",
                "freeze",
                str(reviewed_batch),
                "--approve-review",
                "--output-root",
                str(tmp_path / "datasets"),
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "holdout" in output and "validation" in output and "snapshot" in output
    frozen = next((tmp_path / "datasets").iterdir())
    (frozen / "labels.csv").write_text("altered")
    with pytest.raises(ValueError, match="checksum"):
        dataset.load_dataset(frozen)


def test_changed_cohort_requires_parent_and_retains_test(reviewed_batch, tmp_path):
    first = freeze(reviewed_batch, tmp_path)
    original_splits = json.loads((first / "splits.json").read_text())
    values = rows(reviewed_batch / "labels.csv")
    protected = {values[0]["image_id"], values[1]["image_id"]}
    removed = next(i for i in original_splits["train"] if i not in protected)
    change_csv(
        reviewed_batch,
        "labels.csv",
        dataset.LABEL_FIELDS,
        lambda rows: rows.__setitem__(slice(None), [r for r in rows if r["image_id"] != removed]),
    )
    candidates = json.loads((reviewed_batch / "candidates.json").read_text())
    candidates = [r for r in candidates if r["image_id"] != removed]
    for rank, row in enumerate(candidates, 1):
        row["selection_rank"] = rank
    dataset._json(reviewed_batch / "candidates.json", candidates)
    manifest = json.loads((reviewed_batch / "manifest.json").read_text())
    manifest.update(
        eligible=len(candidates),
        attempted=len(candidates),
        candidates_sha256=source._sha256(reviewed_batch / "candidates.json"),
    )
    dataset._json(reviewed_batch / "manifest.json", manifest)
    with pytest.raises(ValueError, match="parent-dataset"):
        freeze(reviewed_batch, tmp_path)
    derived = freeze(reviewed_batch, tmp_path, parent_dataset=first)
    assert json.loads((derived / "splits.json").read_text())["test"] == original_splits["test"]
    assert json.loads((derived / "manifest.json").read_text())["parent"]["dataset_id"] == first.name
    # An already registered cohort needs no parent again, even with overlapping aliases.
    repeated = freeze(reviewed_batch, tmp_path)
    assert (
        json.loads((repeated / "manifest.json").read_text())["holdout"]
        == json.loads((first / "manifest.json").read_text())["holdout"]
    )
    # Missing held-out content cannot be repaired by choosing another test set.
    labels = rows(reviewed_batch / "labels.csv")
    test_hashes = json.loads((first / "manifest.json").read_text())["holdout"]["test_sha256"]
    with pytest.raises(ValueError, match="holdout content"):
        dataset.assign_splits(
            [r for r in labels if r["image_id"] != original_splits["test"][0]],
            test_hashes=test_hashes,
        )


def test_original_duplicate_suggestions_cannot_be_deleted_or_cleared(snapshot, tmp_path):
    batch = dataset.prepare_candidates(
        snapshot, candidate_count=20, output_root=tmp_path / "batches"
    )
    labels = rows(batch / "labels.csv")
    for row in labels:
        row.update(
            label="right" if row["path"] == "d.png" else "left",
            review_status="reviewed",
            annotator_type="agent",
            annotator_id="test",
            annotated_at="2026-01-01T00:00:00Z",
            notes="Synthetic fixture",
            duplicate_group="one-mirrored-vehicle",
        )
    (batch / "labels.csv").unlink()
    dataset._write_csv(batch / "labels.csv", dataset.LABEL_FIELDS, labels)
    pairs = rows(batch / "duplicate_review.csv")
    assert {r["kind"] for r in pairs} >= {"byte", "pixel", "perceptual_mirrored"}
    for pair in pairs:
        pair.update(
            decision="same_group",
            reviewer="test",
            reviewed_at="2026-01-01T00:00:00Z",
            notes="Byte/pixel/mirrored versions of the fixture",
        )
    (batch / "duplicate_review.csv").unlink()
    dataset._write_csv(batch / "duplicate_review.csv", dataset.PAIR_FIELDS, pairs)
    # A mirrored pair can have opposite labels, while identical displayed pixels cannot.
    with pytest.raises(ValueError, match="50"):
        freeze(batch, tmp_path)
    fields = {r["path"]: r for r in labels}
    fields["b.png"]["label"] = "right"
    (batch / "labels.csv").unlink()
    dataset._write_csv(batch / "labels.csv", dataset.LABEL_FIELDS, labels)
    with pytest.raises(ValueError, match="one group and label"):
        freeze(batch, tmp_path)
    fields["b.png"]["label"] = "left"
    (batch / "labels.csv").unlink()
    dataset._write_csv(batch / "labels.csv", dataset.LABEL_FIELDS, labels)
    (batch / "duplicate_review.csv").unlink()
    dataset._write_csv(batch / "duplicate_review.csv", dataset.PAIR_FIELDS, pairs[1:])
    with pytest.raises(ValueError, match="missing original duplicate"):
        freeze(batch, tmp_path)


@pytest.mark.parametrize("attack", ["path", "missing_checksum", "overlap", "holdout", "schema"])
def test_frozen_loader_rejects_invalid_schema_and_paths(reviewed_batch, tmp_path, attack):
    frozen = freeze(reviewed_batch, tmp_path)
    manifest = json.loads((frozen / "manifest.json").read_text())
    if attack == "path":
        manifest["file_sha256"]["../outside"] = "0" * 64
    elif attack == "missing_checksum":
        del manifest["file_sha256"]["splits.json"]
    elif attack == "holdout":
        manifest["holdout"]["holdout_id"] = "0" * 64
    elif attack == "schema":
        manifest["file_sha256"] = []
    else:
        examples = json.loads((frozen / "examples.json").read_text())
        splits = json.loads((frozen / "splits.json").read_text())
        train_id, validation_id = splits["train"][0], splits["validation"][0]
        train_group = next(r["duplicate_group"] for r in examples if r["image_id"] == train_id)
        next(r for r in examples if r["image_id"] == validation_id)["duplicate_group"] = train_group
        dataset._json(frozen / "examples.json", examples)
        manifest["file_sha256"]["examples.json"] = source._sha256(frozen / "examples.json")
    dataset._json(frozen / "manifest.json", manifest)
    with pytest.raises((ValueError, OSError)):
        dataset.load_dataset(frozen)


def test_freeze_output_overlap_and_symlinks(reviewed_batch, tmp_path):
    with pytest.raises(ValueError, match="overlap"):
        dataset.freeze_dataset(
            reviewed_batch, review_approved=True, output_root=reviewed_batch / "nested"
        )
    linked = tmp_path / "linked"
    linked.symlink_to(reviewed_batch, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        freeze(linked, tmp_path)


def test_pin_concurrency_inherits_existing_winner(reviewed_batch, tmp_path, monkeypatch):
    first = freeze(reviewed_batch, tmp_path)
    pinned = json.loads((first / "manifest.json").read_text())["holdout"]
    # Simulate a caller whose prior-index read raced another successful first freeze.
    monkeypatch.setattr(dataset, "_prior_holdout", lambda *args: None)
    values = rows(reviewed_batch / "labels.csv")
    # Change class-to-ID distribution so a fresh stratifier proposes different test content.
    # Keep the same included content (excluded rows unchanged) but reshuffle directions.
    directional = [row for row in values if row["label"] != "excluded"]
    for i, row in enumerate(directional):
        row["label"] = ("left", "right")[i // 2 % 2]
    fresh = dataset.assign_splits(directional)["test"]
    assert fresh != json.loads((first / "splits.json").read_text())["test"]
    (reviewed_batch / "labels.csv").unlink()
    dataset._write_csv(reviewed_batch / "labels.csv", dataset.LABEL_FIELDS, values)
    second = freeze(reviewed_batch, tmp_path)
    assert json.loads((second / "manifest.json").read_text())["holdout"] == pinned


def test_parent_preserves_canonical_ledger_after_relocation(reviewed_batch, tmp_path, monkeypatch):
    original = freeze(reviewed_batch, tmp_path)
    parent_holdout = json.loads((original / "manifest.json").read_text())["holdout"]
    monkeypatch.setattr(dataset, "HOLDOUT_ROOT", tmp_path / "another-project/holdouts")
    derived = freeze(reviewed_batch, tmp_path, parent_dataset=original)
    frozen_holdout = json.loads((derived / "manifest.json").read_text())["holdout"]
    assert frozen_holdout == parent_holdout
    assert frozen_holdout["ledger_root"] == str(tmp_path / ".final-test-evaluations")
    repeated = freeze(reviewed_batch, tmp_path)
    assert json.loads((repeated / "manifest.json").read_text())["holdout"] == parent_holdout


def test_metadata_size_limit_before_publication(reviewed_batch, tmp_path):
    with (reviewed_batch / "oversized.json").open("wb") as stream:
        stream.truncate(dataset.MAX_METADATA_BYTES + 1)
    with pytest.raises(ValueError, match="size limit"):
        freeze(reviewed_batch, tmp_path)
    assert not (tmp_path / "datasets").exists()


def test_split_order_and_group_names_do_not_change_assignment(reviewed_batch):
    values = rows(reviewed_batch / "labels.csv")
    assigned = dataset.assign_splits(values)
    for row in values:
        row["duplicate_group"] = "renamed-" + row["duplicate_group"]
    assert dataset.assign_splits(list(reversed(values))) == assigned
    for name, ids in assigned.items():
        assert abs(len(ids) - len(values) * dataset.SPLIT_FRACTIONS[name]) < 3


def test_copy_failure_publishes_no_dataset_and_pin_is_reusable(
    reviewed_batch, tmp_path, monkeypatch
):
    copy = dataset._copy_file

    def fail(*args):
        raise OSError("copy failed")

    monkeypatch.setattr(dataset, "_copy_file", fail)
    with pytest.raises(OSError, match="copy failed"):
        freeze(reviewed_batch, tmp_path)
    assert not list((tmp_path / "datasets").iterdir())
    monkeypatch.setattr(dataset, "_copy_file", copy)
    assert dataset.load_dataset(freeze(reviewed_batch, tmp_path))["manifest"]["holdout"]
    assert not (tmp_path / ".final-test-evaluations").exists()


def test_frozen_loader_rejects_nonobject_splits(reviewed_batch, tmp_path):
    frozen = freeze(reviewed_batch, tmp_path)
    dataset._json(frozen / "splits.json", [])
    manifest = json.loads((frozen / "manifest.json").read_text())
    manifest["file_sha256"]["splits.json"] = source._sha256(frozen / "splits.json")
    dataset._json(frozen / "manifest.json", manifest)
    with pytest.raises(ValueError, match="schema"):
        dataset.load_dataset(frozen)


def test_outputs_cannot_mutate_parent_or_review_inputs(reviewed_batch, tmp_path, monkeypatch):
    parent = freeze(reviewed_batch, tmp_path)
    before = {p.relative_to(parent): source._sha256(p) for p in parent.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="overlap"):
        dataset.freeze_dataset(
            reviewed_batch,
            review_approved=True,
            parent_dataset=parent,
            output_root=parent / "nested",
        )
    assert {
        p.relative_to(parent): source._sha256(p) for p in parent.rglob("*") if p.is_file()
    } == before
    monkeypatch.setattr(dataset, "HOLDOUT_ROOT", reviewed_batch / ".holdouts")
    with pytest.raises(ValueError, match="overlap"):
        freeze(reviewed_batch, tmp_path)
    assert not (reviewed_batch / ".holdouts").exists()
