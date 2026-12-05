"""Offline contracts for vehicle background removal and its evaluation tooling."""

import io
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from huginn.vehicles import background


def _png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _box_mask(size, box, value=255):
    mask = Image.new("L", size, 0)
    mask.paste(value, box)
    return mask


@pytest.fixture
def fake_runtime(monkeypatch):
    """Stub onnxruntime and rembg so no weights are loaded or downloaded."""
    created = []
    ort = ModuleType("onnxruntime")
    ort.SessionOptions = lambda: SimpleNamespace(intra_op_num_threads=0, inter_op_num_threads=0)
    rembg = ModuleType("rembg")

    def new_session(name, *, sess_opts, providers):
        session = SimpleNamespace(
            name=name,
            options=sess_opts,
            providers=providers,
            predict=lambda image: [_box_mask(image.size, (1, 1, 3, 3))],
        )
        created.append(session)
        return session

    rembg.new_session = new_session
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setitem(sys.modules, "rembg", rembg)
    return created


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("bria-rmbg", "non-commercial"),
        ("atlascloud", "remote"),
        ("u2net_human_seg", "unknown model"),
    ],
)
def test_allowlist_rejects_unknown_remote_and_non_commercial(name, message):
    with pytest.raises(ValueError, match=message):
        background.model_spec(name)


def test_model_table_roles_and_licences():
    assert background.model_spec(background.TEACHER, role="teacher").licence == "MIT"
    with pytest.raises(ValueError, match="teacher, not a candidate"):
        background.model_spec(background.TEACHER, role="candidate")
    assert background.TEACHER not in background.candidates()
    assert {"u2net", "u2netp", "silueta", "isnet-general-use", "birefnet-general-lite"} <= set(
        background.candidates()
    )
    for spec in background.MODELS.values():
        assert spec.licence and spec.licence_url and spec.input
        assert spec.commercial is (None if spec.licence == "unknown" else True)


def test_threads_reach_session_options(fake_runtime):
    remover = background.create_remover("u2netp", threads=3)
    (session,) = fake_runtime
    assert session.name == "u2netp"
    assert session.options.intra_op_num_threads == 3
    assert session.options.inter_op_num_threads == 3
    assert session.providers == ["CPUExecutionProvider"]
    mask = remover(Image.new("RGB", (5, 4), "white"))
    assert mask.size == (5, 4)
    with pytest.raises(ValueError, match="at least 1"):
        background.session_options(0)


def test_missing_optional_group_has_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(RuntimeError, match="uv sync --group background"):
        background.session_options(2)


def test_flatten_on_white():
    image = Image.new("RGBA", (2, 1), (0, 0, 0, 0))
    image.putpixel((1, 0), (0, 0, 0, 255))
    flat = background.flatten_on_white(image)
    assert flat.mode == "RGB"
    assert list(flat.get_flattened_data()) == [(255, 255, 255), (0, 0, 0)]


def test_combine_alpha_takes_minimum_of_model_and_original():
    image = Image.new("RGBA", (3, 1), (10, 20, 30, 255))
    image.putpixel((1, 0), (10, 20, 30, 100))
    image.putpixel((2, 0), (10, 20, 30, 0))
    mask = Image.new("L", (3, 1), 200)
    assert list(background.combine_alpha(mask, image).get_flattened_data()) == [200, 100, 0]
    opaque = Image.new("RGB", (3, 1))
    assert list(background.combine_alpha(mask, opaque).get_flattened_data()) == [200, 200, 200]
    with pytest.raises(ValueError, match="does not match"):
        background.combine_alpha(Image.new("L", (2, 1)), image)


def test_cutout_crops_to_visible_alpha_bounds():
    image = Image.new("RGB", (10, 8), "red")
    alpha = _box_mask((10, 8), (2, 3, 6, 5))
    alpha.putpixel((9, 7), background.CROP_THRESHOLD)  # invisible noise does not widen the crop
    result = background.cutout(image, alpha)
    assert result.mode == "RGBA"
    assert result.size == (4, 2)
    assert result.getchannel("A").getextrema() == (255, 255)


def test_empty_mask_is_an_error():
    with pytest.raises(ValueError, match="empty foreground"):
        background.cutout(Image.new("RGB", (4, 4)), Image.new("L", (4, 4), 0))


def test_remove_background_end_to_end_with_stub_remover():
    source = Image.new("RGBA", (12, 10), (255, 255, 255, 255))
    source.paste((0, 0, 200, 255), (3, 2, 9, 8))
    seen = []

    def remover(image):
        seen.append(image.mode)
        return _box_mask(image.size, (3, 2, 9, 8))

    raw, alpha = background.remove_background(_png(source), remover)
    assert seen == ["RGB"]
    assert alpha.size == (12, 10)
    result = Image.open(io.BytesIO(raw))
    assert result.format == "PNG" and result.mode == "RGBA" and result.size == (6, 6)
    assert np.asarray(result)[..., :3].reshape(-1, 3).tolist()[0] == [0, 0, 200]


def test_decode_rejects_invalid_bytes():
    with pytest.raises(ValueError, match="invalid or unsupported"):
        background.decode_full(b"not an image")


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        ((640, 400), (320, 192)),  # landscape: 200 rounds to 192
        ((400, 640), (192, 320)),  # portrait
        ((320, 320), (320, 320)),
        ((10, 6), (320, 192)),  # tiny inputs are enlarged like the fixed model
        ((8000, 3000), (320, 128)),  # huge
        ((5000, 40), (320, 32)),  # extreme aspect keeps the minimum of 32
    ],
)
def test_aspect_size(size, expected):
    assert background.aspect_size(size) == expected


def test_aspect_variants_are_licensed_candidates():
    for name, weights in (("u2net-aspect", "u2net"), ("u2netp-aspect", "u2netp")):
        spec = background.model_spec(name, role="candidate")
        assert (spec.backend, spec.weights, spec.licence) == ("aspect", weights, "Apache-2.0")


def test_normalise_and_mask_from_prediction():
    tensor = background.normalise(Image.new("RGB", (40, 20), (255, 0, 0)), (64, 32))
    assert tensor.shape == (1, 3, 32, 64) and tensor.dtype == np.float32
    assert tensor[0, 0, 0, 0] == pytest.approx((1 - 0.485) / 0.229, rel=1e-5)
    prediction = np.zeros((4, 4), np.float32)
    prediction[1:3, 1:3] = 7.0
    mask = background.mask_from_prediction(prediction, (4, 4))
    assert mask.mode == "L" and mask.size == (4, 4)
    assert mask.getpixel((1, 1)) == 255 and mask.getpixel((0, 0)) == 0


def _fixed_conv_model(path):
    """A tiny fully convolutional model declared with a fixed 1x3x320x320 input."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    weights = np.random.default_rng(0).normal(size=(1, 3, 3, 3)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("Conv", ["input", "w"], ["output"], pads=[1, 1, 1, 1])],
        "fixed",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 320, 320])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1, 320, 320])],
        [numpy_helper.from_array(weights, "w")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return path


def test_dynamic_rewrite_accepts_non_square_and_matches_fixed(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    fixed = _fixed_conv_model(tmp_path / "tiny.onnx")
    dynamic = background.dynamic_model(fixed, tmp_path / "cache")
    assert dynamic.parent == tmp_path / "cache" and "dynamic" in dynamic.name
    assert background.dynamic_model(fixed, tmp_path / "cache") == dynamic  # cached
    square = np.random.default_rng(1).normal(size=(1, 3, 320, 320)).astype(np.float32)
    expected = ort.InferenceSession(str(fixed)).run(None, {"input": square})[0]
    session = ort.InferenceSession(str(dynamic))
    np.testing.assert_allclose(session.run(None, {"input": square})[0], expected, atol=1e-5)
    wide = np.zeros((1, 3, 128, 320), np.float32)
    assert session.run(None, {"input": wide})[0].shape == (1, 1, 128, 320)

    remover = background._aspect_remover(dynamic, background.session_options(1))
    mask = remover(Image.new("RGB", (300, 100), "white"))
    assert mask.mode == "L" and mask.size == (300, 100)


# --- evaluation set: sampling -------------------------------------------------


def _vehicle(kind: str, size=(40, 24), body=(30, 60, 160)) -> Image.Image:
    """A synthetic 'vehicle' rectangle on a background typical of each category."""
    backgrounds = {
        "white": (255, 255, 255, 255),
        "alpha": (0, 0, 0, 0),
        "alpha_matte": (255, 255, 255, 255),
        "other": (255, 204, 0, 255),
    }
    image = Image.new("RGBA", size, backgrounds[kind])
    image.paste((*body, 255), (8, 6, size[0] - 8, size[1] - 4))
    if kind == "alpha_matte":
        image.putpixel((size[0] // 2, 2), (255, 255, 255, 120))  # alpha present, border opaque
    return image


@pytest.mark.parametrize("kind", ["white", "alpha", "alpha_matte", "other"])
def test_category_rules_on_synthetic_borders(kind):
    from huginn.vehicles import background_eval

    assert background_eval.categorize(_vehicle(kind)) == kind


def test_category_rules_edge_cases():
    from huginn.vehicles import background_eval

    grey = Image.new("RGB", (40, 20), (230, 230, 230))
    assert background_eval.categorize(grey) == "other"
    checker = Image.new("RGB", (40, 20), "white")
    for x in range(0, 40, 2):
        checker.putpixel((x, 0), (200, 200, 200))
    assert background_eval.categorize(checker) == "other"
    opaque_rgba = Image.new("RGBA", (40, 20), (255, 255, 255, 255))
    assert background_eval.categorize(opaque_rgba) == "white"


@pytest.fixture
def snapshot(tmp_path):
    from huginn.vehicles import source

    originals = tmp_path / "originals"
    counts = {"white": 4, "alpha": 3, "alpha_matte": 2, "other": 3}
    for kind, count in counts.items():
        for index in range(count):
            folder = originals / kind
            folder.mkdir(parents=True, exist_ok=True)
            image = _vehicle(kind, size=(40 + index, 24), body=(30 + index, 60, 160))
            (folder / f"{index}.png").write_bytes(_png(image))
    (originals / "white/copy.png").write_bytes((originals / "white/0.png").read_bytes())
    (originals / "broken.png").write_bytes(b"not an image")
    return source.import_snapshot(originals, output_root=tmp_path / "snapshots")


TARGETS = {"white": 2, "alpha": 2, "alpha_matte": 1, "other": 2}


def _tree_hashes(root):
    import hashlib

    return {
        path.relative_to(root): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_sample_is_seeded_stratified_unique_and_leaves_sources(snapshot, tmp_path):
    import hashlib
    import json

    from huginn.vehicles import background_eval

    before = _tree_hashes(snapshot)
    output = tmp_path / "eval-sets"
    first = background_eval.sample_eval_set(snapshot, seed=7, targets=TARGETS, output_root=output)
    second = background_eval.sample_eval_set(snapshot, seed=7, targets=TARGETS, output_root=output)
    assert first != second
    assert _tree_hashes(snapshot) == before

    samples = json.loads((first / "samples.json").read_text())
    assert [row["sha256"] for row in samples] == [
        row["sha256"] for row in json.loads((second / "samples.json").read_text())
    ]
    assert len({row["sha256"] for row in samples}) == len(samples) == sum(TARGETS.values())
    for row in samples:
        data = (first / "images" / row["name"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == row["sha256"]
        assert row["category"] == background_eval.categorize(background.decode_full(data))
    manifest = json.loads((first / "manifest.json").read_text())
    assert manifest["counts"] == TARGETS
    assert manifest["seed"] == 7 and manifest["targets"] == TARGETS
    assert manifest["snapshot_id"] == snapshot.name
    assert (
        manifest["samples_sha256"]
        == hashlib.sha256((first / "samples.json").read_bytes()).hexdigest()
    )
    assert manifest["code_revision"]


def test_sample_visits_every_unique_file_when_needed(snapshot, tmp_path):
    import json

    from huginn.vehicles import background_eval

    everything = {"white": 4, "alpha": 3, "alpha_matte": 2, "other": 3}
    eval_set = background_eval.sample_eval_set(
        snapshot, seed=0, targets=everything, output_root=tmp_path / "eval-sets"
    )
    manifest = json.loads((eval_set / "manifest.json").read_text())
    assert manifest["unique_files"] == manifest["visited"] == 13  # duplicate copy.png dropped
    assert manifest["undecodable"] == 1


def test_sample_fails_clearly_when_a_category_is_short(snapshot, tmp_path):
    from huginn.vehicles import background_eval

    output = tmp_path / "eval-sets"
    with pytest.raises(ValueError, match="alpha_matte: 2 of 5"):
        background_eval.sample_eval_set(
            snapshot, seed=1, targets={**TARGETS, "alpha_matte": 5}, output_root=output
        )
    assert not output.exists() or not [p for p in output.iterdir() if not p.name.startswith(".")]


def test_sample_cli(snapshot, tmp_path, capsys):
    from huginn.cli import main

    output = tmp_path / "eval-sets"
    args = ["vehicles", "background", "sample", str(snapshot), "--output-root", str(output)]
    assert main([*args, "--seed", "3"]) == 1  # default targets (~140) are unreachable here
    assert "vehicles background sample:" in capsys.readouterr().err


# --- evaluation set: references ------------------------------------------------


def _body_remover(image):
    """Stub teacher: the non-background body of the synthetic vehicles."""
    pixels = np.asarray(image.convert("RGB")).astype(int)
    corner = pixels[0, 0]
    body = np.abs(pixels - corner).sum(axis=2) > 30
    return Image.fromarray((body * 255).astype(np.uint8), "L")


@pytest.fixture
def eval_set(snapshot, tmp_path):
    from huginn.vehicles import background_eval

    return background_eval.sample_eval_set(
        snapshot, seed=7, targets=TARGETS, output_root=tmp_path / "eval-sets"
    )


def _read_review(path):
    import csv

    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_reference_drafts_masks_tags_sheets_and_blank_review(eval_set):
    import json

    from huginn.vehicles import background_eval

    samples = json.loads((eval_set / "samples.json").read_text())
    calls = []

    def teacher(image):
        calls.append(image.mode)
        return _body_remover(image)

    references = background_eval.draft_references(eval_set, remover=teacher)
    assert references == eval_set / "references"
    assert calls == ["RGB"] * len(samples)
    rows = _read_review(references / "review.csv")
    assert list(rows[0]) == ["row", "name", "category", "tags", "status", "reason"]
    assert [row["name"] for row in rows] == [row["name"] for row in samples]
    assert [row["row"] for row in rows] == [str(i) for i in range(1, len(rows) + 1)]
    assert all(row["status"] == "" and row["reason"] == "" for row in rows)
    meta = json.loads((references / "references.json").read_text())
    assert meta["teacher"] == background.TEACHER
    for row, sample in zip(meta["references"], samples, strict=True):
        mask = Image.open(references / row["reference"])
        assert mask.mode == "L" and mask.size == (sample["width"], sample["height"])
        assert row["reference_sha256"] == background_eval._sha256(references / row["reference"])
        assert row["image_sha256"] == sample["sha256"]
    sheets = sorted((references / "sheets").iterdir())
    assert sheets and sheets[0].suffix == ".jpg"
    with pytest.raises(ValueError, match="already has references"):
        background_eval.draft_references(eval_set, remover=teacher)


def test_reference_teacher_must_have_teacher_role(eval_set, monkeypatch):
    from huginn.vehicles import background_eval

    requested = []
    monkeypatch.setattr(
        background_eval.background,
        "create_remover",
        lambda name, threads: requested.append(name) or _body_remover,
    )
    background_eval.draft_references(eval_set, threads=2)
    assert requested == [background.TEACHER]
    assert background.MODELS[requested[0]].role == "teacher"


def test_reference_rejects_tampered_images(eval_set):
    import json

    from huginn.vehicles import background_eval

    name = json.loads((eval_set / "samples.json").read_text())[0]["name"]
    (eval_set / "images" / name).write_bytes(_png(_vehicle("white", size=(41, 25))))
    with pytest.raises(ValueError, match="checksum"):
        background_eval.draft_references(eval_set, remover=_body_remover)
    assert not (eval_set / "references").exists()


@pytest.mark.parametrize(("body", "light"), [((235, 235, 240), True), ((40, 45, 60), False)])
def test_light_vehicle_tag(body, light):
    from huginn.vehicles import background_eval

    image = Image.new("RGB", (60, 30), "white")
    image.paste(body, (10, 5, 50, 25))
    reference = _box_mask((60, 30), (10, 5, 50, 25))
    tags = background_eval.tags_for(image, reference)
    assert ("light_vehicle" in tags) is light
    assert "large" not in tags


def test_large_tag():
    from huginn.vehicles import background_eval

    image = Image.new("RGB", (1001, 1000), "white")
    assert "large" in background_eval.tags_for(image, _box_mask(image.size, (10, 10, 20, 20)))
    small = Image.new("RGB", (1000, 1000), "white")
    assert "large" not in background_eval.tags_for(small, _box_mask(small.size, (1, 1, 5, 5)))


def test_reference_cli(eval_set, monkeypatch, capsys):
    from huginn.cli import main
    from huginn.vehicles import background_eval

    monkeypatch.setattr(background_eval.background, "create_remover", lambda *_: _body_remover)
    monkeypatch.setattr(
        background_eval.background, "model_path", lambda _: eval_set / "manifest.json"
    )
    assert main(["vehicles", "background", "reference", str(eval_set), "--threads", "2"]) == 0
    assert "review.csv" in capsys.readouterr().out
    assert main(["vehicles", "background", "reference", str(eval_set)]) == 1
    assert "already has references" in capsys.readouterr().err


# --- evaluation set: freeze ------------------------------------------------------


def _write_review(path, rows):
    import csv

    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def referenced(eval_set):
    from huginn.vehicles import background_eval

    background_eval.draft_references(eval_set, remover=_body_remover)
    return eval_set


def _review_all(eval_set, exclude=()):
    rows = _read_review(eval_set / "references/review.csv")
    for row in rows:
        excluded = row["name"] in exclude
        row["status"] = "excluded" if excluded else "accepted"
        row["reason"] = "teacher kept the banner" if excluded else ""
    _write_review(eval_set / "references/review.csv", rows)
    return rows


def test_freeze_publishes_accepted_items_and_counts(referenced, tmp_path):
    import json

    from huginn.vehicles import background_eval

    rows = _read_review(referenced / "references/review.csv")
    excluded = next(row for row in rows if row["category"] == "other")["name"]
    _review_all(referenced, exclude={excluded})
    before = _tree_hashes(referenced)
    frozen = background_eval.freeze_eval_set(referenced, output_root=tmp_path / "frozen")
    assert _tree_hashes(referenced) == before
    manifest, items = background_eval.load_frozen_set(frozen)
    assert manifest["kind"] == "background-eval-frozen"
    assert manifest["teacher"] == background.TEACHER
    assert {item["name"] for item in items} == {row["name"] for row in rows} - {excluded}
    assert manifest["excluded"] == [
        {
            "name": excluded,
            "sha256": json.loads((referenced / "samples.json").read_text())[
                [row["name"] for row in rows].index(excluded)
            ]["sha256"],
            "category": "other",
            "tags": [],
            "reason": "teacher kept the banner",
        }
    ]
    assert manifest["counts"]["category"]["other"] == {"accepted": 1, "excluded": 1}
    assert manifest["counts"]["category"]["white"] == {"accepted": 2, "excluded": 0}
    assert manifest["counts"]["total"] == {"accepted": 6, "excluded": 1}
    assert len(manifest["eval_hashes"]) == len(rows)
    assert any("at least 120" in warning for warning in manifest["warnings"])
    assert (frozen / "review.csv").read_bytes() == (
        referenced / "references/review.csv"
    ).read_bytes()
    for item in items:
        assert (frozen / "images" / item["name"]).exists()
        assert (frozen / "references" / item["reference"]).exists()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda rows: rows[0].update(status=""), "row 1: status"),
        (lambda rows: rows[0].update(status="maybe"), "row 1: status"),
        (lambda rows: rows[0].update(status="excluded", reason=" "), "row 1: excluded without"),
        (lambda rows: rows.pop(), "missing or extra"),
        (lambda rows: rows.append(dict(rows[0])), "missing or extra"),
        (lambda rows: rows[0].update(tags="large"), "row 1: category or tags"),
    ],
)
def test_freeze_rejects_invalid_reviews(referenced, tmp_path, change, message):
    from huginn.vehicles import background_eval

    rows = _review_all(referenced)
    change(rows)
    _write_review(referenced / "references/review.csv", rows)
    output = tmp_path / "frozen"
    with pytest.raises(ValueError, match=message):
        background_eval.freeze_eval_set(referenced, output_root=output)
    assert not output.exists() or not [p for p in output.iterdir() if not p.name.startswith(".")]


def test_freeze_rejects_hash_mismatch_and_missing_references(referenced, tmp_path):
    import json

    from huginn.vehicles import background_eval

    _review_all(referenced)
    meta = json.loads((referenced / "references/references.json").read_text())
    mask = referenced / "references" / meta["references"][0]["reference"]
    original = mask.read_bytes()
    Image.new("L", Image.open(mask).size, 255).save(mask)
    with pytest.raises(ValueError, match="reference checksum"):
        background_eval.freeze_eval_set(referenced, output_root=tmp_path / "frozen")
    mask.write_bytes(original)
    (referenced / "images" / meta["references"][0]["name"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="image checksum"):
        background_eval.freeze_eval_set(referenced, output_root=tmp_path / "frozen")


def test_freeze_requires_references(eval_set, tmp_path):
    from huginn.vehicles import background_eval

    with pytest.raises(ValueError, match="no references"):
        background_eval.freeze_eval_set(eval_set, output_root=tmp_path / "frozen")


def test_frozen_set_detects_tampering(referenced, tmp_path):
    from huginn.vehicles import background_eval

    _review_all(referenced)
    frozen = background_eval.freeze_eval_set(referenced, output_root=tmp_path / "frozen")
    _, items = background_eval.load_frozen_set(frozen)
    (frozen / "references" / items[0]["reference"]).write_bytes(b"x")
    with pytest.raises(ValueError, match="checksum"):
        background_eval.load_frozen_set(frozen)
    with pytest.raises(ValueError, match="not a frozen"):
        background_eval.load_frozen_set(referenced)


def test_freeze_cli(referenced, tmp_path, capsys):
    from huginn.cli import main

    _review_all(referenced)
    args = ["vehicles", "background", "freeze", str(referenced)]
    assert main([*args, "--output-root", str(tmp_path / "frozen")]) == 0
    out = capsys.readouterr().out
    assert "frozen evaluation set:" in out and "WARNING" in out
    (referenced / "references/review.csv").write_text("row,name\n")
    assert main([*args, "--output-root", str(tmp_path / "frozen")]) == 1
    assert "vehicles background freeze:" in capsys.readouterr().err


# --- benchmark: quality --------------------------------------------------------


def test_metrics_on_hand_built_masks():
    from huginn.vehicles import background_eval as ev

    reference = np.zeros((4, 4), np.uint8)
    reference[:2] = 255  # top half is vehicle
    alpha = np.zeros((4, 4), np.uint8)
    alpha[:2, :2] = 255  # half the vehicle
    alpha[3, 3] = 30  # faint leak (> 0.1)
    alpha[3, 2] = 20  # invisible noise (<= 0.1)
    assert ev.iou(alpha, reference) == pytest.approx(0.5)
    assert ev.alpha_mae(alpha, reference) == pytest.approx((4 * 255 + 30 + 20) / 16 / 255)
    assert ev.background_leakage(alpha, reference) == pytest.approx(1 / 8)
    assert ev.iou(reference, reference) == 1.0
    assert ev.alpha_mae(reference, reference) == 0.0


def test_metrics_edge_cases():
    from huginn.vehicles import background_eval as ev

    empty = np.zeros((3, 3), np.uint8)
    full = np.full((3, 3), 255, np.uint8)
    assert ev.iou(empty, empty) == 1.0  # nothing to find, nothing found
    assert ev.iou(full, empty) == 0.0
    assert ev.background_leakage(full, full) == 0.0  # reference has no background
    assert ev.background_leakage(full, empty) == 1.0
    assert ev.iou(empty, full) == 0.0
    with pytest.raises(ValueError, match="shape"):
        ev.iou(empty, np.zeros((2, 3), np.uint8))


@pytest.fixture
def frozen(referenced, tmp_path):
    from huginn.vehicles import background_eval

    _review_all(referenced)
    return background_eval.freeze_eval_set(referenced, output_root=tmp_path / "frozen")


def _stub_factory(name, threads):
    """'good' reproduces the reference; 'leaky' also keeps a background strip."""

    def leaky(image):
        mask = _body_remover(image)
        mask.paste(255, (0, 0, image.width, 2))
        return mask

    return {"good": _body_remover, "leaky": leaky}[name]


def test_benchmark_quality_slice_writes_results(frozen, tmp_path):
    import json

    from huginn.vehicles import background_eval

    report = background_eval.benchmark(
        frozen,
        candidates=["good", "leaky"],
        threads=[2],
        output_root=tmp_path / "reports",
        factory=_stub_factory,
        isolate=False,
    )
    results = json.loads((report / "results.json").read_text())
    assert results["frozen_set"]["frozen_id"] == frozen.name
    assert [(run["candidate"], run["threads"]) for run in results["runs"]] == [
        ("good", 2),
        ("leaky", 2),
    ]
    good, leaky = results["runs"]
    assert good["status"] == "ok"
    assert good["quality"]["overall"]["iou"] == pytest.approx(1.0)
    assert good["quality"]["overall"]["leakage"] == 0.0
    assert good["quality"]["overall"]["count"] == 7
    assert set(good["quality"]["category"]) == set(background_eval.CATEGORIES)
    assert set(good["quality"]["tag"]) == set(background_eval.TAGS)
    assert good["quality"]["tag"]["large"]["count"] == 0
    assert good["quality"]["tag"]["large"]["iou"] is None
    assert leaky["quality"]["overall"]["leakage"] > 0.05
    assert leaky["quality"]["overall"]["iou"] < 1.0
    assert len(leaky["worst"]) == 7  # at most 10
    assert leaky["worst"][0]["iou"] <= leaky["worst"][-1]["iou"]
    image = leaky["images"][0]
    assert set(image) >= {"name", "category", "tags", "iou", "mae", "leakage", "latency_ms"}
    assert (report / "masks/leaky-t2" / f"{Path(image['name']).stem}.png").exists()


def test_benchmark_accepts_only_frozen_sets(referenced, tmp_path):
    from huginn.vehicles import background_eval

    with pytest.raises(ValueError, match="not a frozen"):
        background_eval.benchmark(
            referenced,
            candidates=["good"],
            threads=[1],
            output_root=tmp_path / "reports",
            factory=_stub_factory,
            isolate=False,
        )


def test_benchmark_cli_rejects_non_candidates(frozen, tmp_path, capsys):
    from huginn.cli import main

    args = ["vehicles", "background", "benchmark", str(frozen), "--threads", "2"]
    assert main([*args, "--candidates", background.TEACHER]) == 1
    assert "teacher, not a candidate" in capsys.readouterr().err
    assert main([*args, "--candidates", "bria-rmbg"]) == 1
    assert "non-commercial" in capsys.readouterr().err


# --- benchmark: isolation, latency and environment ------------------------------


def test_latency_stats():
    from huginn.vehicles import background_eval

    stats = background_eval.latency_stats([10.0, 20.0, 30.0, 40.0, 100.0])
    assert stats == {"mean": 40.0, "p50": 30.0, "p95": pytest.approx(88.0), "max": 100.0}


def test_run_candidate_times_with_fake_clock(frozen, tmp_path):
    from huginn.vehicles import background_eval

    _, items = background_eval.load_frozen_set(frozen)
    ticks = iter([0.0, 1.5] + [value for i in range(len(items)) for value in (i, i + 0.05)])
    timing = background_eval.run_candidate(
        frozen, items, "good", 2, tmp_path / "masks", _stub_factory, lambda: next(ticks)
    )
    assert timing["setup_s"] == 1.5
    assert timing["latencies_ms"] == pytest.approx([50.0] * len(items))
    assert len(list((tmp_path / "masks").iterdir())) == len(items)


@pytest.mark.parametrize(
    ("platform", "value", "expected"),
    [("darwin", 2_000_000, 2_000_000), ("linux", 2_000, 2_048_000)],
)
def test_peak_rss_units(platform, value, expected):
    from huginn.vehicles import background_eval

    assert background_eval.rss_bytes(value, platform) == expected


def _failing_factory(name, threads):
    if name == "broken":
        raise RuntimeError("weights missing")
    return _stub_factory(name, threads)


def test_isolated_runs_report_failures_without_aborting(frozen, tmp_path):
    import json

    from huginn.vehicles import background_eval

    report = background_eval.benchmark(
        frozen,
        candidates=["broken", "good"],
        threads=[1],
        output_root=tmp_path / "reports",
        factory=_failing_factory,
    )
    results = json.loads((report / "results.json").read_text())
    broken, good = results["runs"]
    assert broken["status"] == "failed" and "weights missing" in broken["error"]
    assert not (report / "masks/broken-t1").exists()
    assert good["status"] == "ok" and good["isolated"] is True
    assert good["threads"] == 1 and good["session_options"] == {"intra_op": 1, "inter_op": 1}
    assert good["peak_rss_bytes"] > 10_000_000
    assert set(good["latency_ms"]) == {"mean", "p50", "p95", "max"}
    environment = results["environment"]
    assert {"machine", "cpu", "cpu_count", "os", "python", "onnxruntime", "rembg"} <= set(
        environment
    )


def test_model_records_include_licence_and_weights(monkeypatch, tmp_path):
    from huginn.vehicles import background_eval

    weights = tmp_path / "u2netp.onnx"
    weights.write_bytes(b"weights")
    monkeypatch.setattr(background_eval.background, "model_path", lambda name: weights)
    record = background_eval.model_record("u2netp")
    assert record["licence"] == "Apache-2.0" and record["commercial"] is True
    assert record["file"] == "u2netp.onnx" and record["sha256"] == background_eval._sha256(weights)
    assert background_eval.model_record("good") == {"licence": "unknown", "commercial": None}


# --- benchmark: decision rule, summary and sheets -------------------------------


def _run(
    candidate, *, threads=4, iou=0.99, leakage=0.001, edge_leakage=None, p95=100.0, low_group=None
):
    from huginn.vehicles import background_eval

    edge = leakage if edge_leakage is None else edge_leakage
    group = {"count": 5, "iou": iou, "mae": 0.01, "leakage": leakage, "edge_leakage": edge}
    quality = {
        "overall": dict(group),
        "category": {name: dict(group) for name in background_eval.CATEGORIES},
        "tag": {name: dict(group) for name in background_eval.TAGS},
    }
    quality["tag"]["large"] = {
        "count": 0,
        "iou": None,
        "mae": None,
        "leakage": None,
        "edge_leakage": None,
    }
    if low_group:
        kind, name = low_group
        quality[kind][name]["iou"] = 0.94
    return {
        "candidate": candidate,
        "threads": threads,
        "status": "ok",
        "latency_ms": {"mean": p95 / 2, "p50": p95 / 2, "p95": p95, "max": p95 * 2},
        "quality": quality,
    }


def _results(runs, commercial=None):
    commercial = commercial or {}
    names = {run["candidate"] for run in runs}
    return {
        "runs": runs,
        "models": {
            name: {"licence": "MIT", "commercial": commercial.get(name, True)} for name in names
        },
    }


def test_decision_picks_fastest_passing_candidate_at_four_threads():
    from huginn.vehicles import background_eval

    results = _results(
        [
            _run("slow", p95=250.0),
            _run("fast", p95=120.0),
            _run("fast", threads=2, p95=60.0),  # 2-thread runs are reported, not decisive
            _run("soft-edges", p95=200.0, leakage=0.03, edge_leakage=0.001),
            _run("fastest-but-leaky", p95=50.0, leakage=0.02),
        ]
    )
    decision = background_eval.decide(results)
    assert decision["recommended"] == "fast"
    assert "mask-head" not in decision["outcome"]
    assert "soft-edges" not in decision["rejected"]  # leakage inside the edge band is allowed
    assert any("leakage" in reason for reason in decision["rejected"]["fastest-but-leaky"])


@pytest.mark.parametrize(
    ("run", "commercial", "reason"),
    [
        (_run("a", low_group=("category", "other")), True, "category other IoU"),
        (_run("a", low_group=("tag", "light_vehicle")), True, "tag light_vehicle IoU"),
        (_run("a", iou=0.96), True, "overall IoU"),
        (_run("a", p95=301.0), True, "p95"),
        (_run("a"), None, "licence"),
        (_run("a", threads=2), True, "no successful 4-thread run"),
        ({**_run("a"), "status": "failed"}, True, "no successful 4-thread run"),
        (_run("a", leakage=0.001, edge_leakage=0.006), True, "leakage beyond 3 px"),
    ],
)
def test_decision_rejects_single_failures(run, commercial, reason):
    from huginn.vehicles import background_eval

    decision = background_eval.decide(_results([run], {"a": commercial}))
    assert decision["recommended"] is None
    assert decision["outcome"] == "none qualifies → mask-head spec next"
    assert any(reason in item for item in decision["rejected"]["a"])


def test_sheet_selection_sizes():
    from huginn.vehicles import background_eval

    images = [
        {
            "name": f"{i}.png",
            "category": "white",
            "tags": [],
            "iou": i / 30,
            "mae": 0,
            "leakage": 0,
            "edge_leakage": 0,
        }
        for i in range(25)
    ]
    assert len(background_eval.sheet_selection(images, recommended=True)) == 20
    assert len(background_eval.sheet_selection(images, recommended=False)) == 10
    assert background_eval.sheet_selection(images, recommended=False)[0]["name"] == "0.png"


def test_benchmark_writes_summary_decision_and_sheets(frozen, tmp_path, monkeypatch):
    import json

    from huginn.vehicles import background_eval

    monkeypatch.setattr(
        background_eval,
        "model_record",
        lambda name: {"licence": "MIT", "licence_url": "x", "commercial": True},
    )
    report = background_eval.benchmark(
        frozen,
        candidates=["good", "leaky"],
        threads=[4],
        output_root=tmp_path / "reports",
        factory=_stub_factory,
        isolate=False,
    )
    results = json.loads((report / "results.json").read_text())
    assert results["decision"]["recommended"] == "good"
    assert "leaky" in results["decision"]["rejected"]
    summary = (report / "summary.md").read_text()
    for text in ("Recommended: **good**", "teacher", "estimate", "| good |", "excluded"):
        assert text in summary
    for name in ("good", "leaky"):
        sheets = list((report / "sheets" / name).glob("*.jpg"))
        assert sheets
    assert results["sheets"]["good"]["images"] == 7  # min(20, accepted images)


def test_summary_states_mask_head_outcome(frozen, tmp_path):
    from huginn.vehicles import background_eval

    report = background_eval.benchmark(
        frozen,
        candidates=["good"],
        threads=[2],
        output_root=tmp_path / "reports",
        factory=_stub_factory,
        isolate=False,
    )
    summary = (report / "summary.md").read_text()
    assert "none qualifies → mask-head spec next" in summary
    assert "licence" in summary


def test_empty_mask_scores_as_a_miss_not_a_failed_run(frozen, tmp_path):
    import json

    from huginn.vehicles import background_eval

    def factory(name, threads):
        return lambda image: Image.new("L", image.size, 0)

    report = background_eval.benchmark(
        frozen,
        candidates=["blank"],
        threads=[2],
        output_root=tmp_path / "reports",
        factory=factory,
        isolate=False,
    )
    (run,) = json.loads((report / "results.json").read_text())["runs"]
    assert run["status"] == "ok"
    assert run["quality"]["overall"]["iou"] == 0.0
    assert all(image["empty"] for image in run["images"])


def test_empty_mask_error_carries_alpha():
    source = _png(Image.new("RGB", (6, 4), "white"))
    with pytest.raises(background.EmptyMaskError) as raised:
        background.remove_background(source, lambda image: Image.new("L", image.size, 0))
    assert raised.value.alpha.size == (6, 4)
    assert isinstance(raised.value, ValueError)


def test_sheet_cells_enlarge_small_sources():
    from huginn.vehicles import background_eval

    small = Image.new("RGBA", (22, 13), "red")
    fitted = background_eval._fit(small, (400, 230))
    assert fitted.width == 389 or fitted.height == 230
    assert fitted.width > 300


def test_edge_band_leakage_ignores_soft_edges_near_the_vehicle():
    from huginn.vehicles import background_eval as ev

    reference = np.zeros((20, 20), np.uint8)
    reference[8:12, 8:12] = 255
    alpha = reference.copy()
    alpha[5:15, 5:15] = np.maximum(alpha[5:15, 5:15], 120)  # 3-px soft halo around the body
    assert ev.background_leakage(alpha, reference) > 0.2
    assert ev.background_leakage(alpha, reference, band=3) == 0.0
    alpha[0, 0] = 200  # a far-away banner pixel still counts
    far_background = 20 * 20 - 10 * 10
    assert ev.background_leakage(alpha, reference, band=3) == pytest.approx(1 / far_background)
    assert (
        ev.background_leakage(
            np.full((3, 3), 255, np.uint8), np.full((3, 3), 255, np.uint8), band=3
        )
        == 0.0
    )


def test_rescore_recomputes_decision_from_saved_masks(frozen, tmp_path, monkeypatch):
    import json

    from huginn.vehicles import background_eval

    monkeypatch.setattr(
        background_eval,
        "model_record",
        lambda name: {"licence": "MIT", "licence_url": "x", "commercial": True},
    )
    source = background_eval.benchmark(
        frozen,
        candidates=["good", "leaky"],
        threads=[2, 4],
        output_root=tmp_path / "reports",
        factory=_stub_factory,
        isolate=False,
    )
    before = _tree_hashes(source)
    original = json.loads((source / "results.json").read_text())
    rescored = background_eval.rescore(source, output_root=tmp_path / "reports")
    assert rescored != source and _tree_hashes(source) == before
    results = json.loads((rescored / "results.json").read_text())
    assert results["rescored_from"]["report_id"] == original["report_id"]
    assert results["decision"]["recommended"] == "good"
    for old, new in zip(original["runs"], results["runs"], strict=True):
        assert new["latency_ms"] == old["latency_ms"]
        assert new["quality"]["overall"]["iou"] == pytest.approx(old["quality"]["overall"]["iou"])
        assert "edge_leakage" in new["quality"]["overall"]
    assert (rescored / "summary.md").exists() and list((rescored / "sheets/good").glob("*.jpg"))
    assert len(list((rescored / "masks/good-t4").iterdir())) == 7


def test_rescore_cli(frozen, tmp_path, capsys):
    from huginn.cli import main
    from huginn.vehicles import background_eval

    source = background_eval.benchmark(
        frozen,
        candidates=["good"],
        threads=[4],
        output_root=tmp_path / "reports",
        factory=_stub_factory,
        isolate=False,
    )
    args = ["vehicles", "background", "rescore", str(source), "--output-root"]
    assert main([*args, str(tmp_path / "reports")]) == 0
    assert "rescored report:" in capsys.readouterr().out
    assert main([*args[:3], str(tmp_path / "missing"), "--output-root", str(tmp_path)]) == 1
