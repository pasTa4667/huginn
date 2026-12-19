"""Offline contracts for the vehicle mask head: designs, combined model, timed path."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps
from torchvision.models import resnet18

from huginn.vehicles import mask_model as model
from huginn.vehicles import training, usability_model
from huginn.vehicles.background import decode_full


@pytest.fixture
def encoder():
    torch.manual_seed(0)
    return resnet18(weights=None, num_classes=2).eval()


@pytest.fixture
def heads(encoder):
    torch.manual_seed(1)
    return encoder, usability_model.UsabilityHead().eval()


def _inputs(n=2):
    generator = torch.Generator().manual_seed(2)
    x = torch.randn(n, 3, 224, 224, generator=generator)
    return x, torch.tensor([[300, 200], [96, 640]][:n])


def test_encode_maps_follows_resnet_forward(encoder):
    x, _ = _inputs()
    with torch.inference_mode():
        maps = model.encode_maps(encoder, x)
        layer4, logits = usability_model.encode(encoder, x)
        expected = encoder(x)
    assert [m.shape[1:] for m in maps] == [(64, 56, 56), (128, 28, 28), (256, 14, 14), (512, 7, 7)]
    assert torch.equal(maps[-1], layer4)
    assert torch.equal(encoder.fc(torch.flatten(encoder.avgpool(maps[-1]), 1)), expected)
    assert torch.equal(logits, expected)


def _expected_parameters(width: int, edge: bool) -> int:
    laterals = sum(channels * width + width for channels in (64, 128, 256, 512))
    smooth = 9 * width * width + 2 * width  # 3×3 conv without bias, batch norm
    e = model.EDGE_WIDTH if edge else 0
    stem = (27 * e + 2 * e + 9 * e * e + 2 * e) if edge else 0
    return laterals + smooth + stem + 9 * (width + e) + 1


def test_designs_are_registered_with_their_parameter_counts():
    assert tuple(model.DESIGNS) == ("w16", "w16e", "w32", "w32e", "w64", "w64e")
    counts = model.parameter_counts()
    assert counts == {
        name: _expected_parameters(width, edge) for name, (width, edge) in model.DESIGNS.items()
    }
    assert counts["w16"] < counts["w16e"] < counts["w32"] < counts["w64e"] < 120_000
    with pytest.raises(ValueError, match="unknown mask design"):
        model.decoder("w48")


@pytest.mark.parametrize("name", ["w16", "w16e", "w32", "w32e", "w64", "w64e"])
def test_every_design_outputs_one_224_mask_per_image(encoder, name):
    x, _ = _inputs()
    decoder = model.decoder(name).eval()
    with torch.inference_mode():
        logits = decoder(model.encode_maps(encoder, x), x)
    assert logits.shape == (2, 1, 224, 224)
    assert logits.dtype == torch.float32 and torch.isfinite(logits).all()


def test_edge_path_reads_the_input_and_plain_designs_do_not(encoder):
    x, _ = _inputs()
    with torch.inference_mode():
        maps = model.encode_maps(encoder, x)
        for name, edge in (("w16", False), ("w16e", True)):
            torch.manual_seed(3)
            decoder = model.decoder(name).eval()
            changed = not torch.equal(decoder(maps, x), decoder(maps, x + 1))
            assert changed == edge


@pytest.mark.parametrize("training", [False, True])
def test_one_pass_keeps_orientation_and_usability_bit_identical(heads, training):
    encoder, head = heads
    x, size = _inputs()
    with torch.inference_mode():
        expected = encoder(x)
        expected_usability = usability_model.UsabilityModel(encoder, head)(x, size)[1]
    combined = model.VehicleModel(encoder, head, model.decoder("w32e"))
    combined.train(training)
    with torch.no_grad():
        orientation, usability, mask = combined(x, size)
    assert torch.equal(orientation, expected)
    assert torch.equal(usability, expected_usability)
    assert mask.shape == (2, 1, 224, 224)
    assert combined.mask.training == training
    assert not combined.encoder.training and not combined.usability.training


def test_only_the_decoder_requires_grad(heads):
    encoder, head = heads
    combined = model.VehicleModel(encoder, head, model.decoder("w16"))
    frozen = [*combined.encoder.parameters(), *combined.usability.parameters()]
    assert frozen and not any(p.requires_grad for p in frozen)
    assert all(p.requires_grad for p in combined.mask.parameters())
    trainable = {id(p) for p in combined.parameters() if p.requires_grad}
    assert trainable == {id(p) for p in combined.mask.parameters()}


# --- timed path ------------------------------------------------------------------------


def _scene(size=(300, 160), mode="RGB") -> Image.Image:
    image = Image.new(mode, size, "white" if mode == "RGB" else (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    w, h = size
    draw.rectangle((w // 8, h // 3, 7 * w // 8, 3 * h // 4), fill=(180, 20, 20, 255))
    draw.ellipse((w // 5, h // 2, w // 5 + h // 3, h // 2 + h // 3), fill=(0, 0, 0, 255))
    return image


def _encoded(kind: str) -> bytes:
    buffer = io.BytesIO()
    if kind == "jpeg":
        _scene().save(buffer, format="JPEG", quality=90)
    elif kind == "png":
        _scene((160, 300)).save(buffer, format="PNG")
    elif kind == "rgba":
        _scene((280, 180), mode="RGBA").save(buffer, format="PNG")
    else:  # EXIF orientation 6: stored landscape, shown portrait
        exif = Image.Exif()
        exif[0x0112] = 6
        _scene((320, 150)).save(buffer, format="JPEG", quality=90, exif=exif)
    return buffer.getvalue()


@pytest.mark.parametrize("kind", ["jpeg", "png", "rgba", "exif"])
def test_classifier_input_from_the_shared_decode_is_bit_identical(kind):
    raw = _encoded(kind)
    seen = []

    def forward(x, size):
        seen.append((x, size))
        return _outputs(mask=10.0)

    model.predict(raw, forward, usability_threshold=0.5)
    expected = training.image_tensor(raw)
    assert torch.equal(model.classifier_input(decode_full(raw)), expected)
    x, size = seen[0]
    assert x.dtype == np.float32 and x.shape == (1, 3, 224, 224)
    assert np.array_equal(x[0], expected.numpy())
    assert size.dtype == np.int64 and size.tolist() == [list(usability_model.source_size(raw))]


@pytest.mark.parametrize(
    "size", [(300, 160), (160, 300), (250, 250), (224, 112), (1000, 3), (37, 500), (225, 224)]
)
def test_padding_box_matches_imageops_pad(size):
    padded = ImageOps.pad(
        Image.new("RGB", size, "black"), (224, 224), Image.Resampling.LANCZOS, color="white"
    )
    expected = ImageChops.difference(padded, Image.new("RGB", (224, 224), "white")).getbbox()
    assert model.padding_box(size) == expected


@pytest.mark.parametrize("size", [(224, 112), (112, 224), (224, 224)])
def test_known_mask_comes_back_at_the_source_size_unchanged(size):
    generator = np.random.default_rng(4)
    known = generator.integers(0, 256, size=(size[1], size[0]), dtype=np.uint8)
    left, top, right, bottom = model.padding_box(size)
    logits = np.full((224, 224), -30.0, dtype=np.float32)  # padding: must be cropped away
    p = known.astype(np.float64) / 255
    with np.errstate(divide="ignore"):
        logits[top:bottom, left:right] = np.log(p) - np.log1p(-p)
    alpha = model.mask_alpha(logits, size)
    assert alpha.mode == "L" and alpha.size == size
    assert np.array_equal(np.asarray(alpha), known)


@pytest.mark.parametrize("size", [(600, 250), (250, 600), (31, 500), (1000, 3)])
def test_full_mask_leaves_no_padding_at_the_source_size(size):
    left, top, right, bottom = model.padding_box(size)
    logits = np.full((224, 224), -30.0, dtype=np.float32)
    logits[top:bottom, left:right] = 30.0
    alpha = model.mask_alpha(logits, size)
    assert alpha.size == size and np.asarray(alpha).min() == 255


def _outputs(orientation=(2.0, 0.0), usability=0.0, mask=10.0):
    reasons = len(usability_model.OUTPUTS) - 1
    return (
        np.array([orientation], dtype=np.float32),
        np.array([[-5.0] * reasons + [usability]], dtype=np.float32),
        np.full((1, 1, 224, 224), mask, dtype=np.float32),
    )


def test_prediction_answers_cutout_and_stage_times():
    raw = _encoded("jpeg")
    result = model.predict(raw, lambda x, size: _outputs(), usability_threshold=0.5)
    scores = torch.tensor([2.0, 0.0]).softmax(0).tolist()
    assert result.orientation == {
        "label": training.CLASS_ORDER[0],
        "reason": "model_class",
        "scores": dict(zip(training.CLASS_ORDER, scores, strict=True)),
    }
    assert result.usability["decision"] == "unusable"  # 0.5 >= threshold 0.5
    assert result.usability["unusable_score"] == 0.5 and result.usability["threshold"] == 0.5
    assert set(result.usability["reason_scores"]) == set(usability_model.REASONS)
    assert result.alpha.size == (300, 160) and np.asarray(result.alpha).min() == 255
    with Image.open(io.BytesIO(result.png)) as png:
        assert png.format == "PNG" and png.mode == "RGBA" and png.size == (300, 160)
    assert tuple(result.times_ms) == model.STAGES
    assert all(value >= 0 for value in result.times_ms.values())
    assert sum(result.times_ms.values()) == pytest.approx(result.total_ms, abs=1e-6)
    assert not result.empty


def test_original_alpha_bounds_the_mask_and_an_empty_mask_has_no_png():
    raw = _encoded("rgba")
    result = model.predict(raw, lambda x, size: _outputs(), usability_threshold=0.9)
    original = decode_full(raw).getchannel("A")
    assert np.array_equal(np.asarray(result.alpha), np.asarray(original))
    assert result.usability["decision"] == "usable"
    left, top, right, bottom = original.getbbox()
    with Image.open(io.BytesIO(result.png)) as png:
        assert png.size == (right - left, bottom - top)
    empty = model.predict(raw, lambda x, size: _outputs(mask=-10.0), usability_threshold=0.9)
    assert empty.empty and empty.png is None
    assert np.asarray(empty.alpha).max() == 0
    assert tuple(empty.times_ms) == model.STAGES


def test_torch_forward_runs_the_combined_model(heads):
    encoder, head = heads
    combined = model.VehicleModel(encoder, head, model.decoder("w16"))
    raw = _encoded("exif")
    result = model.predict(raw, model.torch_forward(combined), usability_threshold=0.5)
    x = training.image_tensor(raw).unsqueeze(0)
    with torch.inference_mode():
        logits = encoder(x)
    scores = logits.softmax(dim=1)[0].tolist()
    assert list(result.orientation["scores"].values()) == scores
    assert result.alpha.size == usability_model.source_size(raw)
    assert not combined.mask.training


# --- scored report ---------------------------------------------------------------------

BODY = (12, 10, 211, 89)  # inclusive box of the red body in a 224×112 source
SHADOW = (70, 90, 129, 94)  # grey ground shadow under the body, touching it


def _shadow_scene(shift: int) -> tuple[bytes, Image.Image]:
    """A lossless 224×112 PNG whose crop in the 224 input is not rescaled, and its body."""
    left, top, right, bottom = BODY
    body = (left + shift, top, right + shift - 8, bottom)
    image = Image.new("RGB", (224, 112), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle(body, fill=(180, 20, 20))
    draw.rectangle(SHADOW, fill=(120, 120, 120))
    reference = Image.new("L", image.size, 0)
    ImageDraw.Draw(reference).rectangle(body, fill=255)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue(), reference


def _items(count=5):
    return [
        model.Item(f"scene-{shift}.png", *_shadow_scene(shift)) for shift in range(0, 2 * count, 2)
    ]


def _segmenting(keep_shadow: bool, halo: int = 0):
    """A stub runtime that segments the input by colour: the body only, or body and shadow;
    ``halo`` grows the found region by that many pixels."""
    mean = np.array(training.CONFIG["preprocessing"]["mean"], dtype=np.float32)[:, None, None]
    std = np.array(training.CONFIG["preprocessing"]["std"], dtype=np.float32)[:, None, None]

    def forward(x, size):
        rgb = x[0] * std + mean
        found = rgb.min(axis=0) < 0.9 if keep_shadow else rgb[0] - rgb[1] > 0.3
        if halo:
            grown = Image.fromarray(found.astype(np.uint8) * 255).filter(
                ImageFilter.MaxFilter(2 * halo + 1)
            )
            found = np.asarray(grown) > 0
        orientation, usability, _ = _outputs()
        return orientation, usability, np.where(found, 30.0, -30.0)[None, None].astype(np.float32)

    return forward


def _ticks(step_s=0.001):
    now = [0.0]

    def clock():
        now[0] += step_s
        return now[0]

    return clock


def _evaluate(keep_shadow=False, halo=0, **kwargs):
    return model.evaluate_items(
        _items(), _segmenting(keep_shadow, halo), usability_threshold=0.5, clock=_ticks(), **kwargs
    )


def test_perfect_mask_scores_one_and_passes():
    evaluation = _evaluate()
    assert len(evaluation.images) == 5
    for row in evaluation.images:
        assert row["category"] == "white" and row["tags"] == []
        assert (row["iou"], row["mae"], row["leakage"], row["edge_leakage"]) == (1.0, 0, 0, 0)
        assert not row["empty"] and (row["width"], row["height"]) == (224, 112)
        assert row["orientation"] == training.CLASS_ORDER[0] and row["usability"] == "unusable"
        assert tuple(row["times_ms"]) == model.STAGES
    report = model.report(evaluation)
    assert report["quality"]["overall"]["iou"] == 1.0
    assert report["quality"]["category"]["other"] == {
        "count": 0,
        "iou": None,
        "mae": None,
        "leakage": None,
        "edge_leakage": None,
    }
    assert report["decision"]["passed"] and report["decision"]["failures"] == []


def test_mask_keeping_a_ground_shadow_fails_on_edge_leakage_only():
    evaluation = _evaluate(keep_shadow=True)
    quality = model.report(evaluation)["quality"]
    assert quality["overall"]["iou"] >= 0.97
    assert quality["overall"]["edge_leakage"] > 0.005
    decision = model.report(evaluation)["decision"]
    assert not decision["passed"]
    assert len(decision["failures"]) == 1 and "leakage beyond 3 px" in decision["failures"][0]


def test_a_halo_within_the_band_leaks_but_not_beyond_it():
    for row in _evaluate(halo=2).images:
        assert row["leakage"] > 0.005 and row["edge_leakage"] == 0
    for row in _evaluate(halo=4).images:
        assert row["edge_leakage"] > 0


def test_warm_up_calls_are_not_timed_or_scored():
    calls = []
    forward = _segmenting(False)

    def counting(x, size):
        calls.append(size)
        return forward(x, size)

    evaluation = model.evaluate_items(
        _items(4), counting, usability_threshold=0.5, clock=_ticks(), warmup=3
    )
    assert len(calls) == 7 and len(evaluation.images) == 4
    with pytest.raises(ValueError, match="no items"):
        model.evaluate_items([], counting, usability_threshold=0.5)


def test_stage_percentiles_match_hand_computed_values():
    rows = [
        {
            "times_ms": {stage: float(i * (k + 1)) for k, stage in enumerate(model.STAGES)},
            "total_ms": float(i * 15),
        }
        for i in range(1, 21)
    ]
    latency = model.stage_latency(rows)
    assert tuple(latency) == (*model.STAGES, "total")
    # numpy's linear percentile over 1..20: p50 = 10.5, p95 = 19 + 0.05 = 19.05
    assert latency["decode"] == pytest.approx({"mean": 10.5, "p50": 10.5, "p95": 19.05, "max": 20})
    assert latency["encode"]["p95"] == pytest.approx(5 * 19.05)
    assert latency["total"] == pytest.approx(
        {"mean": 157.5, "p50": 157.5, "p95": 285.75, "max": 300}
    )


def _quality(iou=0.97, group=0.95, edge=0.005):
    summary = {"count": 3, "iou": iou, "mae": 0.01, "leakage": 0.01, "edge_leakage": edge}
    empty = dict.fromkeys(summary, None) | {"count": 0}
    return {
        "overall": summary,
        "category": {"white": {**summary, "iou": group}, "other": empty},
        "tag": {"light_vehicle": {**summary, "iou": group}, "large": empty},
    }


@pytest.mark.parametrize(
    ("quality", "p95", "failures"),
    [
        (_quality(), 30.0, []),  # every bar met exactly
        (_quality(iou=0.9699), 30.0, ["overall IoU 0.9699 < 0.97"]),
        (
            _quality(group=0.9499),
            30.0,
            ["category white IoU 0.9499 < 0.95", "tag light_vehicle IoU 0.9499 < 0.95"],
        ),
        (_quality(edge=0.0051), 30.0, ["leakage beyond 3 px 0.51% > 0.5%"]),
        (_quality(), 30.01, ["p95 30.0 ms > 30 ms end to end"]),
    ],
)
def test_decision_applies_the_bars(quality, p95, failures):
    latency = {"total": {"mean": 1.0, "p50": 1.0, "p95": p95, "max": p95}}
    decision = model.decide_mask(quality, latency)
    assert decision["failures"] == failures
    assert decision["passed"] == (not failures)


def _strict_json(path):
    def refuse(constant):
        raise AssertionError(f"non-standard JSON constant {constant}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=refuse)


def test_report_is_published_atomically_without_nan(tmp_path):
    evaluation = _evaluate(keep_shadow=True)
    root = tmp_path / "reports"
    destination = model.publish_report(evaluation, output_root=root, context={"design": "w16"})
    assert [p.name for p in root.iterdir()] == [destination.name]
    report = _strict_json(destination / "report.json")
    assert report["kind"] == "mask-report" and report["report_id"] == destination.name
    assert report["context"] == {"design": "w16"}
    assert [row["name"] for row in report["images"]] == [item.name for item in _items()]
    assert report["latency_ms"]["forward"]["p95"] == pytest.approx(1.0)
    assert report["latency_ms"]["total"]["p50"] == pytest.approx(5.0)
    assert report["decision"]["passed"] is False
    assert report["worst"][0]["name"] == "scene-0.png"
    assert "cpu" in report["environment"] and "code_revision" in report
    assert report["sheets"] == {"path": "sheets", "images": 5}
    assert sorted(p.name for p in (destination / "sheets").iterdir()) == ["001.jpg"]
    summary = (destination / "summary.md").read_text(encoding="utf-8")
    assert "fails" in summary and "leakage beyond 3 px" in summary


def test_a_failed_report_publishes_nothing(tmp_path, monkeypatch):
    def broken(items, directory):
        raise OSError("disk full")

    monkeypatch.setattr(model, "write_sheets", broken)
    root = tmp_path / "reports"
    with pytest.raises(OSError, match="disk full"):
        model.publish_report(_evaluate(), output_root=root)
    assert list(root.iterdir()) == []


# --- eligible images -------------------------------------------------------------------


def _pattern(seed: int, size=(300, 160)) -> Image.Image:
    """A smooth random image: distinct dHash per seed, stable under resizing."""
    cells = np.random.default_rng(seed).integers(0, 256, size=(4, 6, 3), dtype=np.uint8)
    return Image.fromarray(cells).resize(size, Image.Resampling.BICUBIC)


def _bytes(image: Image.Image, format="PNG") -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=format, quality=92)
    return buffer.getvalue()


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def eligibility_inputs(tmp_path):
    """A snapshot, a frozen set holding ``frozen.png`` and a usability run with test splits."""
    from huginn.vehicles import source

    originals = tmp_path / "originals"
    originals.mkdir()
    files = {
        "frozen.png": _bytes(_pattern(1)),
        "near.jpg": _bytes(
            _pattern(1).transpose(Image.Transpose.FLIP_LEFT_RIGHT).resize((240, 128)), "JPEG"
        ),
        "unrelated.png": _bytes(_pattern(2)),
        "broken.png": b"not an image",
        "usability-test.png": _bytes(_pattern(3)),
        "orientation-test.png": _bytes(_pattern(4)),
        "pair-a.png": _bytes(_pattern(5)),
        "pair-b.jpg": _bytes(_pattern(5).resize((270, 144)), "JPEG"),
        "sampled-not-accepted.png": _bytes(_pattern(6)),
    }
    for name, raw in files.items():
        (originals / name).write_bytes(raw)
    (originals / "copies").mkdir()
    (originals / "copies/unrelated.png").write_bytes(files["unrelated.png"])
    snapshot = source.import_snapshot(originals, output_root=tmp_path / "sources")
    sha = {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()}

    frozen = tmp_path / "frozen"
    (frozen / "images").mkdir(parents=True)
    (frozen / "references").mkdir()
    (frozen / "images/frozen.png").write_bytes(files["frozen.png"])
    (frozen / "references/frozen.png").write_bytes(_bytes(Image.new("L", (300, 160), 255)))
    item = {
        "name": "frozen.png",
        "sha256": sha["frozen.png"],
        "reference": "frozen.png",
        "reference_sha256": _sha(frozen / "references/frozen.png"),
    }
    _write_json(
        frozen / "manifest.json",
        {
            "kind": "background-eval-frozen",
            "items": [item],
            "eval_hashes": sorted([sha["frozen.png"], sha["sampled-not-accepted.png"]]),
        },
    )

    orientation = tmp_path / "orientation-dataset"
    _write_json(
        orientation / "examples.json",
        [
            {"image_id": "o1", "sha256": sha["orientation-test.png"]},
            {"image_id": "o2", "sha256": sha["unrelated.png"]},
        ],
    )
    _write_json(orientation / "splits.json", {"train": ["o2"], "validation": [], "test": ["o1"]})
    _write_json(
        orientation / "manifest.json",
        {
            "file_sha256": {
                name: _sha(orientation / name) for name in ("examples.json", "splits.json")
            }
        },
    )
    orientation_run = tmp_path / "orientation-run"
    _write_json(
        orientation_run / "manifest.json",
        {
            "dataset_path": str(orientation),
            "dataset_manifest_sha256": _sha(orientation / "manifest.json"),
        },
    )
    dataset = tmp_path / "usability-dataset"
    _write_json(
        dataset / "examples.json",
        [
            {"sha256": sha["usability-test.png"], "split": "test"},
            {"sha256": sha["pair-a.png"], "split": "train"},
        ],
    )
    _write_json(
        dataset / "manifest.json",
        {"kind": "usability-dataset", "examples_sha256": _sha(dataset / "examples.json")},
    )
    run = tmp_path / "usability-run"
    _write_json(
        run / "manifest.json",
        {
            "kind": "usability-run",
            "dataset_path": str(dataset),
            "dataset_manifest_sha256": _sha(dataset / "manifest.json"),
            "orientation_run_path": str(orientation_run),
            "orientation_manifest_sha256": _sha(orientation_run / "manifest.json"),
        },
    )
    return snapshot, frozen, run, sha


def _eligibility(inputs):
    from huginn.vehicles import mask_data

    snapshot, frozen, run, _ = inputs
    return mask_data.eligible_sources(snapshot, frozen, run)


def test_mirrored_resized_copy_of_a_frozen_image_is_excluded(eligibility_inputs):
    sha = eligibility_inputs[-1]
    result = _eligibility(eligibility_inputs)
    reasons = {row["sha256"]: row["reason"] for row in result.excluded}
    assert reasons == {
        sha["frozen.png"]: "frozen",
        sha["sampled-not-accepted.png"]: "frozen",
        sha["near.jpg"]: "frozen_near_duplicate",
        sha["broken.png"]: "undecodable",
    }
    near = next(row for row in result.excluded if row["sha256"] == sha["near.jpg"])
    assert near["match"] == "frozen.png" and near["mirrored"] and near["distance"] <= 4
    eligible = {row["sha256"] for row in result.eligible}
    assert sha["unrelated.png"] in eligible
    assert eligible.isdisjoint(reasons)
    assert len(eligible) + len(reasons) == len(sha)  # unique by SHA-256: the copy counts once


def test_test_split_images_stay_in_but_never_train(eligibility_inputs):
    sha = eligibility_inputs[-1]
    result = _eligibility(eligibility_inputs)
    rows = {row["sha256"]: row for row in result.eligible}
    assert rows[sha["usability-test.png"]]["test_splits"] == ["usability"]
    assert rows[sha["orientation-test.png"]]["test_splits"] == ["orientation"]
    excluded = {s for s, row in rows.items() if row["train_excluded"]}
    assert excluded == {sha["usability-test.png"], sha["orientation-test.png"]}
    assert rows[sha["unrelated.png"]]["test_splits"] == []
    assert rows[sha["unrelated.png"]]["width"] == 300
    assert result.counts == {
        "unique": 9,
        "eligible": 5,
        "train_excluded": 2,
        "test_split": {"orientation": 1, "usability": 1},
        "excluded": {"undecodable": 1, "frozen": 2, "frozen_near_duplicate": 1},
        "near_duplicate_groups": 1,
    }


def test_near_duplicate_groups_are_recorded(eligibility_inputs):
    sha = eligibility_inputs[-1]
    result = _eligibility(eligibility_inputs)
    pair = sorted([sha["pair-a.png"], sha["pair-b.jpg"]])
    assert result.groups == [pair]
    groups = {row["sha256"]: row["group"] for row in result.eligible}
    assert groups[sha["pair-a.png"]] == groups[sha["pair-b.jpg"]] == pair[0]
    assert groups[sha["unrelated.png"]] == sha["unrelated.png"]


def test_groups_are_the_union_of_all_pairs():
    from huginn.vehicles import mask_data

    # (normal, mirrored) dHashes, earlier normal vs later normal or mirrored: a~b and c~b
    # at distance 4, a and c 8 apart; d's mirror image is c; e is far from all
    a, b, c = (0, 0xFF << 10), (0b1111, 0xFF << 20), (0xFF, 0xFF << 30)
    d, e = (0x5555 << 40, 0xFF), (0xFFFF << 48, 0xFFFF << 48)
    groups = mask_data.near_duplicate_groups(["e", "a", "c", "b", "d"], [e, a, c, b, d])
    assert groups == [["a", "b", "c", "d"]]
    assert mask_data.near_duplicate_groups(["a", "c"], [a, c]) == []


def test_frozen_match_includes_distance_four_and_prefers_the_closest():
    from huginn.vehicles import mask_data

    frozen = [("edge.png", 0b1111), ("close.png", 0b1)]
    assert mask_data._nearest(frozen[:1], 0, 1 << 63) == {
        "match": "edge.png",
        "distance": 4,
        "mirrored": False,
    }
    assert mask_data._nearest(frozen, 0, 1 << 63)["match"] == "close.png"
    assert mask_data._nearest(frozen, 1 << 63, 0b1)["mirrored"]
    assert mask_data._nearest(frozen, 0b11111 << 8, 0b11111 << 16) is None


def test_same_inputs_give_the_same_list_and_groups(eligibility_inputs):
    first, second = _eligibility(eligibility_inputs), _eligibility(eligibility_inputs)
    assert first == second
    assert [row["sha256"] for row in first.eligible] == sorted(r["sha256"] for r in first.eligible)


def test_tampered_test_splits_are_refused(eligibility_inputs):
    run = eligibility_inputs[2]
    manifest = json.loads((run / "manifest.json").read_text())
    examples = Path(manifest["dataset_path"]) / "examples.json"
    examples.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        _eligibility(eligibility_inputs)
