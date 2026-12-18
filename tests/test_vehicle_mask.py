"""Offline contracts for the vehicle mask head: designs, combined model, timed path."""

import io

import numpy as np
import pytest
import torch
from PIL import Image, ImageChops, ImageDraw, ImageOps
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
