"""Offline contracts for the vehicle mask head: designs, combined model, timed path."""

import copy
import csv
import hashlib
import io
import json
import math
import os
import pickle
import random
import shutil
import subprocess
import sys
import time
import tomllib
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps
from torchvision.models import resnet18

from huginn.vehicles import background, mask_runtime, training, usability_model
from huginn.vehicles import mask_model as model
from huginn.vehicles.background import cutout, decode_full
from huginn.vehicles.background_eval import iou as background_iou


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
    with Image.open(io.BytesIO(result.webp)) as webp:
        assert webp.format == "WEBP" and webp.size == (300, 160)
    assert tuple(result.times_ms) == model.STAGES
    assert all(value >= 0 for value in result.times_ms.values())
    assert sum(result.times_ms.values()) == pytest.approx(result.total_ms, abs=1e-6)
    assert not result.empty


def _png(image, **options) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", **options)
    return buffer.getvalue()


def _webp(image, **options) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="WEBP", **options)
    return buffer.getvalue()


LEFT, RIGHT, UNKNOWN = (2.0, 0.0), (0.0, 2.0), (0.0, 0.0)  # orientation logits


def test_the_output_is_a_webp_at_quality_90_and_method_0():
    image = _pattern(5, (400, 225))
    result, _ = _predict_mask(image, _outputs()[2])
    expected = cutout(image, result.alpha)
    assert result.webp == _webp(expected, quality=90, method=0)
    assert result.webp != _webp(expected, quality=90)  # not libwebp's default method (4)
    # the background benchmark keeps its PNG, comparable with its recorded baseline
    assert background.encode_png(expected) == _png(expected)


def test_the_webp_keeps_the_alpha_exactly():
    image = _pattern(5, (560, 280))
    result, webp = _predict_mask(image, _box_mask(image.size, (40, 30, 110, 70)))
    expected = np.asarray(cutout(image, result.alpha))[..., 3]
    assert ((expected > 0) & (expected < 255)).any()  # soft edges
    assert np.array_equal(np.asarray(webp)[..., 3], expected)


@pytest.mark.parametrize(
    ("logits", "label", "mirrored"),
    [(LEFT, "left", True), (RIGHT, "right", False), (UNKNOWN, "unknown", False)],
)
@pytest.mark.parametrize("size", [None, 100])
def test_only_vehicles_labelled_left_are_mirrored(logits, label, mirrored, size):
    image = _pattern(9, (560, 280))
    mask = _box_mask(image.size, (10, 30, 110, 70), (10, 10, 40, 40))  # not symmetric
    result, webp = _predict_mask(image, mask, orientation=logits, width=size)
    reference, plain = _predict_mask(image, mask, orientation=RIGHT, width=size)
    assert result.orientation["label"] == label
    alpha, straight = np.asarray(webp)[..., 3], np.asarray(plain)[..., 3]
    assert not np.array_equal(straight, straight[:, ::-1])
    assert np.array_equal(alpha, straight[:, ::-1] if mirrored else straight)
    # the scored alpha stays as the source shows the vehicle
    assert np.array_equal(np.asarray(result.alpha), np.asarray(reference.alpha))


def _box_mask(size, *boxes) -> np.ndarray:
    """(1, 1, 224, 224) mask logits: inside only in ``boxes``, given in mask pixels from the
    top left corner of a ``size`` source in the padded square."""
    left, top, _, _ = model.padding_box(size)
    mask = np.full((1, 1, 224, 224), -30.0, dtype=np.float32)
    for x0, y0, x1, y1 in boxes:
        mask[0, 0, top + y0 : top + y1, left + x0 : left + x1] = 30.0
    return mask


def _predict_mask(image: Image.Image, mask: np.ndarray, *, orientation=RIGHT, **size):
    """The timed path's prediction and decoded WebP for an image with known mask logits; the
    vehicle faces right unless ``orientation`` says otherwise, so nothing is mirrored."""
    answers = _outputs(orientation)[:2]
    result = model.predict(
        _bytes(image), lambda x, _: (*answers, mask), usability_threshold=0.5, **size
    )
    with Image.open(io.BytesIO(result.webp)) as webp:
        return result, webp.convert("RGBA")


@pytest.mark.parametrize(
    ("source", "requested", "expected"),
    [
        ((1000, 500), {"width": 400}, (400, 200)),
        ((1000, 500), {"height": 400}, (800, 400)),
        ((1000, 500), {"width": 400, "height": 400}, (400, 200)),
        ((1000, 500), {"width": 400, "height": 100}, (200, 100)),
        ((1000, 500), {}, (1000, 500)),
        ((466, 810), {"width": 400, "height": 400}, (230, 400)),
        ((401, 401), {"width": 400, "height": 400}, (400, 400)),
        ((1000, 3), {"width": 400}, (400, 1)),
        ((300, 160), {"width": 300, "height": 160}, (300, 160)),
        ((300, 160), {"width": 600}, (300, 160)),  # never enlarged
        ((300, 160), {"width": 600, "height": 80}, (150, 80)),
    ],
)
def test_the_output_fits_the_requested_size(source, requested, expected):
    result, webp = _predict_mask(_pattern(6, source), _outputs()[2], **requested)
    assert webp.size == expected
    assert result.alpha.size == source  # scored at the source size


@pytest.mark.parametrize("requested", [{"width": 0}, {"height": -1}, {"width": 400, "height": 0}])
def test_a_requested_size_below_one_pixel_is_refused(requested):
    with pytest.raises(ValueError, match="at least 1 px"):
        _predict_mask(_pattern(6), _outputs()[2], **requested)


def test_a_source_wider_than_webp_allows_shrinks_to_its_limit():
    _, webp = _predict_mask(Image.new("RGB", (17000, 200), "red"), _outputs()[2])
    assert webp.size == (16383, 193)


def test_a_sliver_left_by_the_original_alpha_keeps_one_pixel_of_width():
    image = Image.new("RGBA", (300, 1000), (200, 0, 0, 0))
    ImageDraw.Draw(image).line((150, 0, 150, 999), fill=(200, 0, 0, 255))
    _, webp = _predict_mask(image, _outputs()[2], height=400)
    assert webp.size == (1, 400)  # 0.4 px wide by the ratio


def test_the_size_applies_to_the_cropped_vehicle_not_the_source():
    image = _pattern(8, (1120, 560))  # 5 source pixels per mask pixel
    result, webp = _predict_mask(image, _box_mask(image.size, (40, 30, 110, 70)), width=400)
    assert 350 <= webp.width <= 360  # 70 mask pixels plus the soft edge
    assert webp.size == cutout(image, result.alpha).size


@pytest.mark.parametrize("width", [400, None])
def test_no_background_colour_bleeds_into_the_edge(width):
    image = Image.new("RGB", (1120, 560), (0, 0, 255))
    draw = ImageDraw.Draw(image)
    body, cabin = (21, 51, 203, 89), (61, 21, 163, 60)  # mask pixels, 5 source pixels each
    for x0, y0, x1, y1 in (body, cabin):  # blue starts where the soft edge reaches alpha 0
        box = (5 * x0 - 3, 5 * y0 - 3, 5 * x1 + 2, 5 * y1 + 2)
        draw.rectangle(box, fill=(200, 0, 0))
    result, webp = _predict_mask(image, _box_mask(image.size, body, cabin), width=width)
    full = np.asarray(cutout(image, result.alpha))
    assert full[..., 2][full[..., 3] > 0].max() == 0 and full[..., 2].max() == 255
    output = np.asarray(webp)
    assert webp.width == (width or full.shape[1])
    # lossy: black instead of blue may still grey the faintest edge pixels
    _, green, blue, alpha = np.moveaxis(output.astype(int), -1, 0)
    assert (blue - green)[alpha > 0].max() <= 10  # 64 with the blue left under alpha 0
    assert (blue * alpha / 255).max() <= 5  # as seen on a dark page; 14 with the blue left
    assert output[..., 3].max() == 255 and output[..., 3].min() == 0


def test_original_alpha_bounds_the_mask_and_an_empty_mask_has_no_output():
    raw = _encoded("rgba")
    result = model.predict(raw, lambda x, size: _outputs(), usability_threshold=0.9)
    original = decode_full(raw).getchannel("A")
    assert np.array_equal(np.asarray(result.alpha), np.asarray(original))
    assert result.usability["decision"] == "usable"
    left, top, right, bottom = original.getbbox()
    with Image.open(io.BytesIO(result.webp)) as webp:
        assert webp.size == (right - left, bottom - top)
        assert webp.mode == "RGBA"
    empty = model.predict(raw, lambda x, size: _outputs(mask=-10.0), usability_threshold=0.9)
    assert empty.empty and empty.webp is None
    assert np.asarray(empty.alpha).max() == 0
    assert tuple(empty.times_ms) == model.STAGES


def _car_with_an_opening(paint, background="white", box=(90, 90, 110, 110)):
    """A 224×112 source whose mask has one see-through opening, painted in ``paint``. In the
    224 frame there are 56 px of padding above and below it."""
    image = Image.new("RGB", (224, 112), background)
    image.paste("navy", (40, 20, 180, 90))
    left, top, right, bottom = box
    image.paste(paint, (left, top - 56, right, bottom - 56))
    mask = np.full((1, 1, 224, 224), -6.0, dtype=np.float32)
    mask[..., 76:146, 40:180] = 6.0
    mask[..., top:bottom, left:right] = -2.0
    return image, mask


def _filled(image, mask):
    result = model.predict(
        _png(image), lambda x, size: (*_outputs()[:2], mask), usability_threshold=0.5
    )
    return result, np.asarray(result.alpha)


@pytest.mark.parametrize("background", ["white", "gold"])
@pytest.mark.parametrize("paint", ["silver", "black"])
def test_a_hole_in_the_vehicle_is_filled(paint, background):
    image, mask = _car_with_an_opening(paint, background)
    mask[..., 88:112, 88:112] = np.minimum(mask[..., 88:112, 88:112], 1.0)  # a soft edge
    result, alpha = _filled(image, mask)
    assert result.filled and alpha[20:90, 40:180].min() >= 254
    unchanged = np.asarray(model.mask_alpha(mask[0, 0], image.size)).copy()
    unchanged[32:56, 88:112] = alpha[32:56, 88:112]  # the hole and 2 px around it
    assert np.array_equal(alpha, unchanged)


@pytest.mark.parametrize(
    ("paint", "background"),
    [("white", "white"), ("gold", "gold"), ((235, 235, 235), "white")],
)
def test_a_gap_that_shows_the_background_stays_open(paint, background):
    result, alpha = _filled(*_car_with_an_opening(paint, background))
    assert not result.filled and alpha[34:54, 90:110].max() < 128


@pytest.mark.parametrize(
    "box",
    [
        (90, 60, 110, 110),  # through the roof
        (170, 90, 200, 110),  # through the side
    ],
)
def test_an_opening_that_reaches_the_background_stays_open(box):
    image, mask = _car_with_an_opening("silver", box=box)
    result, alpha = _filled(image, mask)
    assert not result.filled
    assert np.array_equal(alpha, np.asarray(model.mask_alpha(mask[0, 0], image.size)))


def test_an_opening_may_reach_the_background_diagonally():
    image, mask = _car_with_an_opening("silver", box=(90, 77, 110, 97))
    mask[..., 76, 110] = -2.0  # touches the opening's corner and the background above
    assert not _filled(image, mask)[0].filled


def test_a_window_that_is_transparent_in_the_source_stays_transparent():
    image, mask = _car_with_an_opening("silver")
    image.putalpha(255)
    image.paste((192, 192, 192, 0), (90, 34, 110, 54))
    alpha = _filled(image, mask)[1]
    assert alpha[34:54, 90:110].max() == 0 and alpha[20:30, 40:180].min() >= 254


@pytest.mark.filterwarnings("error")  # numpy's, for the median of nothing
def test_a_mask_without_any_background_is_left_alone():
    image, mask = _car_with_an_opening("silver")
    mask[..., 56:168, :] = 6.0  # the vehicle fills the source; only padding is left outside
    mask[..., 90:110, 90:110] = -2.0
    assert not _filled(image, mask)[0].filled


def test_the_report_counts_the_filled_images(tmp_path):
    scenes = [_car_with_an_opening(paint) for paint in ("silver", "white", "black")]
    masks = iter([scenes[0][1], *(mask for _, mask in scenes)])  # one warm-up
    label = Image.new("L", (224, 112), 0)
    label.paste(255, (40, 20, 180, 90))
    items = [model.Item(f"{i}.png", _png(image), label) for i, (image, _) in enumerate(scenes)]
    evaluation = model.evaluate_items(
        items,
        lambda x, size: (*_outputs()[:2], next(masks)),
        usability_threshold=0.5,
        warmup=1,
    )
    assert [row["filled"] for row in evaluation.images] == [True, False, True]
    path = model.publish_report(evaluation, output_root=tmp_path)
    assert json.loads((path / "report.json").read_text())["quality"]["overall"]["filled"] == 2
    summary = (path / "summary.md").read_text()
    assert "| light holes | filled |" in summary
    assert next(li for li in summary.splitlines() if li.startswith("| overall")).endswith(" 2 |")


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
    options = {"usability_threshold": 0.5, "clock": _ticks(), **kwargs}
    return model.evaluate_items(_items(), _segmenting(keep_shadow, halo), **options)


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
        "missing": None,
        "missing_light": None,
        "holes": 0,
        "light_holes": 0,
        "filled": 0,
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


def _body_scene(colour=(230, 230, 230), hole_alpha=0, hole=(10, 10, 15, 15)):
    """A 40×40 source, its label with a solid 30×30 body, and an alpha with a hole.
    The body without its 3 px edge is 24×24 = 576 px, from (8, 8) to (31, 31)."""
    image = Image.new("RGBA", (40, 40), "white")
    ImageDraw.Draw(image).rectangle((5, 5, 34, 34), fill=colour)
    reference = Image.new("L", image.size, 0)
    ImageDraw.Draw(reference).rectangle((5, 5, 34, 34), fill=255)
    alpha = reference.copy()
    ImageDraw.Draw(alpha).rectangle(hole, fill=hole_alpha)
    return alpha, reference, image


@pytest.mark.parametrize(
    ("scene", "missing", "light"),
    [
        ({"hole": (0, 0, 0, 0)}, 0, 0),  # outside the body
        ({}, 36, 36),
        ({"hole_alpha": 127}, 36, 36),
        ({"hole_alpha": 128}, 0, 0),  # still visible
        ({"hole": (5, 5, 34, 7)}, 0, 0),  # only the outer 3 px
        ({"hole": (5, 5, 34, 8)}, 24, 24),  # one row further in
        ({"colour": (180, 180, 180)}, 36, 36),
        ({"colour": (179, 255, 255)}, 36, 0),
        ({"colour": (255, 209, 0)}, 36, 0),  # yellow is bright, but not white
        ({"colour": (20, 20, 20)}, 36, 0),
        ({"colour": (20, 20, 20, 0)}, 36, 36),  # transparent: the model sees white
    ],
)
def test_missing_body_matches_hand_counted_pixels(scene, missing, light):
    alpha, reference, image = _body_scene(**scene)
    expected = (pytest.approx(missing / 576), pytest.approx(light / 576))
    assert model.missing_body(alpha, reference, image) == expected


def test_soft_or_tiny_labels_have_no_body_to_miss():
    alpha, reference, image = _body_scene()
    soft = reference.point(lambda value: min(value, 249))
    assert model.missing_body(alpha, soft, image) == (0.0, 0.0)
    assert model.missing_body(alpha, reference.point(lambda _: 0), image) == (0.0, 0.0)
    with pytest.raises(ValueError, match="does not match"):
        model.missing_body(alpha.crop((0, 0, 40, 39)), reference, image)


def _with_holes(widths, height=30):
    """The perfect stub with a hole per call, ``widths`` px wide, well inside the body."""
    perfect, remaining = _segmenting(False), list(widths)

    def forward(x, size):
        orientation, usability, mask = perfect(x, size)
        width = remaining.pop(0)
        mask[:, :, 56 + 30 : 56 + 30 + height, 60 : 60 + width] = -30.0
        return orientation, usability, mask

    return forward


@pytest.fixture
def unfilled(monkeypatch):
    """Leaves holes in the mask, so that a test can score them."""
    monkeypatch.setattr(model, "fill_holes", lambda logits, x, size: logits)


BODY_CORE = (200 - 8 - 6) * (80 - 6)  # the scenes' body without its 3 px edge


def test_holes_are_counted_but_are_not_a_bar(tmp_path, unfilled):
    forward = _with_holes([0, 4, 5, 10, 2])  # 30 px high: 0%, 0.87%, 1.09%, 2.18%, 0.44%
    evaluation = model.evaluate_items(
        _items(), forward, usability_threshold=0.5, clock=_ticks(), warmup=0
    )
    shares = [row["missing"] for row in evaluation.images]
    assert shares == pytest.approx([width * 30 / BODY_CORE for width in (0, 4, 5, 10, 2)])
    assert [row["missing_light"] for row in evaluation.images] == [0.0] * 5  # the body is red

    path = model.publish_report(evaluation, output_root=tmp_path)
    report = _strict_json(path / "report.json")
    assert report["decision"]["passed"] and "missing" not in report["decision"]["rule"]
    for group in (report["quality"]["overall"], report["quality"]["category"]["white"]):
        assert group["missing"] == pytest.approx(sum(shares) / 5)
        assert (group["holes"], group["light_holes"]) == (2, 0)
    assert report["missing"]["limit"] == 0.01
    names = ["scene-6.png", "scene-4.png", "scene-2.png", "scene-8.png"]  # none for no hole
    assert [row["name"] for row in report["missing"]["worst"]] == names
    assert report["missing"]["sheets"] == {"path": "sheets-missing", "images": 4}
    assert [p.name for p in (path / "sheets-missing").iterdir()] == ["001.jpg"]
    summary = (path / "summary.md").read_text(encoding="utf-8")
    assert "not a bar" in summary and "`scene-6.png` white: missing 2.18%, light 0.00%" in summary


def test_light_holes_are_counted_from_the_source_image():
    items = []
    for colour in ((230, 230, 230), (90, 90, 90)):
        _, reference, image = _body_scene(colour)
        items.append(model.Item(f"{colour[0]}.png", _bytes(image.convert("RGB")), reference))
    mask = np.full((1, 1, 224, 224), 30.0, np.float32)
    mask[:, :, 100:140, 100:140] = -30.0

    def forward(x, size):
        return (*_outputs()[:2], mask)

    evaluation = model.evaluate_items(items, forward, usability_threshold=0.5, clock=_ticks())
    light, dark = evaluation.images
    assert light["missing"] == light["missing_light"] == dark["missing"] > 0.01
    assert dark["missing_light"] == 0
    overall = model.report(evaluation)["quality"]["overall"]
    assert (overall["holes"], overall["light_holes"]) == (2, 1)


def test_the_missing_sheets_show_the_largest_holes_only(monkeypatch, unfilled):
    monkeypatch.setattr(model, "SHEET_IMAGES", 2)
    evaluation = model.evaluate_items(
        _items(), _with_holes([3, 9, 0, 6, 1]), usability_threshold=0.5, clock=_ticks(), warmup=0
    )
    assert [row["name"] for row, _, _ in evaluation.missing] == ["scene-2.png", "scene-6.png"]


def test_the_missing_sheets_get_their_own_images(tmp_path, monkeypatch, unfilled):
    drawn = {}

    def spy(items, directory):
        drawn[directory.name] = [label.split()[1] for label, _, _ in items]

    monkeypatch.setattr(model, "write_sheets", spy)
    evaluation = model.evaluate_items(
        _items(), _with_holes([0, 9, 0, 6, 1]), usability_threshold=0.5, clock=_ticks(), warmup=0
    )
    model.publish_report(evaluation, output_root=tmp_path)
    assert drawn["sheets-missing"] == ["scene-2.png", "scene-6.png", "scene-8.png"]
    assert len(drawn["sheets"]) == 5


def test_a_report_without_holes_has_no_missing_sheets(tmp_path):
    path = model.publish_report(_evaluate(), output_root=tmp_path)
    assert _strict_json(path / "report.json")["missing"]["sheets"]["images"] == 0
    assert not (path / "sheets-missing").exists()
    assert "Nothing is missing" in (path / "summary.md").read_text(encoding="utf-8")


def test_the_report_times_the_same_size_as_the_budget(monkeypatch):
    requested = []
    real = model.predict

    def spy(*args, width, height, **kwargs):
        requested.append((width, height))
        return real(*args, width=width, height=height, **kwargs)

    monkeypatch.setattr(model, "predict", spy)
    _evaluate(warmup=1)
    assert requested == [(400, 400)] * 6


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
        (_quality(), 60.0, []),  # every bar met exactly
        (_quality(iou=0.9699), 60.0, ["overall IoU 0.9699 < 0.97"]),
        (
            _quality(group=0.9499),
            60.0,
            ["category white IoU 0.9499 < 0.95", "tag light_vehicle IoU 0.9499 < 0.95"],
        ),
        (_quality(edge=0.0051), 60.0, ["leakage beyond 3 px 0.51% > 0.5%"]),
        (_quality(), 60.01, ["p95 60.0 ms > 60 ms end to end"]),
    ],
)
def test_decision_applies_the_bars(quality, p95, failures):
    latency = {"total": {"mean": 1.0, "p50": 1.0, "p95": p95, "max": p95}}
    decision = model.decide_mask(quality, latency)
    assert decision["failures"] == failures
    assert decision["passed"] == (not failures)


@pytest.mark.parametrize(("p95", "reached"), [(12.0, True), (30.0, True), (30.01, False)])
def test_missing_the_30_ms_goal_is_reported_but_never_fails_a_run(p95, reached):
    latency = {"total": {"mean": 1.0, "p50": 1.0, "p95": p95, "max": p95}}
    decision = model.decide_mask(_quality(), latency)
    assert decision["passed"] and decision["failures"] == []
    assert decision["goal"] == {"p95_ms": 30.0, "reached": reached}


def test_the_summary_says_whether_the_goal_is_reached(tmp_path):
    for step_s, text in ((0.004, "Goal: p95 <= 30 ms, reached."), (0.008, "30 ms, missed.")):
        evaluation = _evaluate(clock=_ticks(step_s))
        report = model.publish_report(evaluation, output_root=tmp_path / f"{step_s}")
        summary = (report / "summary.md").read_text(encoding="utf-8")
        assert text in summary and "**passes**" in summary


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


# --- Task 5: teacher run ------------------------------------------------------

STUB_TEACHER = {"teacher_file": "stub.onnx", "teacher_sha256": "stub-sha"}


def _stub_mask(image: Image.Image) -> Image.Image:
    """Deterministic stand-in for the teacher: dark pixels are foreground, soft at mid-grey."""
    return image.convert("L").point(lambda value: max(0, min(255, 3 * (170 - value))))


class _Teacher:
    """A stub remover that records the flattened images it sees."""

    def __init__(self, fail_at: int | None = None):
        self.seen: list[str] = []
        self.fail_at = fail_at

    def __call__(self, image: Image.Image) -> Image.Image:
        if self.fail_at is not None and len(self.seen) == self.fail_at:
            raise KeyboardInterrupt  # a hard kill in the middle of an image
        self.seen.append(hashlib.sha256(image.tobytes()).hexdigest())
        return _stub_mask(image)


@pytest.fixture
def teacher_inputs(eligibility_inputs, tmp_path):
    snapshot, frozen, run, sha = eligibility_inputs
    manifest = json.loads((frozen / "manifest.json").read_text())
    _write_json(frozen / "manifest.json", {**manifest, "teacher_sha256": "stub-sha"})
    return snapshot, frozen, run, sha, tmp_path / "teacher"


def _teach(inputs, remover=None, **kwargs):
    from huginn.vehicles import mask_data

    snapshot, frozen, run, _, root = inputs
    if "resume" not in kwargs:
        kwargs = {"threads": 2, **kwargs}
        args = (snapshot, frozen, run)
    else:
        args = ()
    return mask_data.run_teacher(
        *args,
        output_root=root,
        remover=remover or _Teacher(),
        teacher=STUB_TEACHER,
        **kwargs,
    )


ELIGIBLE = (
    "unrelated.png",
    "usability-test.png",
    "orientation-test.png",
    "pair-a.png",
    "pair-b.jpg",
)


def _flattened(raw: bytes) -> str:
    from huginn.vehicles.background import flatten_on_white

    return hashlib.sha256(flatten_on_white(decode_full(raw)).tobytes()).hexdigest()


def test_interrupted_run_resumes_without_recomputing_finished_images(teacher_inputs):
    first = _teach(teacher_inputs, limit=2)
    assert (first.finished, first.done, first.total, first.stop) == (False, 2, 5, "limit")
    killed = _Teacher(fail_at=1)
    with pytest.raises(KeyboardInterrupt):
        _teach(teacher_inputs, killed, resume=first.teacher_id)
    last = _Teacher()
    result = _teach(teacher_inputs, last, resume=first.teacher_id)
    assert result.finished and result.done == 5 and result.stop == "finished"
    assert len(last.seen) == 2  # 2 + 1 finished before, none of them recomputed
    root = teacher_inputs[-1]
    assert result.path == root / first.teacher_id
    assert not (root / ".unfinished" / first.teacher_id).exists()


def test_excluded_images_never_reach_the_teacher(teacher_inputs):
    snapshot = teacher_inputs[0]
    files = {p.name: p.read_bytes() for p in (snapshot / "images").iterdir() if p.is_file()}
    teacher = _Teacher()
    _teach(teacher_inputs, teacher)
    assert sorted(teacher.seen) == sorted(_flattened(files[name]) for name in ELIGIBLE)


def test_masks_equal_what_draft_references_produces(teacher_inputs, tmp_path):
    from huginn.vehicles import background_eval, mask_data

    snapshot, sha = teacher_inputs[0], teacher_inputs[3]
    result = _teach(teacher_inputs)
    _, labels, _ = mask_data.load_teacher_run(result.path)
    sample = tmp_path / "sample"
    (sample / "images").mkdir(parents=True)
    rows = []
    for name in ELIGIBLE:
        (sample / "images" / name).write_bytes((snapshot / "images" / name).read_bytes())
        rows.append({"name": name, "sha256": sha[name], "category": "white"})
    _write_json(sample / "samples.json", rows)
    _write_json(
        sample / "manifest.json",
        {"kind": "background-eval-sample", "samples_sha256": _sha(sample / "samples.json")},
    )
    references = background_eval.draft_references(sample, remover=_stub_mask)
    by_sha = {row["sha256"]: row for row in labels}
    for name in ELIGIBLE:
        ours = result.path / "masks" / by_sha[sha[name]]["mask"]
        theirs = references / f"{Path(name).stem}.png"
        assert ours.read_bytes() == theirs.read_bytes(), name


def test_an_unfinished_run_is_never_taken_for_a_finished_one(teacher_inputs):
    from huginn.vehicles import mask_data

    root = teacher_inputs[-1]
    first = _teach(teacher_inputs, limit=4)
    assert first.path == root / ".unfinished" / first.teacher_id
    assert [p.name for p in root.iterdir()] == [".unfinished"]
    with pytest.raises(ValueError, match="not a finished teacher run"):
        mask_data.load_teacher_run(first.path)
    result = _teach(teacher_inputs, resume=first.teacher_id)
    manifest, labels, eligibility = mask_data.load_teacher_run(result.path)
    assert manifest["kind"] == "mask-teacher" and len(labels) == 5
    assert manifest["counts"] == eligibility["counts"]
    assert manifest["teacher_sha256"] == "stub-sha"
    with pytest.raises(ValueError, match="already finished"):
        _teach(teacher_inputs, resume=first.teacher_id)
    (result.path / "masks" / labels[0]["mask"]).write_bytes(b"edited")
    with pytest.raises(ValueError, match="checksum"):
        mask_data.load_teacher_run(result.path)


def test_a_resume_with_different_settings_is_refused(teacher_inputs):
    first = _teach(teacher_inputs, limit=1)
    with pytest.raises(ValueError, match="threads"):
        _teach(teacher_inputs, resume=first.teacher_id, threads=4)
    assert _teach(teacher_inputs, resume=first.teacher_id, threads=2).finished


def test_a_teacher_other_than_the_frozen_sets_is_refused(teacher_inputs):
    from huginn.vehicles import mask_data

    snapshot, frozen, run, _, root = teacher_inputs
    with pytest.raises(ValueError, match="teacher"):
        mask_data.run_teacher(
            snapshot,
            frozen,
            run,
            threads=2,
            output_root=root,
            remover=_Teacher(),
            teacher={**STUB_TEACHER, "teacher_sha256": "other"},
        )
    assert not root.exists() or not any((root / ".unfinished").iterdir())


def test_changed_inputs_between_sessions_are_refused(teacher_inputs):
    first = _teach(teacher_inputs, limit=1)
    frozen = teacher_inputs[1]
    manifest = json.loads((frozen / "manifest.json").read_text())
    _write_json(frozen / "manifest.json", {**manifest, "note": "changed"})
    with pytest.raises(ValueError, match="frozen"):
        _teach(teacher_inputs, resume=first.teacher_id)


def test_a_torn_progress_line_is_redone_and_a_changed_mask_refused(teacher_inputs):
    first = _teach(teacher_inputs, limit=2)
    progress = first.path / "progress.jsonl"
    lines = progress.read_text().splitlines()
    torn = json.loads(lines[1])
    progress.write_text(lines[0] + "\n" + lines[1][:20], encoding="utf-8")
    teacher = _Teacher()
    second = _teach(teacher_inputs, teacher, resume=first.teacher_id, limit=1)
    assert second.done == 2 and len(teacher.seen) == 1
    rows = [json.loads(line) for line in progress.read_text().splitlines()]
    assert rows[1]["sha256"] == torn["sha256"] and rows[1]["session"] == 2
    (first.path / "masks" / f"{rows[0]['sha256']}.png").write_bytes(b"edited")
    with pytest.raises(ValueError, match="mask checksum"):
        _teach(teacher_inputs, resume=first.teacher_id)


def test_planned_stops_and_sessions_are_recorded(teacher_inputs):
    from huginn.vehicles import mask_data

    calls = iter([None, "signal"])
    first = _teach(teacher_inputs, should_stop=lambda: next(calls))
    assert (first.done, first.stop) == (1, "signal")
    result = _teach(teacher_inputs, resume=first.teacher_id, limit=10)
    manifest, labels, _ = mask_data.load_teacher_run(result.path)
    sessions = manifest["sessions"]
    assert [(s["session"], s["images"], s["stop"]) for s in sessions] == [
        (1, 1, "signal"),
        (2, 4, "finished"),
    ]
    assert all(s["code_revision"] is not None or s["code_dirty"] is None for s in sessions)
    timing = manifest["timing"]
    assert timing["seconds"] == pytest.approx(sum(row["seconds"] for row in labels))


def test_a_run_in_use_by_another_session_is_refused(teacher_inputs):
    from huginn.vehicles import mask_data

    first = _teach(teacher_inputs, limit=1)
    with mask_data._locked(first.path):
        with pytest.raises(ValueError, match="in use"):
            _teach(teacher_inputs, resume=first.teacher_id)


def test_keep_awake_holds_caffeinate_for_this_process_only(monkeypatch):
    from huginn import cli

    started = []

    class Process:
        def __init__(self, args, **kwargs):
            started.append((args, kwargs))
            self.stopped = False

        def terminate(self):
            self.stopped = True

        def wait(self):
            pass

    monkeypatch.setattr(cli.sys, "platform", "darwin")
    monkeypatch.setattr(cli.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(cli.subprocess, "Popen", Process)
    with cli._keep_awake():
        ((args, kwargs),) = started
    assert args[0] == "/usr/bin/caffeinate" and {"-i", "-s"} <= set(args)
    assert args[-2:] == ["-w", str(cli.os.getpid())]  # ends with us, even on a crash
    assert kwargs["start_new_session"]  # Ctrl-C reaches the run, not caffeinate
    monkeypatch.setattr(cli.sys, "platform", "linux")
    with cli._keep_awake():
        pass
    assert len(started) == 1


def test_session_stops_after_a_signal_or_the_hours(capsys):
    from huginn import cli

    now = [0.0]
    stop = cli._SessionStop(hours=6, clock=lambda: now[0])
    assert stop() is None
    now[0] = 6 * 3600
    assert stop() == "hours"
    stop = cli._SessionStop(hours=None, clock=lambda: now[0])
    stop.request(2, None)
    assert stop() == "signal"
    assert "after the current image" in capsys.readouterr().err
    with pytest.raises(KeyboardInterrupt):
        stop.request(2, None)
    cli._SessionStop(hours=None, what="batch").request(2, None)
    assert "after the current batch" in capsys.readouterr().err


def test_a_new_run_needs_all_its_inputs(teacher_inputs):
    from huginn.vehicles import mask_data

    snapshot, frozen, _, _, root = teacher_inputs
    with pytest.raises(ValueError, match="new teacher run needs"):
        mask_data.run_teacher(snapshot, frozen, output_root=root, remover=_Teacher())


# --- review batch ------------------------------------------------------------------------


def _car(colour=(180, 20, 20), size=(300, 160), *, roof=40, shadow=False) -> Image.Image:
    """A cutout with a cabin narrower than the body, as a real one; ``roof`` moves the cabin."""
    image = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    if shadow:  # a baked-in ground shadow, as many supplier cutouts have
        draw.rectangle((30, 126, 290, 145), fill=(0, 0, 0, 150))
    draw.rectangle((40, 70, 260, 125), fill=(*colour, 255))
    draw.rectangle((40 + roof, 30, 140 + roof, 70), fill=(*colour, 255))
    return image


def _alpha(*boxes, size=(100, 100), value=255) -> Image.Image:
    alpha = Image.new("L", size, 0)
    for box in boxes:
        ImageDraw.Draw(alpha).rectangle(box, fill=value)
    return alpha


@pytest.mark.parametrize(
    ("alpha", "checks"),
    [
        (_alpha(), ["empty"]),
        (_alpha((10, 10, 80, 80), value=127), ["empty"]),  # nothing at least half opaque
        (_alpha((0, 0, 99, 99)), ["full_frame", "borders"]),
        (_alpha((0, 5, 99, 99)), ["full_frame", "borders"]),  # exactly 95%
        (_alpha((1, 1, 98, 98)), ["full_frame"]),  # 96%, no border
        (_alpha((1, 5, 98, 98)), []),  # 92%
        (_alpha((0, 40, 99, 99)), ["borders"]),  # left, right and bottom
        (_alpha((0, 40, 0, 40), (99, 40, 99, 40), (50, 99, 50, 99)), ["borders"]),
        (_alpha((0, 40, 99, 80)), []),  # a tight crop: left and right only
        (_alpha((20, 30, 70, 60)), []),
        (_alpha((40, 40, 42, 42)), []),  # a small car on a large canvas is fine
    ],
)
def test_checks_flag_empty_full_frame_and_border_touching_masks_only(alpha, checks):
    from huginn.vehicles import mask_data

    assert mask_data.mask_checks(alpha)["checks"] == checks


def test_checks_report_coverage_and_borders():
    from huginn.vehicles import mask_data

    result = mask_data.mask_checks(_alpha((0, 50, 49, 99)))
    assert result == {"coverage": 0.25, "borders": 2, "checks": []}


@pytest.mark.parametrize(
    ("image", "source"),
    [
        (_car(), "real_alpha"),
        (_car(shadow=True), "teacher"),  # body only: a shadow in the alpha isn't the vehicle
        (Image.alpha_composite(Image.new("RGBA", (300, 160), "white"), _car()), "teacher"),
    ],
)
def test_a_real_alpha_is_the_label_only_if_it_is_the_body(image, source):
    from huginn.vehicles import mask_data

    mask = _car().getchannel("A").filter(ImageFilter.GaussianBlur(1))
    label, name = mask_data.choose_label(image, mask)
    assert name == source
    expected = image.getchannel("A") if source == "real_alpha" else mask
    assert label.mode == "L" and label.tobytes() == expected.tobytes()


def test_the_same_outline_in_another_colour_size_or_direction_is_one_group():
    from huginn.vehicles import mask_data

    masks = {
        "car": _car().getchannel("A"),
        "larger": _car().getchannel("A").resize((600, 320)),
        "mirrored": ImageOps.mirror(_car().getchannel("A")),
        "other": _car(roof=0).getchannel("A"),  # the same pose, another body
        "other mirrored": ImageOps.mirror(_car(roof=0).getchannel("A")),
    }
    outlines = {name: mask_data.outline(mask) for name, mask in masks.items()}
    same = {name: mask_data.same_outline(outlines["car"], o) for name, o in outlines.items()}
    assert same == {
        "car": True,
        "larger": True,
        "mirrored": True,
        "other": False,
        "other mirrored": False,
    }


def test_pairs_with_different_outlines_do_not_chain_into_one_group():
    from huginn.vehicles import mask_data

    names, hashes = ["a", "b", "c"], [(0, 1 << 63), (0b11, 1 << 62), (0b1111, 1 << 61)]
    assert mask_data.near_duplicate_groups(names, hashes) == [["a", "b", "c"]]
    asked = []

    def same(i, j):
        asked.append((i, j))
        return (i, j) == (1, 2)

    assert mask_data.near_duplicate_groups(names, hashes, same) == [["b", "c"]]
    assert asked == [(0, 1), (0, 2), (1, 2)]


def _split_rows(groups: dict[str, int], tested=()) -> list[dict]:
    return [
        {"sha256": f"{group}-{i}", "group": group, "train_excluded": f"{group}-{i}" in tested}
        for group, count in groups.items()
        for i in range(count)
    ]


def test_splits_are_85_15_with_whole_groups_and_no_tested_image_in_train():
    from huginn.vehicles import mask_data

    groups = {f"g{i:03}": 1 + i % 4 for i in range(400)}
    rows = _split_rows(groups, tested={"g003-2", "g010-0", "g011-1"})
    splits = mask_data.assign_splits(rows, seed=42)
    assert set(splits) == {row["sha256"] for row in rows}
    by_group = {}
    for row in rows:
        by_group.setdefault(row["group"], set()).add(splits[row["sha256"]])
    assert all(len(names) == 1 for names in by_group.values())
    assert [by_group[g] for g in ("g003", "g010", "g011")] == [{"validation"}] * 3
    assert list(splits.values()).count("validation") == 150  # of 1,000
    assert mask_data.assign_splits(rows[::-1], seed=42) == splits
    assert mask_data.assign_splits(rows, seed=43) != splits


def test_tested_groups_go_to_validation_even_beyond_its_share():
    from huginn.vehicles import mask_data

    rows = _split_rows({"tested": 6, "a": 2, "b": 2}, tested={"tested-0"})
    splits = mask_data.assign_splits(rows, seed=42)
    assert {s for s, split in splits.items() if split == "validation"} == {
        f"tested-{i}" for i in range(6)
    }


def test_a_group_too_large_for_the_rest_of_validation_is_skipped_not_split():
    from huginn.vehicles import mask_data

    rows = _split_rows({"large": 50, **{f"g{i:02}": 1 for i in range(50)}})
    splits = mask_data.assign_splits(rows, seed=42)
    assert {splits[f"large-{i}"] for i in range(50)} == {"train"}
    assert list(splits.values()).count("validation") == 15


def _tree(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): _sha(p) for p in sorted(root.rglob("*")) if p.is_file()}


def _publish_teacher_run(tmp_path, items) -> tuple[Path, dict[str, str]]:
    """A finished teacher run by hand; ``items`` is name → (image, teacher mask, tested)."""
    from huginn.vehicles import source

    originals = tmp_path / "originals"
    originals.mkdir()
    for name, (image, _, _) in items.items():
        (originals / name).write_bytes(_bytes(image))
    snapshot = source.import_snapshot(originals, output_root=tmp_path / "sources")
    sha = {name: _sha(originals / name) for name in items}
    run = tmp_path / "teacher" / "run"
    (run / "masks").mkdir(parents=True)
    eligible, labels = [], []
    for name, (image, mask, tested) in sorted(items.items(), key=lambda item: sha[item[0]]):
        file = f"{sha[name]}.png"
        mask.save(run / "masks" / file)
        base = {"name": f"{sha[name][:16]}.png", "sha256": sha[name]}
        size = {"width": image.width, "height": image.height}
        eligible.append({**base, "path": name, **size, "train_excluded": tested, "group": "old"})
        labels.append({**base, "mask": file, "mask_sha256": _sha(run / "masks" / file)})
    _write_json(run / "eligibility.json", {"eligible": eligible})
    _write_json(run / "labels.json", labels)
    _write_json(
        run / "manifest.json",
        {
            "kind": "mask-teacher",
            "teacher_id": "run",
            "snapshot": str(snapshot),
            "snapshot_manifest_sha256": _sha(snapshot / "manifest.json"),
            "file_sha256": {n: _sha(run / n) for n in ("eligibility.json", "labels.json")},
        },
    )
    return run, sha


def _on_white(image: Image.Image) -> Image.Image:
    return Image.alpha_composite(Image.new("RGBA", image.size, "white"), image).convert("RGB")


@pytest.fixture
def review_run(tmp_path):
    """Cars whose labels are the real alpha, the teacher's mask, or fail a check."""
    body = _car().getchannel("A")
    items = {
        "cutout.png": (_car(), body.filter(ImageFilter.GaussianBlur(1)), False),
        "shadow.png": (_car((1, 90, 1), shadow=True), body, False),
        "photo.png": (_on_white(_car((9, 9, 200))), body, True),
        "same-outline.png": (_on_white(_car((90, 9, 150))), body, False),
        "empty.png": (_pattern(1), Image.new("L", (300, 160), 0), False),
        "full.png": (_pattern(2), Image.new("L", (300, 160), 255), False),
    }
    for seed in range(3, 17):  # unrelated images with a plain mask each
        mask = _alpha((20 + seed, 30, 200 + seed, 60 + 5 * seed), size=(300, 160))
        items[f"pattern-{seed}.png"] = (_pattern(seed), mask, False)
    return _publish_teacher_run(tmp_path, items)


def _prepare(run, tmp_path, **kwargs):
    from huginn.vehicles import mask_data

    batch = mask_data.prepare_review(run, output_root=tmp_path / "labeling", **kwargs)
    labels = json.loads((batch / "labels.json").read_text())
    with (batch / "review.csv").open(newline="") as stream:
        review = list(csv.DictReader(stream))
    return batch, labels, review, json.loads((batch / "manifest.json").read_text())


def test_the_batch_has_one_label_per_image_with_its_split_and_checks(review_run, tmp_path):
    run, sha = review_run
    batch, labels, _, manifest = _prepare(run, tmp_path, sample=4)
    rows = {row["sha256"]: row for row in labels}
    assert len(labels) == len(rows) == 20 and set(rows) == set(sha.values())
    assert rows[sha["empty.png"]]["checks"] == ["empty"]
    assert rows[sha["full.png"]]["checks"] == ["full_frame", "borders"]
    assert sum(bool(row["checks"]) for row in labels) == 2
    # the four cars differ in colour only: one group, and one of them is in a test split
    cars = [rows[sha[n]] for n in ("cutout.png", "shadow.png", "photo.png", "same-outline.png")]
    assert {row["group"] for row in cars} == {min(row["sha256"] for row in cars)}
    assert {row["split"] for row in cars} == {"validation"}
    assert manifest["kind"] == "mask-review-batch" and manifest["teacher_run"] == str(run)
    assert manifest["counts"]["checks"] == {"empty": 1, "full_frame": 1, "borders": 1}
    assert manifest["counts"]["label_sources"] == {"real_alpha": 1, "teacher": 19}
    splits = manifest["counts"]["splits"]
    assert splits["validation"]["images"] == 4 and splits["train"]["images"] == 16
    assert splits["validation"]["train_excluded"] == 1 and splits["train"]["train_excluded"] == 0
    assert manifest["file_sha256"] == {"labels.json": _sha(batch / "labels.json")}


def test_only_real_alphas_are_stored_in_the_batch(review_run, tmp_path):
    from huginn.vehicles import mask_data

    run, sha = review_run
    batch, labels, _, manifest = _prepare(run, tmp_path, sample=4)
    assert [p.name for p in (batch / "masks").iterdir()] == [f"{sha['cutout.png']}.png"]
    for row in labels:
        path = mask_data.label_path(batch, manifest, row)
        assert path.parent.parent == (batch if row["label_source"] == "real_alpha" else run)
        assert _sha(path) == row["mask_sha256"]
    with Image.open(batch / "masks" / f"{sha['cutout.png']}.png") as stored:
        assert stored.tobytes() == _car().getchannel("A").tobytes()


def test_the_review_holds_the_seeded_sample_and_every_flagged_mask(review_run, tmp_path):
    run, sha = review_run
    batch, labels, review, manifest = _prepare(run, tmp_path, sample=8)
    flagged = {sha["empty.png"], sha["full.png"]}
    sampled = {row["sha256"] for row in labels if row["sampled"]}
    assert len(sampled) == 8
    assert {row["sha256"] for row in review} == sampled | flagged
    assert [int(row["row"]) for row in review] == list(range(1, len(review) + 1))
    assert {row["sha256"] for row in review[:2]} == flagged  # the likeliest rejects first
    assert {r["sha256"]: str(r["row"]) for r in labels if r["row"]} == {
        r["sha256"]: r["row"] for r in review
    }
    context = {"row", "name", "sha256", "label_source", "checks"}
    assert all(not value for row in review for key, value in row.items() if key not in context)
    assert manifest["counts"]["review"] == {
        "rows": len(review),
        "sampled": 8,
        "flagged": 2,
        "flagged_reviewed": 2,
    }
    again = _prepare(run, tmp_path, sample=8)
    assert again[0] != batch and again[1:3] == (labels, review)
    assert _prepare(run, tmp_path, sample=8, seed=7)[2] != review


def test_above_the_limit_a_seeded_part_of_the_flagged_masks_is_reviewed(
    review_run, tmp_path, monkeypatch
):
    from huginn.vehicles import mask_data

    monkeypatch.setattr(mask_data, "MAX_FLAGGED", 1)
    _, labels, review, manifest = _prepare(review_run[0], tmp_path, sample=0)
    assert len(review) == 1 and review[0]["checks"]
    assert sum(bool(row["checks"]) for row in labels) == 2
    counts = manifest["counts"]["review"]
    assert (counts["flagged"], counts["flagged_reviewed"]) == (2, 1)


def test_sheets_show_the_label_that_will_be_used(review_run, tmp_path, monkeypatch):
    from huginn.vehicles import background_eval, mask_data

    shown = []

    def write_sheets(items, directory):
        shown.extend(items)
        background_eval.write_sheets(items, directory)

    monkeypatch.setattr(mask_data, "write_sheets", write_sheets)
    batch, labels, review, manifest = _prepare(review_run[0], tmp_path, sample=20)
    assert len(list((batch / "sheets").glob("*.jpg"))) == 3  # 20 rows, 8 per sheet
    rows = {row["name"]: row for row in labels}
    for (text, original, alpha), entry in zip(shown, review, strict=True):
        assert text.split()[:2] == [entry["row"], entry["name"]]
        assert entry["label_source"] in text and entry["checks"] in text
        row = rows[entry["name"]]
        assert original.size == alpha.size == (row["width"], row["height"])
        with Image.open(mask_data.label_path(batch, manifest, row)) as label:
            assert alpha.tobytes() == label.tobytes()


def test_a_failed_batch_publishes_nothing_and_the_teacher_run_never_changes(
    review_run, tmp_path, monkeypatch
):
    from huginn.vehicles import mask_data

    run = review_run[0]
    before = _tree(tmp_path / "teacher"), _tree(tmp_path / "sources")
    batch, *_ = _prepare(run, tmp_path, sample=4)
    published = _tree(tmp_path / "labeling")

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(mask_data, "write_sheets", fail)
    with pytest.raises(OSError, match="disk full"):
        _prepare(run, tmp_path, sample=4)
    assert _tree(tmp_path / "labeling") == published
    assert [p.name for p in (tmp_path / "labeling").iterdir()] == [batch.name]
    assert (_tree(tmp_path / "teacher"), _tree(tmp_path / "sources")) == before


def test_a_batch_inside_the_teacher_run_or_from_changed_inputs_is_refused(review_run, tmp_path):
    from huginn.vehicles import mask_data

    run = review_run[0]
    with pytest.raises(ValueError, match="overlap"):
        mask_data.prepare_review(run, output_root=run / "labeling")
    snapshot = Path(json.loads((run / "manifest.json").read_text())["snapshot"])
    manifest = json.loads((snapshot / "manifest.json").read_text())
    _write_json(snapshot / "manifest.json", {**manifest, "note": "changed"})
    with pytest.raises(ValueError, match="checksum"):
        mask_data.prepare_review(run, output_root=tmp_path / "labeling")


def test_prepare_command_reads_a_run_as_the_teacher_publishes_it(teacher_inputs, tmp_path, capsys):
    from huginn.cli import main

    sha = teacher_inputs[3]
    run = _teach(teacher_inputs).path
    root = tmp_path / "labeling"
    assert main(["vehicles", "mask", "prepare", str(run), "--output-root", str(root)]) == 0
    (batch,) = root.iterdir()
    rows = {row["sha256"]: row for row in json.loads((batch / "labels.json").read_text())}
    assert set(rows) == {sha[name] for name in ELIGIBLE}
    assert rows[sha["pair-a.png"]]["group"] == rows[sha["pair-b.jpg"]]["group"]
    assert rows[sha["usability-test.png"]]["split"] == "validation"
    assert rows[sha["orientation-test.png"]]["split"] == "validation"
    guide = Path(__file__).parents[1] / "docs" / "vehicle-mask-review-guide.md"
    assert (batch / "review-guide.md").read_bytes() == guide.read_bytes()
    out = capsys.readouterr().out
    assert str(batch) in out and "train" in out and "Stop" in out
    unfinished = _teach(teacher_inputs, limit=1).path
    assert main(["vehicles", "mask", "prepare", str(unfinished), "--output-root", str(root)]) == 1
    assert "not a finished teacher run" in capsys.readouterr().err


# --- agent review and freeze -------------------------------------------------------------


def _add_exclusions(run: Path, twin: str, reasons: dict[str, list[str]], tmp_path) -> None:
    """Give a run the frozen set and usability run a freeze reads its exclusions from.

    The frozen image is unrelated; its reference is the mask ``twin``, mirrored and larger.
    ``reasons`` is SHA-256 → the usability review's reasons.
    """
    frozen = tmp_path / "frozen"
    (frozen / "images").mkdir(parents=True)
    (frozen / "references").mkdir()
    (frozen / "images/frozen.png").write_bytes(_bytes(_pattern(99, (600, 320))))
    with Image.open(run / "masks" / f"{twin}.png") as mask:
        ImageOps.mirror(mask.resize((600, 320))).save(frozen / "references/frozen.png")
    item = {
        "name": "frozen.png",
        "sha256": _sha(frozen / "images/frozen.png"),
        "reference": "frozen.png",
        "reference_sha256": _sha(frozen / "references/frozen.png"),
    }
    _write_json(frozen / "manifest.json", {"kind": "background-eval-frozen", "items": [item]})

    dataset, usability = tmp_path / "usability-dataset", tmp_path / "usability-run"
    examples = [{"sha256": key, "reasons": value} for key, value in reasons.items()]
    _write_json(dataset / "examples.json", examples)
    _write_json(
        dataset / "manifest.json",
        {"kind": "usability-dataset", "examples_sha256": _sha(dataset / "examples.json")},
    )
    _write_json(
        usability / "manifest.json",
        {
            "kind": "usability-run",
            "dataset_path": str(dataset),
            "dataset_manifest_sha256": _sha(dataset / "manifest.json"),
        },
    )
    manifest = json.loads((run / "manifest.json").read_text())
    inputs = {
        "frozen_set": str(frozen),
        "frozen_manifest_sha256": _sha(frozen / "manifest.json"),
        "usability_run": str(usability),
        "usability_manifest_sha256": _sha(usability / "manifest.json"),
    }
    _write_json(run / "manifest.json", {**manifest, **inputs})


@pytest.fixture
def dataset_run(review_run, tmp_path):
    """``review_run`` where ``pattern-5`` has the outline of the frozen reference.

    ``pattern-7`` has no vehicle; ``pattern-8`` is unusable, but has one.
    """
    run, sha = review_run
    reasons = {
        sha["pattern-7.png"]: ["no_vehicle"],
        sha["pattern-8.png"]: ["too_small"],
        sha["pattern-9.png"]: [],
        "0" * 64: ["no_vehicle"],  # not in this run
    }
    _add_exclusions(run, sha["pattern-5.png"], reasons, tmp_path)
    return run, sha


def _edit_review(batch: Path, edit) -> None:
    """Rewrite review.csv after ``edit(rows)`` changed the rows in place."""
    path = batch / "review.csv"
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    fields = list(rows[0])
    edit(rows)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def _check_all(rows) -> None:
    for row in rows:
        row |= {"checked_by": "Felix", "checked_at": "2026-12-28T10:00:00+00:00"}


def _checked_batch(run, tmp_path, rejected=None, sample=8) -> Path:
    """A batch after the agent's pass and the human check; ``rejected`` is name → reason."""
    from huginn.vehicles import mask_data

    batch, _, review, _ = _prepare(run, tmp_path, sample=sample)
    decisions = {row["name"]: {"status": "accepted"} for row in review}
    for name, reason in (rejected or {}).items():
        decisions[name] = {"status": "rejected", "reason": reason}
    mask_data.apply_agent_review(batch, decisions)
    _edit_review(batch, _check_all)
    return batch


def _freeze(batch, tmp_path, **kwargs):
    from huginn.vehicles import mask_data

    kwargs = {"approve_review": True, "output_root": tmp_path / "datasets", **kwargs}
    dataset = mask_data.freeze_dataset(batch, **kwargs)
    files = ("examples.json", "excluded.json", "manifest.json")
    return dataset, *(json.loads((dataset / name).read_text()) for name in files)


def test_the_agent_review_fills_everything_but_the_human_check(review_run, tmp_path):
    from huginn.vehicles import mask_data

    batch, _, review, _ = _prepare(review_run[0], tmp_path, sample=4)
    before = _tree(batch)
    decisions = {row["name"]: {"status": "accepted"} for row in review}
    decisions[review[0]["name"]] = {"status": "rejected", "reason": "background"}
    counts = mask_data.apply_agent_review(batch, decisions)
    assert counts == {"rows": len(review), "rejected": 1, "reasons": {"background": 1}}
    filled = mask_data.read_review(batch)
    for blank, row in zip(review, filled, strict=True):
        status = "rejected" if row["name"] == review[0]["name"] else "accepted"
        reason = "background" if status == "rejected" else ""
        assert row == {
            **blank,
            "status": status,
            "reason": reason,
            "agent_status": status,
            "agent_reason": reason,
            "annotator": "agent",
        }
        assert row["checked_by"] == row["checked_at"] == ""
    after = _tree(batch)
    assert {name for name in after if after[name] != before.get(name)} == {"review.csv"}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d, first: d.update({"nope.png": {"status": "accepted"}}), "unknown names"),
        (lambda d, first: d.pop(first), "1 rows have no agent decision"),
        (lambda d, first: d.update({first: {"status": "fine"}}), "unknown status"),
        (lambda d, first: d.update({first: {"status": "rejected"}}), "needs one of the reasons"),
        (
            lambda d, first: d.update({first: {"status": "rejected", "reason": "ugly"}}),
            "needs one of the reasons",
        ),
        (
            lambda d, first: d.update({first: {"status": "accepted", "reason": "edge"}}),
            "accepted cannot have a reason",
        ),
        (
            lambda d, first: d.update({first: {"status": "accepted", "checked_by": "Felix"}}),
            "may only set",
        ),
    ],
)
def test_inconsistent_agent_decisions_change_nothing(review_run, tmp_path, change, message):
    from huginn.vehicles import mask_data

    batch, _, review, _ = _prepare(review_run[0], tmp_path, sample=4)
    before = _tree(batch)
    decisions = {row["name"]: {"status": "accepted"} for row in review}
    change(decisions, review[0]["name"])
    with pytest.raises(ValueError, match=message):
        mask_data.apply_agent_review(batch, decisions)
    assert _tree(batch) == before


def test_the_agent_never_overwrites_a_human_check(review_run, tmp_path):
    from huginn.vehicles import mask_data

    batch, _, review, _ = _prepare(review_run[0], tmp_path, sample=4)
    _edit_review(batch, lambda rows: rows[1].update(checked_by="Felix"))
    with pytest.raises(ValueError, match="human-checked"):
        mask_data.apply_agent_review(batch, {r["name"]: {"status": "accepted"} for r in review})


def test_a_frozen_dataset_holds_every_label_but_the_excluded_ones(dataset_run, tmp_path):
    from huginn.vehicles import mask_data

    run, sha = dataset_run
    names = {key: f"{value[:16]}.png" for key, value in sha.items()}
    batch = _checked_batch(
        run, tmp_path, {names["empty.png"]: "missing_part", names["full.png"]: "background"}
    )
    dataset, examples, excluded, manifest = _freeze(batch, tmp_path)
    rows = {row["sha256"]: row for row in json.loads((batch / "labels.json").read_text())}
    out = {sha[n] for n in ("empty.png", "full.png", "pattern-5.png", "pattern-7.png")}
    assert {row["sha256"] for row in excluded} == out
    assert {row["sha256"] for row in examples} == set(sha.values()) - out

    review = {row["name"]: row for row in mask_data.read_review(batch)}
    checked = ("status", "reason", "agent_status", "agent_reason", "annotator")
    checked += ("checked_by", "checked_at")
    for row in examples + excluded:
        result = review.get(row["name"])
        assert row["review"] == (result and {key: result[key] for key in checked})
        assert rows[row["sha256"]].items() <= row.items()  # split, group, checks, source, …
    assert any(row["review"] is None for row in examples)
    assert any(row["label_source"] == "real_alpha" for row in examples)

    stored = {path.name: _sha(path) for path in (dataset / "masks").iterdir()}
    assert stored == {row["mask"]: row["mask_sha256"] for row in examples}
    assert manifest["kind"] == "mask-dataset" and manifest["dataset_id"] == dataset.name
    assert manifest["batch_manifest_sha256"] == _sha(batch / "manifest.json")
    assert manifest["teacher_manifest_sha256"] == _sha(run / "manifest.json")
    assert manifest["file_sha256"] == {
        name: _sha(dataset / name) for name in ("examples.json", "excluded.json", "review.csv")
    }
    assert (dataset / "review.csv").read_bytes() == (batch / "review.csv").read_bytes()
    assert manifest["counts"]["images"] == len(examples) == 16
    assert sum(part["images"] for part in manifest["counts"]["splits"].values()) == 16


def test_look_alikes_and_images_without_a_vehicle_are_listed_with_their_reason(
    dataset_run, tmp_path
):
    run, sha = dataset_run
    _, examples, excluded, manifest = _freeze(_checked_batch(run, tmp_path), tmp_path)
    rows = {row["sha256"]: row for row in excluded}
    assert set(rows) == {sha["pattern-5.png"], sha["pattern-7.png"]}
    twin = rows[sha["pattern-5.png"]]
    assert twin["reasons"] == ["frozen_look_alike"]
    assert twin["look_alike"]["match"] == "frozen.png" and twin["look_alike"]["mirrored"]
    assert twin["look_alike"]["iou"] >= 0.97
    empty = rows[sha["pattern-7.png"]]
    assert empty["reasons"] == ["no_vehicle"] and empty["look_alike"] is None
    assert sha["pattern-8.png"] in {row["sha256"] for row in examples}  # unusable, but a vehicle
    counts = manifest["counts"]["excluded"]
    assert counts == {
        "rejected": 0,
        "late_rejected": 0,
        "frozen_look_alike": 1,
        "no_vehicle": 1,
    }


def test_look_alikes_are_found_by_the_teacher_mask_even_if_the_label_is_a_real_alpha(tmp_path):
    cut_out = _car()
    ImageDraw.Draw(cut_out).rectangle((85, 35, 135, 65), fill=(0, 0, 0, 0))  # empty windows
    items = {"windows.png": (cut_out, _car().getchannel("A"), False)}
    run, sha = _publish_teacher_run(tmp_path, items)
    _add_exclusions(run, sha["windows.png"], {}, tmp_path)
    _, examples, (row,), _ = _freeze(_checked_batch(run, tmp_path, sample=1), tmp_path)
    assert not examples and row["label_source"] == "real_alpha"
    assert row["reasons"] == ["frozen_look_alike"]


def test_an_image_excluded_twice_keeps_both_reasons(dataset_run, tmp_path):
    run, sha = dataset_run
    name = f"{sha['pattern-7.png'][:16]}.png"
    batch = _checked_batch(run, tmp_path, {name: "no_vehicle"}, sample=20)
    _, _, excluded, manifest = _freeze(batch, tmp_path)
    (row,) = (row for row in excluded if row["name"] == name)
    assert row["reasons"] == ["rejected", "no_vehicle"]
    assert row["review"]["reason"] == "no_vehicle"
    assert manifest["counts"]["excluded"]["rejected"] == 1


def test_the_rejection_rate_counts_the_sample_not_the_flagged_masks(dataset_run, tmp_path):
    run, sha = dataset_run
    _, labels, review, _ = _prepare(run, tmp_path, sample=8)
    sampled = [row["name"] for row in labels if row["sampled"] and not row["checks"]]
    flagged = [row["name"] for row in labels if row["checks"] and not row["sampled"]]
    assert flagged and len(review) == 8 + len(flagged)
    rejected = {sampled[0]: "shadow", sampled[1]: "edge", flagged[0]: "background"}
    _, _, _, manifest = _freeze(_checked_batch(run, tmp_path, rejected), tmp_path)
    assert manifest["counts"]["excluded"]["rejected"] == 3
    assert manifest["sample"] == {
        "rows": 8,
        "rejected": 2,
        "rejection_rate": 0.25,
        "reasons": {"edge": 1, "shadow": 1},
    }


def _set(**values):
    return lambda rows: rows[0].update(values)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (_set(checked_by=" "), "not checked"),
        (_set(checked_at=""), "not checked"),
        (_set(checked_at="yesterday"), "ISO"),
        (_set(checked_at="2026-12-28T10:00:00+01:00"), "UTC"),
        (_set(status=""), "unknown status"),
        (_set(status="rejected"), "needs one of the reasons"),
        (_set(reason="shadow"), "accepted cannot have a reason"),
        (_set(name="nope.png"), "names"),
        (lambda rows: rows.pop(), "names"),
        (lambda rows: rows.append(rows[0]), "names"),
        (_set(sha256="0" * 64), "sha256 was edited"),
        (_set(row="99"), "row was edited"),
        (_set(label_source="other"), "label_source was edited"),
        (_set(checks="edited"), "checks was edited"),
    ],
)
def test_an_unchecked_or_edited_review_is_refused(dataset_run, tmp_path, edit, message):
    batch = _checked_batch(dataset_run[0], tmp_path)
    _edit_review(batch, edit)
    with pytest.raises(ValueError, match=message):
        _freeze(batch, tmp_path)
    assert not (tmp_path / "datasets").exists()


def test_changed_labels_or_inputs_are_refused(dataset_run, tmp_path):
    run, sha = dataset_run
    batch = _checked_batch(run, tmp_path)
    changed = Image.new("L", (300, 160), 255)
    paths = [
        batch / "labels.json",
        batch / "masks" / f"{sha['cutout.png']}.png",
        run / "masks" / f"{sha['pattern-9.png']}.png",
        run / "manifest.json",
        tmp_path / "frozen/manifest.json",
        tmp_path / "frozen/references/frozen.png",
        tmp_path / "usability-run/manifest.json",
        tmp_path / "usability-dataset/examples.json",
    ]
    for path in paths:
        original = path.read_bytes()
        path.write_bytes(original + b"\n" if path.suffix == ".json" else _bytes(changed))
        with pytest.raises(ValueError, match="checksum mismatch"):
            _freeze(batch, tmp_path)
        path.write_bytes(original)
    assert not (tmp_path / "datasets").exists()
    _freeze(batch, tmp_path)


def test_nothing_is_published_without_approval_or_after_a_failure(
    dataset_run, tmp_path, monkeypatch
):
    from huginn.vehicles import mask_data

    batch = _checked_batch(dataset_run[0], tmp_path)
    before = _tree(tmp_path)
    with pytest.raises(ValueError, match="--approve-review"):
        mask_data.freeze_dataset(batch, output_root=tmp_path / "datasets")
    assert _tree(tmp_path) == before

    def fail(*args):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(mask_data, "_publish", fail)
        with pytest.raises(OSError, match="disk full"):
            _freeze(batch, tmp_path)
    assert _tree(tmp_path) == before and list((tmp_path / "datasets").iterdir()) == []
    first, second = _freeze(batch, tmp_path), _freeze(batch, tmp_path)
    assert first[0] != second[0] and first[1:3] == second[1:3]
    assert {k: v for k, v in _tree(tmp_path).items() if not k.startswith("datasets/")} == before


def test_a_dataset_inside_its_batch_is_refused(dataset_run, tmp_path):
    batch = _checked_batch(dataset_run[0], tmp_path)
    with pytest.raises(ValueError, match="overlap"):
        _freeze(batch, tmp_path, output_root=batch / "datasets")


CHECKED = {"checked_by": "Felix", "checked_at": "2026-12-28T10:00:00+00:00"}


def _late_file(tmp_path, *rows, fields=("name", "reason", "checked_by", "checked_at")) -> Path:
    path = tmp_path / "late.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_late_rejections_only_remove_their_images(dataset_run, tmp_path):
    run, sha = dataset_run
    batch = _checked_batch(run, tmp_path)
    before = _tree(batch)
    _, examples, excluded, manifest = _freeze(batch, tmp_path)
    unreviewed = next(row for row in examples if row["review"] is None)
    accepted = next(row for row in examples if row["review"])
    twin = next(row for row in excluded if row["look_alike"])
    late = _late_file(
        tmp_path,
        {"name": unreviewed["name"], "reason": "missing_part", **CHECKED},
        {"name": accepted["name"], "reason": "background", **CHECKED},
        {"name": twin["name"], "reason": "edge", **CHECKED},
    )
    dataset, fewer, more, changed = _freeze(batch, tmp_path, late_rejections=late)
    gone = {unreviewed["name"], accepted["name"]}
    assert fewer == [row for row in examples if row["name"] not in gone]
    assert {path.name for path in (dataset / "masks").iterdir()} == {r["mask"] for r in fewer}

    rows = {row["name"]: row for row in more}
    assert rows.keys() == gone | {row["name"] for row in excluded}
    first = rows[unreviewed["name"]]
    assert first["reasons"] == ["late_rejected"] and first["review"] is None
    assert first["late_rejection"] == {"reason": "missing_part", **CHECKED}
    assert rows[accepted["name"]]["review"] == accepted["review"]  # the review stays as it was
    assert rows[twin["name"]]["reasons"] == ["late_rejected", "frozen_look_alike"]
    others = [row for row in more if row["name"] not in {*gone, twin["name"]}]
    assert others == [row for row in excluded if row["name"] != twin["name"]]
    assert all(row["late_rejection"] is None for row in others)

    assert changed["counts"]["excluded"] == {**manifest["counts"]["excluded"], "late_rejected": 3}
    assert changed["sample"] == manifest["sample"]
    assert (dataset / "late-rejections.csv").read_bytes() == late.read_bytes()
    digest = changed["file_sha256"].pop("late-rejections.csv")
    assert digest == _sha(late) and changed["file_sha256"].keys() == manifest["file_sha256"].keys()
    assert _tree(batch) == before


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"name": "nope.png"}, "unknown names"),
        ({"reason": ""}, "needs one of the reasons"),
        ({"reason": "ugly"}, "needs one of the reasons"),
        ({"checked_by": " "}, "not checked"),
        ({"checked_at": ""}, "not checked"),
        ({"checked_at": "yesterday"}, "ISO"),
        ({"checked_at": "2026-12-28T10:00:00+01:00"}, "UTC"),
        ("repeated", "repeated names"),
        ("empty", "no late rejections"),
        ("columns", "must have the columns"),
    ],
)
def test_inconsistent_late_rejections_are_refused(dataset_run, tmp_path, change, message):
    run, sha = dataset_run
    batch = _checked_batch(run, tmp_path)
    row = {"name": f"{sha['pattern-9.png'][:16]}.png", "reason": "missing_part", **CHECKED}
    if change == "columns":
        late = _late_file(tmp_path, {"name": row["name"]}, fields=("name",))
    else:
        rows = {"repeated": [row, row], "empty": []}
        late = _late_file(tmp_path, *(rows[change] if isinstance(change, str) else [row | change]))
    with pytest.raises(ValueError, match=message):
        _freeze(batch, tmp_path, late_rejections=late)
    assert not (tmp_path / "datasets").exists()


def _outline_mask(rows: int, *, windows=255, blur=0, size=224) -> Image.Image:
    """A body of ``rows`` × 100 px with a window area of the given alpha, off-centre."""
    mask = _alpha((20, 60, 119, 59 + rows), size=(224, 224))
    ImageDraw.Draw(mask).rectangle((40, 70, 99, 89), fill=windows)
    return mask.filter(ImageFilter.GaussianBlur(blur)).resize((size, size))


@pytest.mark.parametrize(
    ("mask", "found"),
    [
        (_outline_mask(100), True),
        (_outline_mask(97), True),  # exactly 0.97
        (_outline_mask(96), False),
        (ImageOps.mirror(_outline_mask(100)), True),
        (_outline_mask(100, size=448), True),
        (_outline_mask(100, windows=130), True),  # see-through windows: only the outline agrees
        (_alpha((20, 60, 119, 159), size=(224, 224), value=127), False),  # nothing half opaque
        (_alpha((100, 60, 199, 159), size=(224, 224)), False),  # as large, but elsewhere
        (Image.new("L", (224, 224), 0), False),
    ],
)
def test_look_alikes_share_a_frozen_outline(mask, found):
    from huginn.vehicles import mask_data

    references = [("other", _alpha((0, 0, 50, 50), size=(224, 224))), ("car", _outline_mask(100))]
    twins = mask_data.frozen_look_alikes([("image", mask)], references)
    assert set(twins) == ({"image"} if found else set())
    if found:
        assert twins["image"]["match"] == "car"


def test_soft_edges_count_as_the_same_outline():
    """Edges that are soft in both masks: the halves above 0.5 differ, the alphas hardly do."""
    from huginn.vehicles import mask_data

    size = (224, 224)
    one, other = _alpha((20, 60, 119, 159), size=size), _alpha((20, 60, 119, 159), size=size)
    ImageDraw.Draw(one).rectangle((20, 160, 119, 165), fill=124)
    ImageDraw.Draw(other).rectangle((20, 160, 119, 165), fill=131)
    assert background_iou(one, other) < 0.97
    assert set(mask_data.frozen_look_alikes([("image", one)], [("car", other)])) == {"image"}


def test_freeze_command_needs_the_approval_and_reports_the_exclusions(
    dataset_run, tmp_path, capsys
):
    from huginn.cli import main

    batch, root = _checked_batch(dataset_run[0], tmp_path), tmp_path / "datasets"
    command = ["vehicles", "mask", "freeze", str(batch), "--output-root", str(root)]
    assert main(command) == 1
    assert "--approve-review" in capsys.readouterr().err and not root.exists()
    assert main([*command, "--approve-review"]) == 0
    (dataset,) = root.iterdir()
    out = capsys.readouterr().out
    assert str(dataset) in out and "0 of 8" in out and '"frozen_look_alike": 1' in out

    kept = json.loads((dataset / "examples.json").read_text())[0]
    late = _late_file(tmp_path, {"name": kept["name"], "reason": "edge", **CHECKED})
    assert main([*command, "--approve-review", "--late-rejections", str(late)]) == 0
    assert '"late_rejected": 1' in capsys.readouterr().out


# --- composites on hard backgrounds --------------------------------------------------------

RED = (255, 0, 0)
BACKGROUNDS = ("off_white", "yellow_banner", "checkerboard", "white", "studio", "photo")
BRIGHT = ("bright_white", "bright_off_white", "bright_studio")  # with brightened cars
PHOTO = Image.effect_noise((400, 300), 60).convert("RGB")


def _soft_car(rear_lift=0) -> Image.Image:
    """A red cutout with two tyres, soft edges and a half see-through window.

    The left tyre stands ``rear_lift`` px higher, as in a three-quarter view. The body
    overhangs both tyres well above the ground.
    """
    alpha = _alpha((40, 60, 260, 100), (90, 30, 200, 60), size=(300, 160))
    draw = ImageDraw.Draw(alpha)
    draw.rectangle((110, 38, 180, 55), fill=100)
    draw.ellipse((80, 80 - rear_lift, 120, 120 - rear_lift), fill=255)
    draw.ellipse((190, 80, 230, 120), fill=255)
    car = Image.new("RGBA", alpha.size, RED)
    car.putalpha(alpha.filter(ImageFilter.GaussianBlur(1)))
    return car


def _composite(background="white", *, shadow=False, car=None, variant="train", seed=1):
    from huginn.vehicles import mask_synthetic

    return mask_synthetic.composite(
        random.Random(seed),
        car or _soft_car(),
        background,
        {**mask_synthetic.VARIANTS[variant], "photo": PHOTO},
        shadow=shadow,
    )


def test_the_label_is_the_alpha_the_car_was_composited_with():
    image, label, params = _composite("white")
    assert image.mode == "RGB" and label.mode == "L" and image.size == label.size
    assert params["size"] == list(image.size) and params["shadow"] is None
    # Red on white: green is 255 minus the alpha, soft edges and the window included.
    alpha = 255 - np.asarray(image)[:, :, 1].astype(int)
    assert np.abs(alpha - np.asarray(label)).max() <= 1
    original = _soft_car().getchannel("A")
    assert label.crop(params["box"]).tobytes() == original.crop(original.getbbox()).tobytes()
    assert label.getbbox() == tuple(params["box"])


@pytest.mark.parametrize("variant", ["train", "validation"])
@pytest.mark.parametrize("shadow", [False, True])
@pytest.mark.parametrize("background", BACKGROUNDS)
def test_the_car_is_where_its_label_says_on_every_background(background, shadow, variant):
    for seed in range(4):
        image, label, params = _composite(background, shadow=shadow, variant=variant, seed=seed)
        pixels, alpha = np.asarray(image), np.asarray(label)
        red = (pixels == RED).all(axis=2)
        assert red[alpha == 255].all() and not red[alpha == 0].any()
        left, top, right, bottom = params["box"]
        assert 0 < left and 0 < top and right < image.width and bottom < image.height


def test_backgrounds_are_what_their_names_say():
    def outside(background, variant):
        image, label, _ = _composite(background, variant=variant)
        return np.asarray(image)[np.asarray(label) == 0].astype(int)

    for variant in ("train", "validation"):
        assert (outside("white", variant) == 255).all()
        grey = outside("off_white", variant)
        assert grey.min() >= 200 and len(np.unique(grey, axis=0)) > 5
        yellow = outside("yellow_banner", variant)
        canvas = (yellow[:, 0] > 200) & (yellow[:, 1] > 150) & (yellow[:, 2] < 110)
        assert 0.7 < canvas.mean() < 1  # the rest is the badge
        tones, counts = np.unique(outside("checkerboard", variant), axis=0, return_counts=True)
        assert len(tones) == 2 and counts.min() > 0.4 * counts.sum() and tones.min() >= 180


@pytest.mark.parametrize("grey", [12, 128, 235])
def test_a_studio_is_smooth_and_sometimes_as_bright_as_the_car(grey):
    car = _soft_car()
    alpha = car.getchannel("A")
    car.paste((grey,) * 3, (0, 0, *car.size))
    car.putalpha(alpha)
    walls = []
    for seed in range(30):
        image, label, params = _composite("studio", car=car, seed=seed)
        drawn, pixels = params["background"], np.asarray(image).astype(int)
        empty = np.asarray(label) == 0
        walls.append(drawn["wall"])
        assert drawn["like_car"] == (abs(drawn["wall"] - grey) < 1)
        steps = np.abs(np.diff(pixels, axis=0)).max(axis=2)[empty[1:] & empty[:-1]]
        assert steps.max() <= 12  # a soft horizon, no hard line
        assert np.ptp(pixels[empty].mean(axis=1)) > 1  # but not one flat tone
    assert 4 <= sum(abs(wall - grey) < 1 for wall in walls) <= 18
    assert min(walls) < 45 and max(walls) > 160


def _light_car(low=150, high=230) -> Image.Image:
    """``_soft_car`` in light grey, brighter from left to right, with a dark sill."""
    car = _soft_car()
    pixels = np.asarray(car).copy()
    pixels[:, :, :3] = np.linspace(low, high, car.width)[None, :, None]
    pixels[92:, :, :3] = 30
    return Image.fromarray(pixels)


def _near_white(car, label) -> float:
    pixels, alpha = np.asarray(car), np.asarray(label)
    return float((pixels[alpha >= 250][:, :3].min(axis=1) >= 240).mean())


@pytest.mark.parametrize("share", [0.2, 0.35])
def test_a_brightened_car_has_near_white_panels_and_keeps_its_shading(share):
    from huginn.vehicles import mask_synthetic

    car = _light_car()
    bright, gain = mask_synthetic.brighten(car, share)
    before, after = (np.asarray(i).astype(int) for i in (car, bright))
    assert (after[:, :, 3] == before[:, :, 3]).all()  # the label
    assert _near_white(car, car.getchannel("A")) == 0
    assert _near_white(bright, car.getchannel("A")) == pytest.approx(share, abs=0.02)
    assert 1 < gain < 1.4 and (after >= before).all()
    row = after[80, 45:255, 0]
    assert (np.diff(row) >= 0).all() and 240 < row.max() < 255  # squeezed, not burnt out
    assert after[95, 150, 0] == round(30 * gain)  # the sill stays dark


def test_brightening_never_darkens_a_car_that_is_white_already():
    from huginn.vehicles import mask_synthetic

    car = _light_car(238, 255)
    bright, gain = mask_synthetic.brighten(car, 0.2)
    assert gain == 1 and bright.tobytes() == car.tobytes()


def test_only_light_cars_are_brightened():
    from huginn.vehicles import mask_synthetic

    def light(low, high):
        return mask_synthetic.is_light(_light_car(low, high))

    assert light(150, 230) and light(238, 255) and light(175, 176)
    assert not light(165, 166) and not light(30, 60)
    assert not mask_synthetic.is_light(_soft_car())  # red: one bright channel isn't enough
    glass = _light_car()
    glass.putalpha(glass.getchannel("A").point(lambda value: min(value, 200)))
    assert not mask_synthetic.is_light(glass)  # no solid body


@pytest.mark.parametrize("variant", ["train", "validation"])
@pytest.mark.parametrize("background", BRIGHT)
def test_a_brightened_car_keeps_its_exact_label_on_every_background(background, variant):
    shares, original = [], _light_car().getchannel("A")
    for seed in range(8):
        options = {"car": _light_car(), "variant": variant, "seed": seed}
        image, label, params = _composite(background, **options)
        shadowed, same, _ = _composite(background, shadow=True, **options)
        assert label.crop(params["box"]).tobytes() == original.crop(original.getbbox()).tobytes()
        assert same.tobytes() == label.tobytes() and shadowed.tobytes() != image.tobytes()
        share, gain = params["bright"]["share"], params["bright"]["gain"]
        assert 0.2 <= share <= 0.35 and gain > 1
        assert _near_white(image, label) == pytest.approx(share, abs=0.02)
        shares.append(share)
        outside = np.asarray(image)[np.asarray(label) == 0]
        if background == "bright_white":
            assert (outside == 255).all()
        elif background == "bright_off_white":
            assert outside.min() >= 200 and len(np.unique(outside, axis=0)) > 5
        else:
            assert params["background"]["like_car"]
    assert np.ptp(shares) > 0.05
    assert "bright" not in _composite("white")[2]


def test_a_photo_is_cropped_to_fit_and_keeps_its_horizon():
    from huginn.vehicles import mask_synthetic

    photo = np.zeros((300, 400, 3), np.uint8)
    photo[:150] = (0, 0, 255)  # sky down to the middle
    photo[150:, :, 1] = np.linspace(0, 255, 400).astype(np.uint8)
    lefts = []
    for seed in range(5):
        for size in ((300, 150), (100, 150)):
            variant = {"photo": Image.fromarray(photo)}
            image, _ = mask_synthetic._photo(random.Random(seed), size, variant, None)
            pixels = np.asarray(image)
            assert image.size == size
            assert (pixels[:73, :, 2] > 250).all() and (pixels[77:, :, 2] < 5).all()
        lefts.append(int(pixels[-1, 0, 1]))
    assert np.ptp(lefts) > 50  # another part of the photo each time


@pytest.mark.parametrize("background", BACKGROUNDS)
@pytest.mark.parametrize("rear_lift", [0, 15])
def test_a_shadow_darkens_the_ground_but_never_the_label(background, rear_lift):
    car = _soft_car(rear_lift)
    plain, label, _ = _composite(background, car=car)
    image, same, params = _composite(background, car=car, shadow=True)
    assert same.tobytes() == label.tobytes() and params["shadow"]
    before, after = (np.asarray(i).astype(int) for i in (plain, image))
    alpha = np.asarray(label)
    changed = (before != after).any(axis=2)
    assert changed.any() and not changed[alpha == 255].any()
    assert (after <= before).all()

    left, top, _, bottom = params["box"]
    offset = left - car.getchannel("A").getbbox()[0]
    for tyre in (100, 210):  # solid black right below both tyres, then fading outwards
        column = offset + tyre
        ground = int(np.flatnonzero(alpha[:, column] >= 128).max()) + 1
        assert after[ground, column, 1:].max() <= 5  # red is still the tyre's soft edge
    below = after[bottom:, offset + 210].max(axis=1) / before[bottom:, offset + 210].max(axis=1)
    assert (np.diff(below) >= -0.02).all() and below[-1] > below[0] + 0.3
    assert not changed[: top + (bottom - top) // 2].any()  # nothing beside the upper half
    overhang = int(np.flatnonzero(alpha[:, left + 3]).max()) + 2
    bumper = overhang, left + 3
    assert after[bumper].max() > 0.4 * before[bumper].max()  # no black wedge up to it


def test_validation_uses_held_out_variants():
    from huginn.vehicles.mask_synthetic import VARIANTS

    assert VARIANTS["train"].keys() == VARIANTS["validation"].keys()
    for key, values in VARIANTS["train"].items():
        assert len(set(values)) == len(values) > 1
        assert not set(values) & set(VARIANTS["validation"][key])


@pytest.fixture
def mask_dataset(tmp_path):
    """A frozen dataset: three real alphas in train, two in validation, and teacher labels.
    One car in each split is light grey."""
    items = {}
    for index, roof in enumerate((0, 20, 40, 60)):
        car = _car((210, 210, 210) if index in (2, 3) else (180, 20 * index, 20), roof=roof)
        items[f"cutout-{index}.png"] = (car, car.getchannel("A"), index == 3)
    tall = _car((9, 120, 60), size=(300, 200))
    items["cutout-4.png"] = (tall, tall.getchannel("A"), True)
    items["shadow.png"] = (_car((1, 90, 1), shadow=True), _car().getchannel("A"), False)
    for seed in range(3, 20):
        mask = _alpha((20 + seed, 30, 200 + seed, 60 + 5 * seed), size=(300, 160))
        items[f"pattern-{seed}.png"] = (_pattern(seed), mask, False)
    run, sha = _publish_teacher_run(tmp_path, items)
    _add_exclusions(run, sha["pattern-5.png"], {"0" * 64: []}, tmp_path)
    dataset, examples, _, _ = _freeze(_checked_batch(run, tmp_path), tmp_path)
    real = {
        split: {
            row["sha256"]
            for row in examples
            if row["label_source"] == "real_alpha" and row["split"] == split
        }
        for split in ("train", "validation")
    }
    assert {sha["cutout-3.png"], sha["cutout-4.png"]} <= real["validation"] and real["train"]
    return dataset, real


HUMAN = {"checked_by": "Felix", "checked_at": "2026-12-28T10:00:00+00:00"}


def _photo_backgrounds(directory: Path, rejected=("train-3",)) -> Path:
    """Published photo views: four small ones per split; the rejected ones show a vehicle."""
    if directory.exists():
        return directory
    (directory / "images").mkdir(parents=True)
    views = []
    for split in ("train", "validation"):
        for index in range(4):
            name = f"{split}-{index}.jpg"
            colour = (10 * index, 60 * index, 200 if split == "train" else 90)
            Image.new("RGB", (64, 48), colour).save(directory / "images" / name, quality=95)
            row = {"name": name, "place": name[:-4], "series": f"{split}-{index // 2}"}
            row |= {"split": split, "image_sha256": _sha(directory / "images" / name)}
            views.append(row)
    _write_json(directory / "views.json", views)
    manifest = {"kind": "mask-backgrounds", "backgrounds_id": "photos-id"}
    manifest["file_sha256"] = {"views.json": _sha(directory / "views.json")}
    _write_json(directory / "manifest.json", manifest)
    with (directory / "review.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, ("name", "status", *HUMAN))
        writer.writeheader()
        for row in views:
            status = "rejected" if row["place"] in rejected else "accepted"
            writer.writerow({"name": row["name"], "status": status, **HUMAN})
    return directory


def _synthesize(dataset, tmp_path, **kwargs):
    from huginn.vehicles import mask_synthetic

    kwargs = {"backgrounds": _photo_backgrounds(tmp_path / "photos"), **kwargs}
    options = {"per_background": 6, "validation_per_background": 4, **kwargs}
    options = {"output_root": tmp_path / "synthetic", **options}
    synthetic = mask_synthetic.synthesize(dataset, **options)
    items = json.loads((synthetic / "items.json").read_text())
    return synthetic, items, json.loads((synthetic / "manifest.json").read_text())


def _is_light_source(dataset, sha) -> bool:
    from huginn.vehicles.background import decode_full
    from huginn.vehicles.mask_data import load_mask_dataset

    data = load_mask_dataset(dataset)
    row = next(row for row in data.examples if row["sha256"] == sha)
    pixels = np.asarray(decode_full(data.image(row)).convert("RGBA"))
    return bool((pixels[pixels[:, :, 3] == 255][:, :3] == 210).all())


def test_composites_use_only_their_splits_real_alphas(mask_dataset, tmp_path):
    dataset, real = mask_dataset
    synthetic, items, manifest = _synthesize(dataset, tmp_path)
    assert len(items) == 9 * 6 + 9 * 4 and len({item["id"] for item in items}) == len(items)
    for split, count in (("train", 6), ("validation", 4)):
        light = {sha for sha in real[split] if _is_light_source(dataset, sha)}
        assert len(light) == 1 and manifest["bright"]["sources"][split] == 1
        for name in (*BACKGROUNDS, *BRIGHT):
            part = [i for i in items if (i["split"], i["background"]) == (split, name)]
            assert len(part) == count
            # All of the split's cutouts and no other; brightened ones are all the light ones.
            assert {i["source"] for i in part} == (light if name in BRIGHT else real[split])
            assert all(("bright" in i["params"]) == (name in BRIGHT) for i in part)
            assert sum(item["params"]["shadow"] is not None for item in part) == count // 2
    assert not real["train"] & real["validation"]

    for item in items:  # each split draws from its own variants
        allowed = manifest["variants"][item["split"]]
        drawn, shadow = item["params"]["background"], item["params"]["shadow"]
        choices = {"colour": "yellows", "text": "texts", "cell": "cells", "tint": "tints"}
        for key, choice in choices.items():
            assert key not in drawn or drawn[key] in allowed[choice]
        assert shadow is None or shadow["fade"] in allowed["fades"]
        for kind in ("image", "label"):
            assert _sha(synthetic / item[kind]) == item[f"{kind}_sha256"]
        with Image.open(synthetic / item["image"]) as image:
            with Image.open(synthetic / item["label"]) as label:
                assert image.size == label.size == tuple(item["params"]["size"])
                assert (image.mode, label.mode) == ("RGB", "L")
                with Image.open(dataset / "masks" / f"{item['source']}.png") as mask:
                    expected = mask.crop(mask.getbbox()).tobytes()
                assert label.crop(item["params"]["box"]).tobytes() == expected

    assert manifest["kind"] == "mask-synthetic" and manifest["synthetic_id"] == synthetic.name
    assert manifest["dataset_manifest_sha256"] == _sha(dataset / "manifest.json")
    assert manifest["file_sha256"] == {"items.json": _sha(synthetic / "items.json")}
    assert manifest["counts"]["train"]["white"] == {"images": 6, "shadow": 3}
    assert manifest["sources"] == {split: len(names) for split, names in real.items()}
    sheets = {
        str(p.relative_to(synthetic / "sheets")) for p in (synthetic / "sheets").rglob("*.jpg")
    }
    assert sheets == {f"{s}/{b}/001.jpg" for s in real for b in (*BACKGROUNDS, *BRIGHT)}


def test_brightened_composites_need_a_light_car_in_each_split(mask_dataset, tmp_path, monkeypatch):
    from huginn.vehicles import mask_synthetic

    monkeypatch.setattr(mask_synthetic, "MAX_GAIN", 1.1)  # the light cars need 1.15
    with pytest.raises(ValueError, match="no light car in train"):
        _synthesize(mask_dataset[0], tmp_path)
    assert not list((tmp_path / "synthetic").glob("*"))


def test_photos_never_cross_splits_and_rejected_ones_are_never_used(mask_dataset, tmp_path):
    synthetic, items, manifest = _synthesize(mask_dataset[0], tmp_path)
    used = {split: [] for split in ("train", "validation")}
    for item in items:
        if item["background"] == "photo":
            drawn = item["params"]["background"]
            used[item["split"]].append(drawn["name"])
            assert drawn["series"].startswith(item["split"])
    # All accepted photos of the split are used before one is used again.
    assert set(used["train"][:3]) == {f"train-{index}.jpg" for index in range(3)}
    assert len(used["train"]) == 6 and "train-3.jpg" not in used["train"]
    assert set(used["validation"]) == {f"validation-{index}.jpg" for index in range(4)}
    photos = tmp_path / "photos"
    assert manifest["photos"] == {"train": 3, "validation": 4}
    assert manifest["backgrounds"] == str(photos)
    assert manifest["backgrounds_id"] == "photos-id"
    assert manifest["backgrounds_manifest_sha256"] == _sha(photos / "manifest.json")
    assert manifest["backgrounds_review_sha256"] == _sha(photos / "review.csv")


def test_half_of_the_studio_photo_and_brightened_composites_are_jpegs_with_exact_labels(
    mask_dataset, tmp_path
):
    from huginn.vehicles.usability_data import jpeg_quality

    options = {"per_background": 8, "validation_per_background": 4}
    synthetic, items, _ = _synthesize(mask_dataset[0], tmp_path, **options)
    kinds = {}
    for item in items:
        with Image.open(synthetic / item["image"]) as image:
            stored, quality = image.format, jpeg_quality(image)
        with Image.open(synthetic / item["label"]) as label:
            assert label.format == "PNG" and label.size == image.size
        if item["background"] not in ("studio", "photo", *BRIGHT):
            assert stored == "PNG" and "jpeg_quality" not in item
            continue
        assert item["jpeg_quality"] == quality and (quality is None or 70 <= quality <= 95)
        assert item["image"].endswith(".jpg" if stored == "JPEG" else ".png")
        key = item["split"], item["background"]
        kinds.setdefault(key, []).append((stored, item["params"]["shadow"] is not None))
    assert len(kinds) == 10
    for (split, _), found in kinds.items():  # with and without a shadow, in both formats
        each = 2 if split == "train" else 1
        assert Counter(found) == {(f, s): each for f in ("PNG", "JPEG") for s in (False, True)}


def test_changed_or_unchecked_photos_are_refused(mask_dataset, tmp_path):
    dataset, photos = mask_dataset[0], _photo_backgrounds(tmp_path / "photos")
    out = tmp_path / "synthetic"
    review = photos / "review.csv"
    text = review.read_text()

    def refused(path, content, message):
        original = path.read_bytes()
        path.write_bytes(content)
        with pytest.raises(ValueError, match=message):
            _synthesize(dataset, tmp_path)
        path.write_bytes(original)

    refused(review, text.replace("Felix", "", 1).encode(), "not checked")
    refused(review, text.replace("+00:00", "+01:00", 1).encode(), "UTC")
    refused(review, text.replace("accepted", "", 1).encode(), "unknown status")
    refused(review, text.replace("train-0", "train-9", 1).encode(), "names")
    refused(review, "\n".join(text.splitlines()[:-1]).encode(), "names")
    refused(review, text.replace("status", "state", 1).encode(), "must have the columns")
    none = "\n".join(
        line.replace("accepted", "rejected") if line.startswith("validation") else line
        for line in text.splitlines()
    )
    refused(review, none.encode(), "no accepted photo in validation")
    refused(photos / "views.json", b"[]", "checksum mismatch")
    refused(photos / "manifest.json", b'{"kind": "mask-dataset"}', "not mask backgrounds")
    refused(photos / "images/train-1.jpg", b"changed", "checksum mismatch")
    with pytest.raises(ValueError, match="overlap"):
        _synthesize(dataset, tmp_path, output_root=photos / "synthetic")
    assert not list(out.glob("*"))
    _synthesize(dataset, tmp_path)


def test_the_same_seed_gives_the_same_bytes(mask_dataset, tmp_path):
    dataset, _ = mask_dataset
    before = _tree(dataset)
    first, second, other = (_synthesize(dataset, tmp_path, seed=seed)[0] for seed in (1, 1, 2))
    trees = [_tree(path) for path in (first, second, other)]
    for tree in trees:
        del tree["manifest.json"]  # its own id and time
    assert trees[0] == trees[1] != trees[2]
    assert _tree(dataset) == before


def test_more_composites_keep_the_first_ones(mask_dataset, tmp_path):
    few = _synthesize(mask_dataset[0], tmp_path, per_background=2)[1]
    many = _synthesize(mask_dataset[0], tmp_path, per_background=7)[1]
    assert {i["id"]: i for i in few}.items() <= {i["id"]: i for i in many}.items()


def test_composites_from_unusable_inputs_are_refused(mask_dataset, tmp_path):
    dataset, real = mask_dataset
    with pytest.raises(ValueError, match="positive"):
        _synthesize(dataset, tmp_path, validation_per_background=0)
    with pytest.raises(ValueError, match="overlap"):
        _synthesize(dataset, tmp_path, output_root=dataset / "synthetic")
    mask = dataset / "masks" / f"{min(real['train'])}.png"
    original = mask.read_bytes()
    mask.write_bytes(_bytes(Image.new("L", (300, 160), 255)))
    with pytest.raises(ValueError, match="checksum mismatch"):
        _synthesize(dataset, tmp_path)
    mask.write_bytes(original)

    examples, manifest = dataset / "examples.json", dataset / "manifest.json"
    rows, stored = json.loads(examples.read_text()), json.loads(manifest.read_text())
    _write_json(examples, [row for row in rows if row["sha256"] not in real["validation"]])
    with pytest.raises(ValueError, match="checksum mismatch"):
        _synthesize(dataset, tmp_path)
    checksums = {**stored["file_sha256"], "examples.json": _sha(examples)}
    _write_json(manifest, {**stored, "file_sha256": checksums})
    with pytest.raises(ValueError, match="no real alpha in validation"):
        _synthesize(dataset, tmp_path)
    _write_json(manifest, {**stored, "kind": "mask-review-batch"})
    with pytest.raises(ValueError, match="not a mask dataset"):
        _synthesize(dataset, tmp_path)
    changed = {"file_sha256": checksums, "snapshot_manifest_sha256": "0" * 64}
    _write_json(manifest, {**stored, **changed})
    with pytest.raises(ValueError, match="checksum mismatch: .*/sources/"):
        _synthesize(dataset, tmp_path)
    assert not list((tmp_path / "synthetic").glob("*"))


def test_a_failed_synthesis_publishes_nothing(mask_dataset, tmp_path, monkeypatch):
    from huginn.vehicles import mask_synthetic

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(mask_synthetic, "_publish", fail)
    with pytest.raises(OSError, match="disk full"):
        _synthesize(mask_dataset[0], tmp_path)
    assert list((tmp_path / "synthetic").iterdir()) == []


def test_synthesize_command_reports_the_composites(mask_dataset, tmp_path, capsys):
    from huginn.cli import main

    root = tmp_path / "synthetic"
    command = ["vehicles", "mask", "synthesize", str(mask_dataset[0]), "--output-root", str(root)]
    command += ["--backgrounds", str(_photo_backgrounds(tmp_path / "photos"))]
    assert main([*command, "--per-background", "3", "--validation-per-background", "2"]) == 0
    (synthetic,) = root.iterdir()
    out = capsys.readouterr().out
    assert str(synthetic) in out and "sheets" in out
    assert "train: 27 composites, 9 with a shadow" in out
    assert "validation: 18 composites, 9 with a shadow" in out
    assert main([*command, "--per-background", "0"]) == 1
    assert "vehicles mask synthesize: " in capsys.readouterr().err


# --- photo backgrounds ----------------------------------------------------------------------


def _asset(category="Streets & Town/Parking/Surface Lots", *, day=0, place=None, **kwargs):
    asset = {"category": category, "categories": ["outdoor", "urban"], "authors": {"Ann": "All"}}
    return {**asset, "date_taken": day * 86400, "coords": place, **kwargs}


FIELD = "Fields & Countryside/Farmland/Crop Fields"


def _places(town=30, landscape=30) -> dict[str, dict]:
    """Places that have nothing in common, so each is its own series."""
    assets = {f"town_{chr(97 + i // 26)}{chr(97 + i % 26)}x": _asset(day=i) for i in range(town)}
    for index in range(landscape):
        name = f"field_{chr(97 + index // 26)}{chr(97 + index % 26)}x"
        assets[name] = _asset(FIELD, day=1000 + index)
    return assets


@pytest.mark.parametrize(
    ("names", "one", "other", "together"),
    [
        (("yard_01", "yard_02"), _asset(day=0), _asset(day=9), True),
        (("yard", "yard_2"), _asset(day=0), _asset(day=9), True),
        (("yard", "lane"), _asset(day=0), _asset(day=9), False),
        (("yard", "lane"), _asset(day=0), _asset(day=0.4), True),  # one walk with the camera
        (("yard", "lane"), _asset(day=0), _asset(day=0.4, authors={"Bob": "All"}), False),
        (("yard", "lane"), _asset(place=[50, 8]), _asset(day=9, place=[50.01, 8.01]), True),
        (("yard", "lane"), _asset(place=[50, 8]), _asset(day=9, place=[50.03, 8]), False),
        (("yard", "lane"), _asset(place=[0, 179.995]), _asset(day=9, place=[0, -179.995]), True),
    ],
)
def test_a_series_is_one_name_one_place_or_one_day(names, one, other, together):
    from huginn.vehicles import mask_backgrounds

    groups = mask_backgrounds.series(dict(zip(names, (one, other), strict=True)))
    assert sorted(map(len, groups)) == ([2] if together else [1, 1])


def test_a_series_also_links_places_through_a_third():
    from huginn.vehicles import mask_backgrounds

    assets = {
        "yard": _asset(day=0, place=[50, 8]),
        "lane": _asset(day=50, place=[50.01, 8]),
        "lane_2": _asset(day=90, place=[10, 10]),
        "road": _asset(day=70),
    }
    assert mask_backgrounds.series(assets) == [["lane", "lane_2", "yard"], ["road"]]


def test_places_are_half_town_half_landscape_and_never_cross_splits():
    from huginn.vehicles import mask_backgrounds

    assets = _places()
    assets |= {f"mall_{i}": _asset(day=200) for i in range(9)}  # one series of nine
    assets |= {f"dune_{i}": _asset(FIELD, day=300) for i in range(9)}
    assets["hall"] = _asset(categories=["outdoor", "indoor"], day=400)
    assets["dark"] = _asset(categories=["outdoor", "night"], day=401)
    assets["room"] = _asset(categories=["urban"], day=402)
    assets["roof"] = _asset("Streets & Town/Rooftops & Balconies/City Rooftops", day=403)
    for seed in range(8):
        places = mask_backgrounds.choose_places(assets, 48, seed)
        assert places == mask_backgrounds.choose_places(assets, 48, seed)
        counts = Counter((row["kind"], row["split"]) for row in places)
        assert counts == {
            ("town", "train"): 20,
            ("town", "validation"): 4,
            ("landscape", "train"): 20,
            ("landscape", "validation"): 4,
        }
        names = [row["place"] for row in places]
        assert len(set(names)) == 48 and not {"hall", "dark", "room", "roof"} & set(names)
        splits = {}
        for row in places:
            splits.setdefault(row["series"], set()).add(row["split"])
        assert all(len(found) == 1 for found in splits.values())
        assert sum(name.startswith("mall") for name in names) <= 4
        assert sum(name.startswith("dune") for name in names) <= 2
    assert places != mask_backgrounds.choose_places(assets, 48, 99)
    with pytest.raises(ValueError, match="of 200 suitable places"):
        mask_backgrounds.choose_places(assets, 200, 1)


def _globe(width=720) -> np.ndarray:
    """A 360° photo whose colour is the direction: red the turn / 2, green the tilt + 90."""
    turn = (np.arange(width) + 0.5) / width * 360 - 180
    tilt = 90 - (np.arange(width // 2) + 0.5) / (width // 2) * 180
    globe = np.zeros((width // 2, width, 3), np.uint8)
    globe[..., 0] = np.rint(np.abs(turn))
    globe[..., 1] = np.rint(tilt + 90)[:, None]
    globe[..., 2] = np.where(turn > 0, 200, 0)
    return globe


def test_a_view_shows_what_a_camera_would_see():
    from huginn.vehicles import mask_backgrounds

    size = (401, 301)
    shown = mask_backgrounds.view(_globe(), size, turn=60, tilt=-10, angle=50)
    assert shown.size == size and shown.mode == "RGB"
    pixels = np.asarray(shown).astype(int)
    assert np.abs(pixels[150, 200, :2] - (60, 80)).max() <= 1  # the centre
    level = np.asarray(mask_backgrounds.view(_globe(), size, turn=60, tilt=0, angle=50))
    assert np.abs(level[150, [0, 400], 0].astype(int) - (35, 85)).max() <= 1  # ± half the angle
    assert np.abs(level[150, :, 1].astype(int) - 90).max() <= 1  # a level horizon stays straight
    # The horizon is tan(10°) / tan(25°) of half the width above the centre.
    horizon = 150 - 200 * np.tan(np.radians(10)) / np.tan(np.radians(25))
    assert abs(int(np.abs(pixels[:, 200, 1] - 90).argmin()) - horizon) <= 4
    assert (np.diff(pixels[:, 200, 1]) <= 0).all()  # up is up
    assert pixels[150, 300, 0] > 60 > pixels[150, 100, 0]  # right is right


def test_a_view_across_the_seam_has_no_gap():
    from huginn.vehicles import mask_backgrounds

    shown = mask_backgrounds.view(_globe(), (301, 201), turn=180, tilt=0, angle=50)
    turn = np.asarray(shown)[100, :, 0].astype(int)
    assert abs(turn[150] - 180) <= 1 and np.abs(np.diff(turn)).max() <= 1
    assert turn[0] == pytest.approx(155, abs=1) and turn[-1] == pytest.approx(155, abs=1)


class _PolyHaven:
    """Their API and files, in memory. ``fail_after`` requests, the connection is gone."""

    def __init__(self, assets):
        self.assets, self.requests, self.fail_after = assets, [], None
        self.photo = _bytes(Image.fromarray(_globe(72)))

    def __call__(self, url):
        if self.fail_after is not None and len(self.requests) >= self.fail_after:
            raise OSError("connection lost")
        self.requests.append(url)
        if url == "https://api.polyhaven.com/assets?t=hdris":
            return json.dumps(self.assets).encode()
        name = url.rsplit("/", 1)[1]
        if url == f"https://api.polyhaven.com/files/{name}":
            md5 = hashlib.md5(self.photo).hexdigest()
            file = {"url": f"https://dl.example/{name}.jpg", "md5": md5}
            return json.dumps({"tonemapped": file}).encode()
        assert url.startswith("https://dl.example/")
        return self.photo


@pytest.fixture
def poly_haven(monkeypatch):
    from huginn.vehicles import mask_backgrounds

    monkeypatch.setattr(mask_backgrounds, "VIEW_SIZE", (64, 48))
    return _PolyHaven(_places())


def _seen_every(number):
    """A detector that sees a car in every ``number``-th view."""
    calls = []

    def detect(image):
        assert image.size == (64, 48)
        calls.append(image)
        return [{"label": "car", "score": 0.9}] if len(calls) % number == 0 else []

    return lambda: detect


def _collect(server, tmp_path, **kwargs):
    from huginn.vehicles import mask_backgrounds

    options = {"places": 12, "output_root": tmp_path / "backgrounds", "fetch": server}
    return mask_backgrounds.collect(**{"detector": _seen_every(4), **options, **kwargs})


def test_collected_views_show_no_vehicle_and_wait_for_a_person(poly_haven, tmp_path):
    from huginn.vehicles import mask_backgrounds

    batch = _collect(poly_haven, tmp_path)
    assert [path.name for path in (tmp_path / "backgrounds").iterdir()] == [batch.name]
    read = {name: json.loads((batch / f"{name}.json").read_text()) for name in ("views", "places")}
    manifest = json.loads((batch / "manifest.json").read_text())
    assert len(read["places"]) == 12 and len(read["views"]) == 36  # 48 views, every fourth dropped
    assert {row["name"]: row["image_sha256"] for row in read["views"]} == {
        path.name: _sha(path) for path in (batch / "images").iterdir()
    }
    for row in read["places"]:
        assert len(row["views"]) == 3 and len(row["dropped"]) == 1
        assert row["dropped"][0]["vehicles"] == [{"label": "car", "score": 0.9}]
        assert row["sha256"] == hashlib.sha256(poly_haven.photo).hexdigest() and row["url"]
        cameras = [view["camera"] for view in row["views"]] + [row["dropped"][0]["camera"]]
        turns = sorted(camera["turn"] for camera in cameras)
        gaps = np.diff([*turns, turns[0] + 360])
        assert gaps.min() >= 60  # as wide as the widest view, so they never overlap
        assert all(-12 <= c["tilt"] <= -3 and 40 <= c["angle"] <= 60 for c in cameras)
    assert manifest["kind"] == "mask-backgrounds" and manifest["licence"] == "CC0-1.0"
    assert manifest["counts"] == {
        "train": {"places": 10, "views": 30, "dropped": 10},
        "validation": {"places": 2, "views": 6, "dropped": 2},
    }
    assert sorted(path.name for path in (batch / "sheets").iterdir()) == ["001.jpg", "002.jpg"]
    with pytest.raises(ValueError, match="not checked"):
        mask_backgrounds.load_backgrounds(batch)

    _edit_review(batch, lambda rows: [row.update(status="accepted", **HUMAN) for row in rows])
    _edit_review(batch, lambda rows: rows[4].update(status="rejected"))
    _, accepted = mask_backgrounds.load_backgrounds(batch)
    assert accepted == read["views"][:4] + read["views"][5:]


def test_a_stopped_collection_goes_on_where_it_was(poly_haven, tmp_path):
    root, none = tmp_path / "backgrounds", _seen_every(1000)
    poly_haven.fail_after = 1 + 2 * 5 + 1  # in the middle of the sixth place
    with pytest.raises(OSError, match="connection lost"):
        _collect(poly_haven, tmp_path, detector=none)
    assert [path.name for path in root.iterdir()] == [".unfinished"]
    poly_haven.fail_after, poly_haven.assets = None, {}  # their list may change meanwhile
    first = len(poly_haven.requests)
    with pytest.raises(ValueError, match="other settings"):
        _collect(poly_haven, tmp_path, detector=none, seed=1)
    batch = _collect(poly_haven, tmp_path, detector=none)
    assert len(poly_haven.requests) - first == 2 * 7

    poly_haven.assets = _places()
    whole = _collect(poly_haven, tmp_path / "again", detector=none)
    trees = [_tree(path) for path in (batch, whole)]
    for tree in trees:
        del tree["manifest.json"]  # its own id and time
    assert trees[0] == trees[1]


def test_a_damaged_or_flat_photo_is_refused(poly_haven, tmp_path):
    def damaged(url):
        body = poly_haven(url)
        return body + b" " if url.startswith("https://dl") else body

    with pytest.raises(ValueError, match="checksum mismatch"):
        _collect(damaged, tmp_path)
    poly_haven.photo = _bytes(Image.new("RGB", (60, 40)))
    with pytest.raises(ValueError, match="not a 360° photo"):
        _collect(poly_haven, tmp_path)
    with pytest.raises(ValueError, match="at least 12 places"):
        _collect(poly_haven, tmp_path, places=5)


def test_fetch_names_us_and_tries_again(monkeypatch):
    from huginn.vehicles import mask_backgrounds

    calls, waits = [], []

    def urlopen(request, timeout):
        calls.append((request.full_url, request.get_header("User-agent")))
        if len(calls) < 3:
            raise TimeoutError("handshake")
        return io.BytesIO(b"body")

    monkeypatch.setattr(mask_backgrounds, "urlopen", urlopen)
    monkeypatch.setattr(mask_backgrounds.time, "sleep", waits.append)
    assert mask_backgrounds.fetch("https://x.example/a") == b"body"
    assert len(calls) == 3 and waits == [2, 4]
    assert calls[0][0] == "https://x.example/a" and calls[0][1].startswith("huginn")
    calls.clear()
    monkeypatch.setattr(mask_backgrounds, "TRIES", 2)
    with pytest.raises(TimeoutError):
        mask_backgrounds.fetch("https://x.example/a")


def test_backgrounds_command_reports_the_views(poly_haven, tmp_path, monkeypatch, capsys):
    from huginn.cli import main
    from huginn.vehicles import mask_backgrounds

    collect = mask_backgrounds.collect
    monkeypatch.setattr(
        mask_backgrounds,
        "collect",
        lambda **kwargs: collect(**kwargs, fetch=poly_haven, detector=_seen_every(4)),
    )
    command = ["vehicles", "mask", "backgrounds", "--output-root", str(tmp_path / "out")]
    assert main([*command, "--places", "12"]) == 0
    out = capsys.readouterr().out
    assert "12/12 " in out and '"views": 30' in out and "review.csv" in out
    assert main([*command, "--places", "3"]) == 1
    assert "vehicles mask backgrounds: " in capsys.readouterr().err


# --- training ------------------------------------------------------------------------------


@pytest.mark.parametrize("size", [(300, 160), (160, 300), (224, 224), (640, 90)])
def test_training_frames_are_the_classifiers_input_and_the_label_in_its_frame(size):
    image = _scene(size, mode="RGBA")
    label = image.getchannel("A")
    frames = model.load_frames([(_bytes(image), label)], 1)
    assert frames.images.dtype == frames.targets.dtype == torch.uint8
    x, target = frames.batch(torch.tensor([0]))
    assert torch.equal(x[0], model.classifier_input(image))
    assert target.shape == (1, 1, 224, 224) and target.dtype == torch.float32

    left, top, right, bottom = model.padding_box(size)
    outside = target[0, 0].clone()
    outside[top:bottom, left:right] = 0
    assert outside.max() == 0  # the padding is background
    logits = torch.logit(target[0, 0].clamp(1e-6, 1 - 1e-6)).numpy()
    assert background_iou(model.mask_alpha(logits, size), label) > 0.98  # and back again


def test_a_flip_mirrors_the_input_and_its_target_together():
    pairs = [(_bytes(_scene((300, 160 + i), mode="RGBA")), _alpha((9, 9, 80, 90))) for i in (0, 1)]
    pairs = [(raw, label.resize(decode_full(raw).size)) for raw, label in pairs]
    frames = model.load_frames(pairs, 2)
    x, y = frames.batch(torch.tensor([1, 0]))
    flipped_x, flipped_y = frames.batch(torch.tensor([1, 0]), torch.tensor([True, False]))
    assert torch.equal(flipped_x[0], x[0].flip(-1)) and torch.equal(flipped_x[1], x[1])
    assert torch.equal(flipped_y[0], y[0].flip(-1)) and torch.equal(flipped_y[1], y[1])
    assert not torch.equal(flipped_x[0], x[0]) and not torch.equal(flipped_y[0], y[0])
    again = frames.batch(torch.tensor([1, 0]))
    assert torch.equal(again[0], x) and torch.equal(again[1], y)  # the stored frames never change


def test_the_loss_is_bce_plus_one_minus_soft_iou_per_image():
    target = torch.tensor([[1.0, 0.0], [0.5, 0.0]]).view(1, 1, 2, 2)
    p = torch.tensor([[0.8, 0.2], [0.5, 0.1]]).view(1, 1, 2, 2)
    bce = -(np.log(0.8) + np.log(0.8) + np.log(0.5) + np.log(0.9)) / 4
    # shared 0.8 + 0.5, covered 1 + 0.2 + 0.5 + 0.1; one pixel is added to both
    expected = bce + 1 - (1.3 + 1) / (1.8 + 1)
    exact = torch.where(target > 0.6, 40.0, -40.0)
    hard = (target > 0.6).float()
    loss = model.mask_loss(torch.cat([torch.logit(p), exact]), torch.cat([target, hard]))
    assert loss.shape == (2,)
    assert loss[0].item() == pytest.approx(expected, abs=1e-6)
    assert loss[1].item() == pytest.approx(0, abs=1e-6)


def test_validation_scores_are_means_over_all_images_in_eval_mode(heads):
    encoder, head = heads
    torch.manual_seed(4)
    vehicle = model.VehicleModel(encoder, head, model.decoder("w16e")).train()
    before = copy.deepcopy(vehicle.mask.state_dict())
    pairs = [(_bytes(_pattern(i)), _alpha((5 * i, 9, 200, 90), size=(300, 160))) for i in range(35)]
    frames = model.load_frames(pairs, len(pairs))  # one full batch and a short one
    loss, mean_iou = model.validation_scores(vehicle, frames)
    assert all(torch.equal(v, before[k]) for k, v in vehicle.mask.state_dict().items())
    vehicle.eval()
    losses, ious = [], []
    with torch.inference_mode():
        for i in range(len(frames)):
            x, target = frames.batch(torch.tensor([i]))
            logits = vehicle(x, _inputs(1)[1])[2]
            losses.append(model.mask_loss(logits, target).item())
            alpha = np.rint(torch.sigmoid(logits)[0, 0].numpy() * 255)
            ious.append(background_iou(alpha, frames.targets[i, 0].numpy()))
    assert loss == pytest.approx(np.mean(losses), rel=1e-5)
    assert mean_iou == pytest.approx(np.mean(ious), abs=1e-6) and 0 < mean_iou < 1


@pytest.fixture
def training_inputs(mask_dataset, heads, tmp_path, monkeypatch):
    """A dataset, its composites and a usability run with random weights, as published."""
    dataset, real = mask_dataset
    encoder, head = heads
    orientation, usability = tmp_path / "orientation-run", tmp_path / "usability-run"
    orientation.mkdir(exist_ok=True)
    torch.save(encoder.state_dict(), orientation / "model.pt")
    _write_json(orientation / "manifest.json", {"run_id": "orientation-id"})
    monkeypatch.setattr(training, "load_run", lambda _: (copy.deepcopy(encoder), {}))
    torch.save(head.state_dict(), usability / "head.pt")
    config = {
        "architecture": {
            "channels": 512,
            "hidden": 128,
            "dropout": 0.2,
            "size_center": usability_model.SIZE_CENTER,
        },
        "outputs": list(usability_model.OUTPUTS),
        "preprocessing": training.CONFIG["preprocessing"],
        "orientation_run_path": str(orientation),
        "orientation_run_id": "orientation-id",
        "orientation_model_sha256": _sha(orientation / "model.pt"),
        "threshold": 0.7,
    }
    _write_json(usability / "config.json", config)
    stored = json.loads((usability / "manifest.json").read_text())
    stored |= {
        "run_id": "usability-id",
        "orientation_run_path": str(orientation),
        "orientation_manifest_sha256": _sha(orientation / "manifest.json"),
        "file_sha256": {name: _sha(usability / name) for name in ("head.pt", "config.json")},
    }
    _write_json(usability / "manifest.json", stored)
    manifest = json.loads((dataset / "manifest.json").read_text())
    manifest["usability_manifest_sha256"] = _sha(usability / "manifest.json")
    _write_json(dataset / "manifest.json", manifest)
    # One batch per epoch: with a small second one, the last digits differ from run to run.
    options = {"per_background": 1, "validation_per_background": 1}
    synthetic, _, _ = _synthesize(dataset, tmp_path, **options)
    return {"dataset": dataset, "synthetic": synthetic, "usability_run": usability}


def _train(inputs, tmp_path, **kwargs):
    options = {"design": "w16", "epochs": 2, "approve_checkpoint_b": True, **kwargs}
    options = {"output_root": tmp_path / "runs", "log": lambda _: None, **options}
    run = model.train_mask(**{**inputs, **options})
    history = json.loads((run / "history.json").read_text())
    return run, history, json.loads((run / "manifest.json").read_text())


def test_training_publishes_a_decoder_and_leaves_everything_else_alone(
    training_inputs, heads, tmp_path
):
    encoder, head = heads
    frozen = [copy.deepcopy(module.state_dict()) for module in heads]
    before = {name: _tree(path) for name, path in training_inputs.items()}
    run, history, manifest = _train(training_inputs, tmp_path, epochs=3)
    assert {name: _tree(path) for name, path in training_inputs.items()} == before

    files = {"decoder.pt", "history.json", "manifest.json", "sheets"}
    assert {path.name for path in run.iterdir()} == files
    sheets = [str(path.relative_to(run / "sheets")) for path in sorted(run.rglob("*.jpg"))]
    assert sheets == [f"epoch-0{epoch}/001.jpg" for epoch in (1, 2, 3)]
    assert manifest["file_sha256"] == {n: _sha(run / n) for n in ("decoder.pt", "history.json")}
    assert (manifest["kind"], manifest["status"]) == ("mask-run", "selected")
    assert (manifest["run_id"], manifest["design"]) == (run.name, "w16")
    for name in ("dataset", "synthetic", "usability_run"):
        assert manifest[name] == str(training_inputs[name])
        key = f"{name.removesuffix('_run')}_manifest_sha256"
        assert manifest[key] == _sha(training_inputs[name] / "manifest.json")
    assert manifest["orientation_run_id"] == "orientation-id"
    assert manifest["orientation_model_sha256"] == _sha(tmp_path / "orientation-run/model.pt")
    examples = json.loads((training_inputs["dataset"] / "examples.json").read_text())
    splits = [row["split"] for row in examples]
    assert manifest["counts"] == {
        "train": {"real": splits.count("train"), "composites": 9},
        "validation": {"real": splits.count("validation"), "composites": 9},
    }

    assert [entry["epoch"] for entry in history] == [1, 2, 3]
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    rates = [entry["learning_rate"] for entry in history]
    assert 2e-3 > rates[0] > rates[1] > rates[2] == pytest.approx(0, abs=1e-9)
    assert manifest["steps"] == sum(entry["steps"] for entry in history) > 0
    assert (manifest["epochs"], manifest["stopped"]) == ({"planned": 3, "done": 3}, None)
    assert all(0 <= entry[key] <= 1 for entry in history for key in ("iou", "composite_iou"))
    best = min(history, key=lambda entry: entry["validation_loss"])
    assert manifest["selected_epoch"] == best["epoch"]
    assert manifest["selected_validation_loss"] == best["validation_loss"]

    stored, vehicle, threshold = model.load_mask_run(run)
    assert stored == manifest and threshold == 0.7
    for module, state in zip((vehicle.encoder, vehicle.usability), frozen, strict=True):
        assert all(torch.equal(value, state[key]) for key, value in module.state_dict().items())
    x, size = _inputs()
    with torch.inference_mode():
        orientation, usability, _ = vehicle(x, size)
        assert torch.equal(orientation, encoder(x))
        assert torch.equal(usability, usability_model.UsabilityModel(encoder, head)(x, size)[1])


def test_the_earliest_best_epoch_on_real_validation_images_is_kept(
    training_inputs, tmp_path, monkeypatch
):
    states, losses = [], []

    def scores(vehicle, frames):
        """Real images first in every epoch, then composites, whose loss must not count."""
        if len(losses) % 2 == 0:
            states.append(copy.deepcopy(vehicle.mask.state_dict()))
        losses.append([0.5, 0.1, 0.3, 0.9, 0.3, 0.8, 0.4, 0.05][len(losses)])
        return losses[-1], 0.9

    monkeypatch.setattr(model, "validation_scores", scores)
    run, history, manifest = _train(training_inputs, tmp_path, epochs=4)
    assert [entry["validation_loss"] for entry in history] == [0.5, 0.3, 0.3, 0.4]
    assert [entry["composite_loss"] for entry in history] == [0.1, 0.9, 0.8, 0.05]
    assert manifest["selected_epoch"] == 2 and manifest["selected_validation_loss"] == 0.3
    kept = torch.load(run / "decoder.pt", weights_only=True)
    assert all(torch.equal(value, kept[key]) for key, value in states[1].items())
    assert not all(torch.equal(value, kept[key]) for key, value in states[2].items())
    # Only training batches ever touch the decoder's batch norm, not the frozen-part check.
    seen = sum(entry["steps"] for entry in history[:2])
    assert kept["smooth.1.num_batches_tracked"] == seen


def test_about_half_of_the_training_images_are_mirrored_and_no_validation_image(heads, monkeypatch):
    encoder, head = heads
    vehicle = model.VehicleModel(encoder, head, model.decoder("w16"))
    pairs = [(_bytes(_pattern(i)), _alpha((9, 9, 90, 90), size=(300, 160))) for i in range(40)]
    train, validation = model.load_frames(pairs, 40), model.load_frames(pairs[:3], 3)
    flips, batch = {len(train): [], len(validation): []}, model.Frames.batch

    def spy(frames, index, flip=None):
        flips[len(frames)].extend([None] * len(index) if flip is None else flip.tolist())
        return batch(frames, index, flip)

    monkeypatch.setattr(model.Frames, "batch", spy)
    model.fit_decoder(vehicle, train, (validation, validation), 2, after_epoch=lambda _: None)
    assert len(flips[40]) == 40 and 10 < sum(flips[40]) < 30
    assert set(flips[3]) == {None}


def test_the_same_seed_trains_the_same_decoder(training_inputs, tmp_path):
    first, second = (_train(training_inputs, tmp_path) for _ in range(2))
    assert first[1] == second[1] and first[0] != second[0]
    states = [torch.load(run / "decoder.pt", weights_only=True) for run in (first[0], second[0])]
    assert all(torch.equal(value, states[1][key]) for key, value in states[0].items())


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_the_gpu_trains_the_same_decoder_but_for_rounding(training_inputs, tmp_path):
    from huginn.cli import main

    cpu, history, manifest = _train(training_inputs, tmp_path)
    command = ["vehicles", "mask", "train", str(training_inputs["dataset"]), "--design", "w16"]
    command += ["--synthetic", str(training_inputs["synthetic"]), "--epochs", "2"]
    command += ["--usability-run", str(training_inputs["usability_run"])]
    command += ["--output-root", str(tmp_path / "gpu"), "--approve-checkpoint-b"]
    assert main([*command, "--device", "mps"]) == 0
    (gpu,) = (tmp_path / "gpu").glob("2*")
    stored = json.loads((gpu / "manifest.json").read_text())
    assert manifest["settings"] == model.SETTINGS | {"device": "cpu"}
    assert stored["settings"] == model.SETTINGS | {"device": "mps"}
    for ours, theirs in zip(history, json.loads((gpu / "history.json").read_text()), strict=True):
        assert ours == pytest.approx(theirs, rel=1e-2)
    states = [model.load_mask_run(run)[1].mask.state_dict() for run in (cpu, gpu)]
    assert all(value.device.type == "cpu" for value in states[1].values())
    for key, value in states[0].items():
        assert torch.allclose(value.float(), states[1][key].float(), atol=1e-2), key


def _stop_after(checks: int):
    """Asks to stop at the check after ``checks`` others; there is one per batch."""
    left = [checks]

    def should_stop():
        left[0] -= 1
        return "signal" if left[0] < 0 else None

    return should_stop


def test_a_stopped_training_publishes_its_best_epoch_so_far(training_inputs, tmp_path):
    _, whole, planned = _train(training_inputs, tmp_path, epochs=4)
    batches = whole[0]["steps"]
    # Stopped at the start of epoch 3: the two finished epochs are those of the whole run.
    run, history, manifest = _train(
        training_inputs, tmp_path, epochs=4, should_stop=_stop_after(2 * batches)
    )
    assert history == whole[:2]
    assert (manifest["epochs"], manifest["stopped"]) == ({"planned": 4, "done": 2}, "signal")
    assert manifest["steps"] == 2 * batches and planned["steps"] == 4 * batches
    best = min(history, key=lambda entry: entry["validation_loss"])
    assert manifest["selected_epoch"] == best["epoch"]
    assert model.load_mask_run(run)[0] == manifest

    with pytest.raises(ValueError, match="before the first epoch"):
        _train(training_inputs, tmp_path, epochs=4, should_stop=_stop_after(0))
    assert not list((tmp_path / "runs/.unfinished").iterdir())


def test_the_best_decoder_is_on_disk_after_every_epoch(training_inputs, tmp_path, monkeypatch):
    values, epochs, saved = iter([0.5, 0.1, 0.3, 0.1, 0.4, 0.1]), [], []
    monkeypatch.setattr(model, "validation_scores", lambda *_: (next(values), 0.9))

    def log(line):
        if not line.startswith("{"):
            return
        (work,) = (tmp_path / "runs/.unfinished").iterdir()
        epochs.append(json.loads(line))
        saved.append(_sha(work / "decoder.pt"))
        assert len(json.loads((work / "history.json").read_text())) == len(epochs)
        assert (work / f"sheets/epoch-0{len(epochs)}/001.jpg").is_file()
        if len(epochs) == 3:
            raise OSError("the power is gone")

    with pytest.raises(OSError, match="the power is gone"):
        _train(training_inputs, tmp_path, epochs=4, log=log)
    assert [entry["best_epoch"] for entry in epochs] == [1, 2, 2]
    assert saved[0] != saved[1] == saved[2]
    (work,) = (tmp_path / "runs/.unfinished").iterdir()
    assert _sha(work / "decoder.pt") == saved[1]  # what a crash leaves behind
    with pytest.raises(FileNotFoundError):
        model.load_mask_run(work)  # not a run: the frozen parts were never checked


def test_every_epochs_sheet_shows_the_same_validation_images(
    training_inputs, tmp_path, monkeypatch
):
    shown = []
    monkeypatch.setattr(model, "write_sheets", lambda items, directory: shown.append(items))
    _train(training_inputs, tmp_path, epochs=2)
    names = [[text.split()[1] for text, _, _ in items] for items in shown]
    assert len(names) == 2 and names[0] == names[1]
    examples = json.loads((training_inputs["dataset"] / "examples.json").read_text())
    items = json.loads((training_inputs["synthetic"] / "items.json").read_text())
    real = {
        row["name"]
        for row in examples
        # an image that is already cut out would look right with any mask
        if row["split"] == "validation" and row["label_source"] != "real_alpha"
    }
    assert real
    composites = {item["id"] for item in items if item["split"] == "validation"}
    assert len(set(names[0]) & real) == min(5, len(real))
    assert len(set(names[0]) & composites) == 3
    assert set(names[0]) <= real | composites
    for _, image, alpha in shown[0]:
        assert image.size == alpha.size  # at the source size, as people will see it


@pytest.mark.parametrize("part", ["encoder", "usability"])
def test_a_changed_frozen_part_fails_the_run(training_inputs, tmp_path, monkeypatch, part):
    fit = model.fit_decoder

    def touch(vehicle, *args, **kwargs):
        result = fit(vehicle, *args, **kwargs)
        next(iter(getattr(vehicle, part).state_dict().values())).view(-1)[0] += 1e-6
        return result

    monkeypatch.setattr(model, "fit_decoder", touch)
    with pytest.raises(ValueError, match="frozen part changed"):
        _train(training_inputs, tmp_path, epochs=1)
    assert not [path for path in (tmp_path / "runs").rglob("*") if path.name != ".unfinished"]


def test_a_smoke_run_makes_two_updates_and_can_never_be_used(training_inputs, tmp_path):
    run, history, manifest = _train(training_inputs, tmp_path, smoke_steps=2)
    assert manifest["status"] == "smoke" and manifest["steps"] == 2
    assert manifest["selected_epoch"] is None and manifest["selected_validation_loss"] is None
    assert manifest["counts"]["validation"] == {"real": 0, "composites": 0}
    assert all(entry["validation_loss"] is None for entry in history)
    with pytest.raises(ValueError, match="smoke run"):
        model.load_mask_run(run)
    with pytest.raises(ValueError, match="exactly 2 steps"):
        _train(training_inputs, tmp_path, smoke_steps=3)


def test_training_refuses_unapproved_or_mismatched_inputs(training_inputs, tmp_path):
    inputs = training_inputs
    for change, message in (
        ({"approve_checkpoint_b": False}, "--approve-checkpoint-b"),
        ({"design": "w48"}, "unknown mask design"),
        ({"epochs": 0}, "epochs"),
        ({"output_root": inputs["dataset"] / "runs"}, "overlap"),
        ({"synthetic": inputs["dataset"]}, "not mask composites"),
    ):
        with pytest.raises(ValueError, match=message):
            _train(inputs, tmp_path, **change)

    def refused(path, change, message):
        original = path.read_bytes()
        path.write_bytes(change(original))
        with pytest.raises(ValueError, match=message):
            _train(inputs, tmp_path, epochs=1)
        path.write_bytes(original)

    def edited(**values):
        return lambda raw: json.dumps({**json.loads(raw), **values}).encode()

    synthetic, usability = inputs["synthetic"], inputs["usability_run"]
    refused(synthetic / "manifest.json", edited(dataset_manifest_sha256="0"), "another dataset")
    refused(synthetic / "items.json", lambda raw: raw + b" ", "checksum mismatch")
    for kind in ("images", "labels"):
        file = min((synthetic / kind).glob("train-*"))
        refused(file, lambda raw: _bytes(Image.new("RGB", (9, 9))), "checksum mismatch")
    refused(usability / "manifest.json", edited(run_id="other"), "another usability run")
    assert not list((tmp_path / "runs").glob("*"))


def test_a_changed_run_is_refused(training_inputs, tmp_path):
    run, _, manifest = _train(training_inputs, tmp_path, epochs=1)
    decoder = (run / "decoder.pt").read_bytes()
    (run / "decoder.pt").write_bytes(decoder + b" ")
    with pytest.raises(ValueError, match="checksum mismatch"):
        model.load_mask_run(run)
    (run / "decoder.pt").write_bytes(decoder)
    _write_json(run / "manifest.json", {**manifest, "usability_manifest_sha256": "0" * 64})
    with pytest.raises(ValueError, match="checksum mismatch"):
        model.load_mask_run(run)
    with pytest.raises(ValueError, match="not a mask run"):
        model.load_mask_run(training_inputs["usability_run"])


def test_train_command_needs_the_approval_and_reports_the_epoch(training_inputs, tmp_path, capsys):
    from huginn.cli import main

    root = tmp_path / "runs"
    command = ["vehicles", "mask", "train", str(training_inputs["dataset"])]
    command += ["--synthetic", str(training_inputs["synthetic"]), "--output-root", str(root)]
    command += ["--usability-run", str(training_inputs["usability_run"]), "--design", "w16"]
    assert main(command) == 1
    assert "--approve-checkpoint-b" in capsys.readouterr().err and not root.exists()
    assert main([*command, "--approve-checkpoint-b", "--epochs", "1"]) == 0
    out = capsys.readouterr().out
    (run,) = root.glob("2*")
    assert str(run) in out and "selected epoch 1 of 1" in out and '"train_loss"' in out
    assert main([*command, "--approve-checkpoint-b", "--smoke-steps", "2"]) == 0
    assert "smoke run" in capsys.readouterr().out


def test_train_command_reports_a_stopped_run(training_inputs, tmp_path, capsys, monkeypatch):
    from huginn import cli

    asked = []

    class Stop(cli._SessionStop):
        def __call__(self):
            asked.append(self.what)
            return "signal" if len(asked) > 1 else None

    monkeypatch.setattr(cli, "_SessionStop", Stop)
    command = ["vehicles", "mask", "train", str(training_inputs["dataset"])]
    command += ["--synthetic", str(training_inputs["synthetic"]), "--design", "w16"]
    command += ["--usability-run", str(training_inputs["usability_run"]), "--approve-checkpoint-b"]
    assert cli.main([*command, "--epochs", "3", "--output-root", str(tmp_path / "runs")]) == 0
    assert "selected epoch 1 of 1 (stopped, 3 were planned)" in capsys.readouterr().out
    assert asked == ["batch", "batch"]


# --- exports and runtimes ---------------------------------------------------------------


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """A random-weight model with the edge path (every op type) and a shared export cache."""
    torch.manual_seed(0)
    vehicle = model.VehicleModel(
        resnet18(weights=None, num_classes=2),
        usability_model.UsabilityHead(),
        model.decoder("w16e"),
    )
    return vehicle.eval(), tmp_path_factory.mktemp("exports")


def _parity_inputs():
    generator = np.random.default_rng(4)
    return [
        (generator.normal(size=(1, 3, 224, 224)).astype(np.float32), np.array([size], np.int64))
        for size in ((300, 200), (96, 640))
    ]


@pytest.mark.parametrize("name", mask_runtime.RUNTIMES)
def test_every_runtime_matches_pytorch_within_the_tolerance(exported, name):
    if reason := mask_runtime.unavailable(name):
        pytest.skip(reason)
    vehicle, cache = exported
    forward = mask_runtime.session(vehicle, name, threads=2, cache_root=cache)
    reference = model.torch_forward(copy.deepcopy(vehicle))
    usability = []
    for x, size in _parity_inputs():
        expected, actual = reference(x, size), forward(x, size)
        assert len(actual) == 3
        for got, want in zip(actual, expected, strict=True):
            assert got.shape == want.shape and got.dtype == np.float32
            assert mask_runtime.within_tolerance(got, want)
            assert name != "torch-cpu" or np.array_equal(got, want)
        usability.append(actual[1])
    assert np.abs(usability[0] - usability[1]).max() > 0.01  # the size input is not baked in


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_pytorch_gives_the_same_answers_on_the_gpu(exported):
    """Training scores its epochs there."""
    vehicle, _ = exported
    for x, size in _parity_inputs():
        actual = model.torch_forward(vehicle, "mps")(x, size)
        for got, want in zip(actual, model.torch_forward(vehicle)(x, size), strict=True):
            assert got.shape == want.shape and mask_runtime.within_tolerance(got, want)


@pytest.mark.parametrize(
    ("logits", "allowed"),
    [
        ([0.1, -0.2], 1e-4),
        ([3.0, -10.0], 1e-4),  # fixed up to a largest magnitude of 10
        ([3.0, -20.0], 2e-4),  # above it 1e-5 of the largest, whatever its sign
        ([50.0, -20.0], 5e-4),
    ],
)
def test_the_tolerance_grows_with_the_largest_logit(logits, allowed):
    expected = np.array(logits)
    assert mask_runtime.tolerance(expected) == pytest.approx(allowed)
    for sign in (1, -1):
        off = np.array([sign * allowed, 0.0])  # one logit is enough
        assert mask_runtime.within_tolerance(expected + 0.95 * off, expected)
        assert not mask_runtime.within_tolerance(expected + 1.05 * off, expected)


def test_each_output_has_its_own_tolerance():
    confident = _logits(mask=50.0)
    assert _compared(confident, _logits(mask=50.0003))["passed"]  # 5e-4 for the mask
    moved = _logits(orientation=(3.0, 0.0003), mask=50.0)  # still 1e-4 for orientation
    assert not _compared(confident, moved)["within_tolerance"]


def test_the_rule_in_the_reports_names_the_tolerance():
    assert ": 1e-05 of the largest magnitude (at least 10)" in mask_runtime.PARITY_RULE


def test_a_model_in_train_mode_is_exported_as_in_eval(exported, tmp_path):
    pytest.importorskip("onnxscript")
    vehicle, _ = exported
    with torch.no_grad():
        vehicle.mask.smooth[1].running_mean.add_(0.5)  # train-mode batch norm would ignore it
    try:
        forward = mask_runtime.session(vehicle.train(), "onnx-cpu", threads=1, cache_root=tmp_path)
        x, size = _parity_inputs()[0]
        for got, want in zip(forward(x, size), model.torch_forward(vehicle)(x, size), strict=True):
            assert mask_runtime.within_tolerance(got, want)
    finally:
        with torch.no_grad():
            vehicle.mask.smooth[1].running_mean.sub_(0.5)
        vehicle.eval()


def test_exports_are_cached_by_content(exported, monkeypatch, tmp_path):
    pytest.importorskip("onnx")
    vehicle, _ = exported
    calls = []

    def fake_export(model_, target):
        calls.append(mask_runtime.model_sha256(model_))
        target.write_bytes(b"onnx")

    monkeypatch.setattr(mask_runtime, "_export_onnx", fake_export)
    first = mask_runtime.export(vehicle, "onnx", cache_root=tmp_path)
    assert mask_runtime.export(vehicle, "onnx", cache_root=tmp_path) == first
    assert len(calls) == 1 and first.name == "model.onnx"
    record = json.loads((first.parent / "export.json").read_text())
    assert record["kind"] == "onnx" and record["model_sha256"] == calls[0]
    assert record["format_version"] == 2  # no export of the legacy exporter is reused
    assert set(record["versions"]) == {"torch", "onnx", "onnxscript"}

    changed = model.VehicleModel(vehicle.encoder, vehicle.usability, model.decoder("w16e"))
    changed.mask.load_state_dict(vehicle.mask.state_dict())
    assert mask_runtime.model_sha256(changed) == calls[0]
    with torch.no_grad():
        changed.mask.smooth[1].running_var.mul_(2)  # a buffer, not a parameter
    second = mask_runtime.export(changed, "onnx", cache_root=tmp_path)
    assert second != first and len(calls) == 2 and calls[1] != calls[0]
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(
        [first.parent.name, second.parent.name]
    )  # no staging directory left behind


def test_onnx_goes_through_the_torch_export_based_exporter(exported, monkeypatch, tmp_path):
    pytest.importorskip("onnxscript")
    vehicle, _ = exported
    seen = []
    real = torch.onnx.export

    def spy(*args, **kwargs):
        seen.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(torch.onnx, "export", spy)
    path = mask_runtime.export(vehicle, "onnx", cache_root=tmp_path)
    assert [(k["dynamo"], k["external_data"]) for k in seen] == [(True, False)]
    assert sorted(p.name for p in path.parent.iterdir()) == ["export.json", "model.onnx"]


@pytest.mark.parametrize("name", list(model.DESIGNS))
def test_exporting_raises_no_deprecation_warnings(name, tmp_path):
    pytest.importorskip("onnxscript")
    torch.manual_seed(0)
    vehicle = model.VehicleModel(
        resnet18(weights=None, num_classes=2), usability_model.UsabilityHead(), model.decoder(name)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        warnings.simplefilter("error", FutureWarning)
        mask_runtime.export(vehicle, "onnx", cache_root=tmp_path)


def test_unavailable_runtimes_are_reported_and_never_run(exported, monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="unknown mask runtime"):
        mask_runtime.session(exported[0], "tensorrt", threads=1, cache_root=tmp_path)

    def missing(module):
        raise RuntimeError(f"{module} is missing; install the optional group")

    monkeypatch.setattr(mask_runtime, "_require", missing)
    assert mask_runtime.unavailable("torch-cpu") is None
    with pytest.raises(RuntimeError, match="onnx-cpu is unavailable: onnxruntime is missing"):
        mask_runtime.session(exported[0], "onnx-cpu", threads=1, cache_root=tmp_path)
    assert not any(tmp_path.iterdir())


def test_runtimes_need_only_the_optional_group():
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    assert not any(d.startswith("onnx") for d in project["project"]["dependencies"])
    assert any(d.startswith("onnxscript") for d in project["dependency-groups"]["background"])
    code = (
        "import sys, huginn.vehicles.mask_runtime; "
        "print(sorted(m for m in ('onnx', 'onnxruntime') if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


# --- exports of a trained run -----------------------------------------------------------


@pytest.fixture
def trained_like(exported):
    """``exported`` with batch-norm weights and statistics as after a training: with the
    fresh ones (0 and 1), folding them wrongly would hardly show."""
    vehicle = copy.deepcopy(exported[0])
    generator = torch.Generator().manual_seed(5)
    for module in vehicle.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            for name, low, high in (
                ("weight", 0.5, 1.5),
                ("bias", -0.3, 0.3),
                ("running_mean", -0.3, 0.3),
                ("running_var", 0.5, 2.0),
            ):
                getattr(module, name).data.uniform_(low, high, generator=generator)
    return vehicle


def test_folding_removes_every_batch_norm_and_keeps_the_answers(trained_like):
    before = mask_runtime.model_sha256(trained_like)
    folded = mask_runtime.folded(trained_like)
    assert mask_runtime.model_sha256(trained_like) == before  # a copy
    assert not any(isinstance(module, torch.nn.BatchNorm2d) for module in folded.modules())
    names = set(folded.state_dict())
    kept = {n for n in trained_like.state_dict() if n.startswith(("usability.", "mask.out."))}
    assert kept < names and len(names) == 62
    assert {"encoder.layer2.0.downsample.0.bias", "mask.smooth.0.bias"} < names
    for x, size in _parity_inputs():
        expected = model.torch_forward(trained_like)(x, size)
        for got, want in zip(model.torch_forward(folded)(x, size), expected, strict=True):
            assert mask_runtime.within_tolerance(got, want)


def test_the_official_reader_loads_our_safetensors_with_identical_tensors(trained_like, tmp_path):
    from safetensors.torch import load_file

    path = mask_runtime.export(trained_like, "safetensors", cache_root=tmp_path)
    expected, loaded = mask_runtime.folded(trained_like).state_dict(), load_file(path)
    assert path.name == "model.safetensors" and set(loaded) == set(expected)
    for name, tensor in expected.items():
        assert loaded[name].dtype == torch.float32 and torch.equal(loaded[name], tensor)
    raw = path.read_bytes()
    length = int.from_bytes(raw[:8], "little")
    assert length % 8 == 0  # the data is aligned
    assert list(json.loads(raw[8 : 8 + length])) == list(expected)  # in the model's order
    assert len(raw) == 8 + length + 4 * sum(tensor.numel() for tensor in expected.values())


def test_only_f32_tensors_are_written(tmp_path):
    with pytest.raises(ValueError, match="steps: only float32"):
        mask_runtime.write_safetensors({"steps": torch.tensor([1])}, tmp_path / "x.safetensors")
    assert not any(tmp_path.iterdir())


def _logits(orientation=(3.0, 0.0), unusable=-3.0, mask=0.0):
    usability = np.zeros((1, 6), np.float32)
    usability[0, 5] = unusable
    return (
        np.array([orientation], np.float32),
        usability,
        np.full((1, 1, 224, 224), mask, np.float32),
    )


def _compared(expected, actual, threshold=0.7):
    items = [("car.jpg", np.zeros((1, 3, 224, 224), np.float32), np.array([[300, 200]]))]
    forwards = {"stub": lambda x, size: actual}
    (check,) = mask_runtime.compare(
        items, lambda x, size: expected, forwards, usability_threshold=threshold
    )
    return check


def test_differences_are_reported_per_output():
    check = _compared(
        _logits(mask=1.0), _logits(orientation=(3.0, 0.00005), unusable=-3.0, mask=1.5)
    )
    assert check["runtime"] == "stub" and check["images"] == 1
    assert check["max_abs"] == {
        "orientation": pytest.approx(5e-5),
        "usability": 0.0,
        "mask": pytest.approx(0.5),
    }
    assert check["largest_logit"] == {"orientation": 3.0, "usability": 3.0, "mask": 1.0}
    assert check["max_alpha"] == pytest.approx(0.0865, abs=1e-3)  # sigmoid(1.5) - sigmoid(1)
    assert (check["within_tolerance"], check["passed"]) == (False, False)
    assert check["disagreements"] == []
    same = _compared(_logits(), _logits())
    assert (same["within_tolerance"], same["passed"]) == (True, True)


UNUSABLE = math.log(0.7 / 0.3)  # the logit at the usability threshold
CONFIDENT = math.log(0.6 / 0.4)  # the logit difference at the orientation threshold


@pytest.mark.parametrize(
    ("head", "expected", "actual", "decisions", "allowed"),
    [
        (
            "usability",
            {"unusable": UNUSABLE - 4e-5},
            {"unusable": UNUSABLE + 4e-5},
            ("usable", "unusable"),
            True,
        ),
        (
            "usability",
            {"unusable": UNUSABLE - 1.5e-4},  # one logit decides, so not twice the tolerance
            {"unusable": UNUSABLE + 4e-5},
            ("usable", "unusable"),
            False,
        ),
        (
            "usability",
            {"unusable": UNUSABLE - 3e-4},
            {"unusable": UNUSABLE + 4e-5},
            ("usable", "unusable"),
            False,
        ),
        (
            "orientation",
            {"orientation": (0.0, CONFIDENT + 1.5e-4)},  # each logit may move by 1e-4
            {"orientation": (0.0, CONFIDENT - 4e-5)},
            (training.CLASS_ORDER[1], "unknown"),
            True,
        ),
        (
            "orientation",
            {"orientation": (CONFIDENT + 3e-4, 0.0)},
            {"orientation": (CONFIDENT - 4e-5, 0.0)},
            (training.CLASS_ORDER[0], "unknown"),
            False,
        ),
    ],
)
def test_a_changed_decision_is_allowed_only_within_tolerance_of_its_threshold(
    head, expected, actual, decisions, allowed
):
    check = _compared(_logits(**expected), _logits(**actual))
    (found,) = check["disagreements"]
    assert (found["name"], found["head"], found["allowed"]) == ("car.jpg", head, allowed)
    assert (found["expected"]["decision"], found["actual"]["decision"]) == decisions
    assert found["expected"]["score"] != found["actual"]["score"]
    assert (found["margin"] <= found["tolerance"]) == allowed
    if not allowed:
        assert not check["passed"]


def test_nonfinite_logits_fail_the_comparison():
    with pytest.raises(ValueError, match="stub: nonfinite"):
        _compared(_logits(), _logits(mask=float("nan")))


def _export_run(run, tmp_path, **kwargs):
    roots = {"output_root": tmp_path / "models", "cache_root": tmp_path / "cache"}
    bundle = mask_runtime.export_run(run, **{**roots, **kwargs})
    return bundle, _strict_json(bundle / "manifest.json")


def test_a_trained_run_is_exported_in_both_forms_and_checked(training_inputs, tmp_path):
    pytest.importorskip("onnxscript")
    run, _, trained = _train(training_inputs, tmp_path, epochs=1)
    before = {name: _tree(path) for name, path in {**training_inputs, "run": run}.items()}
    lines = []
    bundle, manifest = _export_run(run, tmp_path, log=lines.append)
    assert {name: _tree(path) for name, path in {**training_inputs, "run": run}.items()} == before

    models = {"model.safetensors", "model.onnx"}
    assert {path.name for path in bundle.iterdir()} == models | {"manifest.json", "summary.md"}
    assert list(bundle.parent.iterdir()) == [bundle]  # no staging directory left behind
    assert manifest["kind"] == "mask-export" and manifest["export_id"] == bundle.name
    assert (manifest["run"], manifest["run_id"]) == (str(run), run.name)
    assert manifest["run_manifest_sha256"] == _sha(run / "manifest.json")
    assert (manifest["design"], manifest["dataset_id"]) == ("w16", trained["dataset_id"])
    assert manifest["thresholds"] == {"orientation": 0.6, "usability": 0.7}
    assert manifest["class_order"] == list(training.CLASS_ORDER)
    assert set(manifest["files"]) == models
    assert set(manifest["file_sha256"]) == models
    assert all(_sha(bundle / name) == sha for name, sha in manifest["file_sha256"].items())
    _, vehicle, _ = model.load_mask_run(run)
    assert manifest["model_sha256"] == mask_runtime.model_sha256(vehicle)

    examples = json.loads((training_inputs["dataset"] / "examples.json").read_text())
    images = sum(row["split"] == "validation" for row in examples)
    parity = manifest["parity"]
    checked = [(check["runtime"], check["file"]) for check in parity["checks"]]
    assert checked == [("safetensors", "model.safetensors"), ("onnx-cpu", "model.onnx")]
    assert all(check["images"] == images > 0 and check["passed"] for check in parity["checks"])
    assert parity["passed"] is True
    assert sum("safetensors" in line for line in lines) == 1
    summary = (bundle / "summary.md").read_text()
    assert all(f"| {name} | `{file}` | {images} |" in summary for name, file in checked)


def test_the_checked_safetensors_weights_come_from_the_file(training_inputs, tmp_path, monkeypatch):
    pytest.importorskip("onnxscript")
    run, _, _ = _train(training_inputs, tmp_path, epochs=1)
    real = mask_runtime.write_safetensors

    def wrong(tensors, path):
        real({**tensors, "mask.out.bias": tensors["mask.out.bias"] + 1}, path)

    monkeypatch.setattr(mask_runtime, "write_safetensors", wrong)
    _, manifest = _export_run(run, tmp_path)
    checks = {check["runtime"]: check for check in manifest["parity"]["checks"]}
    assert checks["safetensors"]["max_abs"]["mask"] == pytest.approx(1, abs=1e-3)
    assert not checks["safetensors"]["passed"] and checks["onnx-cpu"]["passed"]
    assert manifest["parity"]["passed"] is False


def test_smoke_runs_and_changed_datasets_are_never_exported(training_inputs, tmp_path):
    smoke, _, _ = _train(training_inputs, tmp_path, smoke_steps=2)
    with pytest.raises(ValueError, match="smoke run"):
        _export_run(smoke, tmp_path)
    run, _, _ = _train(training_inputs, tmp_path, epochs=1)
    path = training_inputs["dataset"] / "manifest.json"
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="checksum mismatch"):
        _export_run(run, tmp_path)
    assert not (tmp_path / "models").exists()


def test_a_failed_export_publishes_nothing(training_inputs, tmp_path, monkeypatch):
    pytest.importorskip("onnxscript")
    run, _, _ = _train(training_inputs, tmp_path, epochs=1)

    def broken(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(mask_runtime, "_export_summary", broken)
    with pytest.raises(RuntimeError, match="disk full"):
        _export_run(run, tmp_path)
    assert not any((tmp_path / "models").iterdir())


def test_export_command_reports_the_bundle_and_fails_on_a_mismatch(
    training_inputs, tmp_path, monkeypatch, capsys
):
    pytest.importorskip("onnxscript")
    from huginn.cli import main

    run, _, _ = _train(training_inputs, tmp_path, epochs=1)
    root = tmp_path / "models"
    command = ["vehicles", "mask", "export", str(run), "--output-root", str(root)]
    command += ["--export-cache", str(tmp_path / "cache")]
    assert main(command) == 0
    (first,) = root.iterdir()
    assert f"mask export: {first}" in capsys.readouterr().out
    assert len(list((tmp_path / "cache").iterdir())) == 2  # not the default cache

    real = mask_runtime.onnx_forward

    def shifted(*args, **kwargs):
        forward = real(*args, **kwargs)
        return lambda x, size: tuple(value + np.float32(0.01) for value in forward(x, size))

    monkeypatch.setattr(mask_runtime, "onnx_forward", shifted)
    assert main(command) == 1
    captured = capsys.readouterr()
    assert len(list(root.iterdir())) == 2  # published all the same, with its report
    assert "onnx-cpu" in captured.err and "safetensors" not in captured.err.splitlines()[-1]
    assert main(["vehicles", "mask", "export", str(tmp_path / "nothing")]) == 1


# --- evaluation on validation -----------------------------------------------------------


def _composite_rows(evaluation, kinds) -> model.Evaluation:
    """``evaluation`` as composites; ``kinds`` holds each image's (background, shadow)."""
    for row, (name, shadow) in zip(evaluation.images, kinds, strict=True):
        row |= {"background": name, "shadow": shadow}
    return evaluation


KINDS = [("photo", True), ("photo", False), ("studio", True), ("studio", True), ("photo", True)]


def test_composites_are_summarised_per_background_and_shadow():
    rows = [
        {"background": name, "shadow": shadow, "category": "other", "tags": [], "iou": value}
        | {"mae": 0.0, "leakage": 0.0, "edge_leakage": value / 10}
        | {"missing": value / 20, "missing_light": 0.0, "filled": name == "photo"}
        for (name, shadow), value in zip(KINDS, (0.1, 0.2, 0.3, 0.5, 0.9), strict=True)
    ]
    quality = model.composite_quality(rows)
    assert quality["overall"]["count"] == 5 and quality["overall"]["iou"] == pytest.approx(0.4)
    ious = {k: (v["count"], v["iou"]) for k, v in quality["background"].items()}
    assert ious == {"photo": (3, pytest.approx(0.4)), "studio": (2, pytest.approx(0.4))}
    ious = {k: (v["count"], v["iou"]) for k, v in quality["shadow"].items()}
    assert ious == {"with": (4, pytest.approx(0.45)), "without": (1, pytest.approx(0.2))}
    assert quality["shadow"]["without"]["edge_leakage"] == pytest.approx(0.02)
    holes = {k: (v["holes"], v["light_holes"]) for k, v in quality["background"].items()}
    assert holes == {"photo": (1, 0), "studio": (2, 0)}  # 0.5%, 1% and 4.5%; 1.5% and 2.5%
    assert [v["filled"] for v in quality["background"].values()] == [3, 0]


def test_composites_never_count_for_the_bars(tmp_path):
    slow_and_leaking = _evaluate(keep_shadow=True, clock=_ticks(1.0))
    composites = _composite_rows(slow_and_leaking, KINDS)
    path = model.publish_report(_evaluate(), output_root=tmp_path, composites=composites)
    report = _strict_json(path / "report.json")
    assert report["decision"]["passed"] and report["count"] == 5
    assert report["quality"]["overall"]["edge_leakage"] == 0
    assert report["latency_ms"]["total"]["max"] == pytest.approx(5.0)
    assert not any("background" in row for row in report["images"])
    group = report["composites"]
    assert group["count"] == len(group["images"]) == 5
    assert group["quality"]["overall"]["edge_leakage"] > 0.005
    assert [p.name for p in (path / group["sheets"]["path"]).iterdir()] == ["001.jpg"]
    summary = (path / "summary.md").read_text()
    assert "**passes**" in summary and "| background photo | 3 |" in summary

    alone = model.publish_report(_evaluate(), output_root=tmp_path)
    assert _strict_json(alone / "report.json")["composites"] is None
    assert "omposites" not in (alone / "summary.md").read_text()


def _evaluate_run(run, tmp_path, name="torch-cpu", **kwargs):
    options = {"output_root": tmp_path / "reports", "cache_root": tmp_path / "cache"}
    options |= {"isolate": False, "threads": 2, **kwargs}
    path = mask_runtime.evaluate_run(run, runtime_name=name, **options)
    return path, _strict_json(path / "report.json")


def test_a_trained_run_is_evaluated_on_every_runtime(training_inputs, tmp_path):
    pytest.importorskip("onnxscript")
    run, _, trained = _train(training_inputs, tmp_path, epochs=1)
    before = {name: _tree(path) for name, path in {**training_inputs, "run": run}.items()}
    examples = json.loads((training_inputs["dataset"] / "examples.json").read_text())
    names = [row["name"] for row in examples if row["split"] == "validation"]
    items = json.loads((training_inputs["synthetic"] / "items.json").read_text())
    held_out = [item for item in items if item["split"] == "validation"]
    ious = {}
    for name in mask_runtime.RUNTIMES:
        path, report = _evaluate_run(run, tmp_path, name)
        context = report["context"]
        assert (context["runtime"], context["threads"], context["split"]) == (name, 2, "validation")
        assert (context["run_id"], context["design"]) == (run.name, "w16")
        assert context["dataset_id"] == trained["dataset_id"]
        assert [row["name"] for row in report["images"]] == names
        assert all(row["usability"] in ("usable", "unusable") for row in report["images"])
        scored = report["composites"]["images"]
        assert [row["name"] for row in scored] == [item["id"] for item in held_out]
        assert [(row["background"], row["shadow"]) for row in scored] == [
            (item["background"], item["params"]["shadow"] is not None) for item in held_out
        ]
        ious[name] = report["quality"]["overall"]["iou"]
        agreement = report["agreement"]
        if name == "torch-cpu":
            assert agreement is None  # it is the reference
        else:
            assert (agreement["runtime"], agreement["images"]) == (name, len(names))
            assert agreement["reference"] == "torch-cpu" and agreement["passed"]
            assert agreement["max_abs"]["mask"] > 0  # PyTorch itself didn't run in its place
            assert "changed decisions" in (path / "summary.md").read_text()
    assert set(ious) == {"torch-cpu", "onnx-cpu"}
    assert any((tmp_path / "cache").iterdir())  # not the default cache
    assert all(value == pytest.approx(ious["torch-cpu"], abs=0.01) for value in ious.values())
    assert {name: _tree(path) for name, path in {**training_inputs, "run": run}.items()} == before


def test_evaluating_never_needs_the_frozen_set(training_inputs, tmp_path):
    run, _, _ = _train(training_inputs, tmp_path, epochs=1)
    frozen = json.loads((tmp_path / "frozen/manifest.json").read_text())["items"]
    (tmp_path / "frozen").rename(tmp_path / "locked-away")
    _, report = _evaluate_run(run, tmp_path)
    scored = {row["name"].split(".")[0] for row in report["images"]}
    assert scored and not scored & {item["sha256"][:16] for item in frozen}


def test_changed_decisions_are_reported_next_to_the_bars(training_inputs, tmp_path, monkeypatch):
    run, _, _ = _train(training_inputs, tmp_path, epochs=1)
    real = mask_runtime.torch_forward

    def swapped(*args, **kwargs):
        forward = real(*args, **kwargs)

        def run_it(x, size):
            _, usability, mask = forward(x, size)
            return np.array([[-9.0, 9.0]], np.float32), usability, mask

        return run_it

    monkeypatch.setattr(mask_runtime, "session", lambda model_, name, **_: swapped(model_))
    path, report = _evaluate_run(run, tmp_path, "onnx-cpu")
    changes = report["agreement"]["disagreements"]
    assert changes and {change["head"] for change in changes} == {"orientation"}
    assert not report["agreement"]["passed"]
    assert f"{len(changes)} changed decisions" in (path / "summary.md").read_text()
    assert not any("orientation" in text for text in report["decision"]["failures"])


def test_unusable_evaluation_inputs_are_refused(training_inputs, tmp_path, monkeypatch):
    smoke, _, _ = _train(training_inputs, tmp_path, smoke_steps=2)
    run, _, _ = _train(training_inputs, tmp_path, epochs=1)
    with pytest.raises(ValueError, match="smoke run"):
        _evaluate_run(smoke, tmp_path)
    with pytest.raises(ValueError, match="unknown mask runtime"):
        _evaluate_run(run, tmp_path, "tpu")
    with pytest.raises(ValueError, match="threads"):
        _evaluate_run(run, tmp_path, threads=0)
    with monkeypatch.context() as patch:
        patch.setattr(mask_runtime, "unavailable", lambda name: "not on this machine")
        with pytest.raises(RuntimeError, match="not on this machine"):
            _evaluate_run(run, tmp_path, "onnx-cpu")
    for part in ("synthetic", "dataset"):
        path = training_inputs[part] / "manifest.json"
        original = path.read_text()
        path.write_text(original + " ")
        with pytest.raises(ValueError, match="checksum mismatch"):
            _evaluate_run(run, tmp_path)
        path.write_text(original)
    assert not (tmp_path / "reports").exists()


def test_an_evaluation_runs_in_its_own_process_with_thread_limits(
    training_inputs, tmp_path, monkeypatch
):
    run, _, _ = _train(training_inputs, tmp_path, epochs=1)
    jobs, sessions = [], []

    def in_this_process(task, timeout, job):
        jobs.append((job, task["threads"], timeout))
        return mask_runtime._JOBS[job](**task)

    def session(model_, name, *, threads, cache_root):
        sessions.append((name, threads))
        return model.torch_forward(model_)

    with monkeypatch.context() as patch:
        patch.setattr(mask_runtime, "_isolated", in_this_process)
        patch.setattr(mask_runtime, "session", session)
        _, report = _evaluate_run(run, tmp_path, isolate=True, threads=3)
    assert jobs == [("score", 3, mask_runtime.EVALUATION_TIMEOUT_S)]
    assert sessions == [("torch-cpu", 3)]
    assert report["context"]["thread_limits"]["torch"] == 3
    _, report = _evaluate_run(run, tmp_path)
    assert report["context"]["thread_limits"] is None  # nothing was limited

    # The stubbed encoder exists only in this process, so a real child fails, and says why.
    published = len(list((tmp_path / "reports").iterdir()))
    with pytest.raises(mask_runtime.MeasureError, match="Error: "):
        _evaluate_run(run, tmp_path, isolate=True)
    assert len(list((tmp_path / "reports").iterdir())) == published


@pytest.mark.parametrize(("cpuinfo", "warned"), [(True, False), (False, True)])
def test_the_evaluation_warns_that_timings_off_zen4_do_not_decide(
    training_inputs, tmp_path, monkeypatch, cpuinfo, warned
):
    run, _, _ = _train(training_inputs, tmp_path, epochs=1)
    cpu = mask_runtime.cpu_info(ZEN4 if cpuinfo else "")
    monkeypatch.setattr(mask_runtime, "cpu_info", lambda: cpu)
    path, report = _evaluate_run(run, tmp_path)
    assert bool(report["warnings"]) == warned
    assert ("not Zen 4" in (path / "summary.md").read_text()) == warned


def test_evaluate_command_reports_the_verdict(training_inputs, tmp_path, monkeypatch, capsys):
    from huginn.cli import main

    run, _, _ = _train(training_inputs, tmp_path, epochs=1)
    monkeypatch.setattr(
        mask_runtime, "_isolated", lambda task, timeout, job: mask_runtime._JOBS[job](**task)
    )
    root = tmp_path / "reports"
    command = ["vehicles", "mask", "evaluate", str(run), "--runtime", "torch-cpu"]
    command += ["--output-root", str(root), "--export-cache", str(tmp_path / "cache")]
    assert main(command) == 0  # a run that misses a bar was still evaluated
    (path,) = root.iterdir()
    report = _strict_json(path / "report.json")
    assert report["context"]["threads"] == 4 and not report["decision"]["passed"]
    out = capsys.readouterr().out
    assert f"mask report: {path}" in out and "fails: overall IoU" in out
    assert main([*command[:3], str(tmp_path / "nothing"), *command[4:]]) == 1
    with pytest.raises(SystemExit):
        main(command[:4])  # the runtime is never guessed


# --- the final test, once ---------------------------------------------------------------


def _latency_report(run, root, *, name, p95=40.0, runtime="torch-cpu", onnx_sha=None, **changes):
    """A budget report from the target, as ``mask budget`` publishes it, for ``run``."""
    trained = json.loads((run / "manifest.json").read_text())
    dataset = json.loads((Path(trained["dataset"]) / "manifest.json").read_text())
    stages = {stage: {"mean": 1.0, "p50": 1.0, "p95": 2.0, "max": 3.0} for stage in model.STAGES}
    total = {"mean": 20.0, "p50": 21.0, "p95": p95, "max": 90.0}
    measured = {"design": trained["design"], "runtime": runtime, "status": "ok"}
    slower = {**stages, "total": {**total, "p95": 500.0}}
    report = {
        "kind": "mask-budget",
        "report_id": name,
        "context": {"run_manifest_sha256": _sha(run / "manifest.json"), "onnx_sha256": onnx_sha},
        "frozen_set": {"manifest_sha256": dataset["frozen_manifest_sha256"]},
        "output": {"max_side_px": 400},
        "cpu": {"model": "AMD EPYC 9R14"},
        "warnings": [],
        "runs": [
            {**measured, "threads": 1, "latency_ms": slower},
            {**measured, "threads": 2, "latency_ms": {**stages, "total": total}},
        ],
    } | changes
    (root / name).mkdir(parents=True)
    _write_json(root / name / "report.json", report)
    return root / name


def _final_test(run, tmp_path, latency, **kwargs):
    options = {"runtime_name": "torch-cpu", "threads": 2, "isolate": False}
    options |= {"approve_checkpoint_c": True, "approve_final_test": True}
    options |= {"output_root": tmp_path / "reports", "cache_root": tmp_path / "cache", **kwargs}
    return mask_runtime.final_test(run, latency=latency, **options)


def _ledger(tmp_path) -> list[Path]:
    folder = tmp_path / ".final-test-evaluations"  # next to the frozen set
    return sorted(folder.iterdir()) if folder.exists() else []


def test_the_final_test_scores_the_frozen_set_against_its_references(training_inputs, tmp_path):
    run, _, _ = _train(training_inputs, tmp_path, epochs=1)
    first = _latency_report(run, tmp_path / "budget", name="first", p95=41.0)
    second = _latency_report(run, tmp_path / "budget", name="second", p95=43.0)
    small = _latency_report(
        run, tmp_path / "budget", name="small", p95=70.0, output={"max_side_px": 200}
    )
    path = _final_test(run, tmp_path, [first, second, small])
    report = _strict_json(path / "report.json")
    assert [row["name"] for row in report["images"]] == ["frozen.png"]
    _, vehicle, threshold = model.load_mask_run(run)
    item = model.Item(
        "frozen.png",
        (tmp_path / "frozen/images/frozen.png").read_bytes(),
        Image.open(tmp_path / "frozen/references/frozen.png"),
    )
    expected = model.evaluate_items(
        [item], model.torch_forward(vehicle), usability_threshold=threshold
    )
    assert report["images"][0]["iou"] == pytest.approx(expected.images[0]["iou"])
    context = report["context"]
    assert (context["split"], context["run_id"], context["runtime"]) == (
        "test",
        run.name,
        "torch-cpu",
    )
    assert context["frozen_manifest_sha256"] == _sha(tmp_path / "frozen/manifest.json")
    # the slower of the two at 400 px decides; 200 px is only reported
    target = report["target_latency"]
    assert target["latency_ms"]["total"]["p95"] == 43.0
    assert [(m["report_id"], m["max_side_px"]) for m in target["reports"]] == [
        ("first", 400),
        ("second", 400),
        ("small", 200),
    ]
    assert not any("p95" in failure for failure in report["decision"]["failures"])
    assert report["decision"]["goal"]["reached"] is False
    summary = (path / "summary.md").read_text()
    assert "## Latency on the target" in summary and "| second | 400 |" in summary
    assert "u2net-aspect" in summary and "0.982" in summary
    assert (path / "sheets/001.jpg").exists()

    (entry,) = _ledger(tmp_path)
    assert entry.name == f"{_sha(tmp_path / 'frozen/manifest.json')}.json"
    record = json.loads(entry.read_text())
    assert (record["run_id"], record["runtime"]) == (run.name, "torch-cpu")


def test_the_target_decides_the_latency_not_this_machine(training_inputs, tmp_path, monkeypatch):
    run, _, _ = _train(training_inputs, tmp_path, epochs=1)
    slow = _latency_report(run, tmp_path / "budget", name="slow", p95=60.5)
    report = _strict_json(_final_test(run, tmp_path, [slow]) / "report.json")
    assert any(failure.startswith("p95 60.5 ms") for failure in report["decision"]["failures"])
    assert report["latency_ms"]["total"]["p95"] != 60.5  # this machine's, next to it


def test_a_second_final_test_never_starts(training_inputs, tmp_path, monkeypatch):
    run, _, _ = _train(training_inputs, tmp_path, epochs=1)
    latency = [_latency_report(run, tmp_path / "budget", name="target")]

    def interrupted(*args, **kwargs):
        assert len(_ledger(tmp_path)) == 1  # reserved before the first image is seen
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(mask_runtime, "evaluate_items", interrupted)
        with pytest.raises(KeyboardInterrupt):
            _final_test(run, tmp_path, latency)
    seen = []
    monkeypatch.setattr(mask_runtime, "evaluate_items", lambda *a, **k: seen.append(1))
    other, _, _ = _train(training_inputs, tmp_path, epochs=2)
    again = [_latency_report(other, tmp_path / "budget", name="other")]
    for attempt, reports in ((run, latency), (other, again)):  # another run doesn't help
        with pytest.raises(ValueError, match="already reserved"):
            _final_test(attempt, tmp_path, reports)
    assert not seen and len(_ledger(tmp_path)) == 1


@pytest.mark.parametrize("missing", ["approve_checkpoint_c", "approve_final_test"])
def test_without_both_approvals_nothing_runs(training_inputs, tmp_path, monkeypatch, missing):
    run, _, _ = _train(training_inputs, tmp_path, epochs=1)
    latency = [_latency_report(run, tmp_path / "budget", name="target")]
    monkeypatch.setattr(mask_runtime, "evaluate_items", lambda *a, **k: pytest.fail("ran"))
    with pytest.raises(ValueError, match="approv"):
        _final_test(run, tmp_path, latency, **{missing: False})
    assert not _ledger(tmp_path) and not (tmp_path / "reports").exists()


def test_a_bad_input_never_uses_up_the_test(training_inputs, tmp_path):
    run, _, _ = _train(training_inputs, tmp_path, epochs=1)
    other, _, _ = _train(training_inputs, tmp_path, epochs=2)
    root = tmp_path / "budget"
    good = _latency_report(run, root, name="good")
    failed = {"design": "w16", "runtime": "torch-cpu", "threads": 2, "status": "failed"}
    for name, message, changes in (
        ("kind", "not a mask budget", {"kind": "mask-report"}),
        ("off-target", "not Zen 4", {"warnings": ["not Zen 4: Apple M3 Pro"]}),
        ("other-set", "frozen set", {"frozen_set": {"manifest_sha256": "0" * 64}}),
        ("not-measured", "torch-cpu at 2 threads", {"runs": [failed]}),
    ):
        bad = _latency_report(run, root, name=name, **changes)
        with pytest.raises(ValueError, match=message):
            _final_test(run, tmp_path, [good, bad])
    with pytest.raises(ValueError, match="another run"):
        _final_test(run, tmp_path, [_latency_report(other, root, name="other-run")])
    only_small = _latency_report(run, root, name="small", output={"max_side_px": 200})
    for reports in ([], [only_small]):
        with pytest.raises(ValueError, match="400 px"):
            _final_test(run, tmp_path, reports)

    reference = tmp_path / "frozen/references/frozen.png"
    original = reference.read_bytes()
    reference.write_bytes(original + b"x")
    with pytest.raises(ValueError, match="checksum mismatch"):
        _final_test(run, tmp_path, [good])
    reference.write_bytes(original)
    manifest = tmp_path / "frozen/manifest.json"
    text = manifest.read_text()
    manifest.write_text(text + " ")  # another set than the one kept out of the training
    with pytest.raises(ValueError, match="checksum mismatch"):
        _final_test(run, tmp_path, [good])
    manifest.write_text(text)
    assert not _ledger(tmp_path)
    _final_test(run, tmp_path, [good])  # still possible after all of that


def test_the_tested_onnx_file_is_the_one_measured_on_the_target(training_inputs, tmp_path):
    pytest.importorskip("onnxscript")
    run, _, _ = _train(training_inputs, tmp_path, epochs=1)
    _, vehicle, _ = model.load_mask_run(run)
    sha = _sha(mask_runtime.export(vehicle, "onnx", cache_root=tmp_path / "cache"))
    root = tmp_path / "budget"
    other = _latency_report(run, root, name="int8", runtime="onnx-cpu", onnx_sha="1" * 64)
    with pytest.raises(ValueError, match="another ONNX file"):
        _final_test(run, tmp_path, [other], runtime_name="onnx-cpu")
    assert not _ledger(tmp_path)
    same = _latency_report(run, root, name="f32", runtime="onnx-cpu", onnx_sha=sha)
    path = _final_test(run, tmp_path, [same], runtime_name="onnx-cpu")
    assert _strict_json(path / "report.json")["context"]["onnx_sha256"] == sha


def test_the_final_test_runs_in_its_own_process(training_inputs, tmp_path, monkeypatch):
    run, _, _ = _train(training_inputs, tmp_path, epochs=1)
    jobs = []

    def in_this_process(task, timeout, job):
        jobs.append((job, task["threads"]))
        return mask_runtime._JOBS[job](**task)

    monkeypatch.setattr(mask_runtime, "_isolated", in_this_process)
    latency = [_latency_report(run, tmp_path / "budget", name="target")]
    _final_test(run, tmp_path, latency, isolate=True)
    assert jobs == [("test", 2)]


def test_evaluate_command_runs_the_final_test_only_when_told(
    training_inputs, tmp_path, monkeypatch, capsys
):
    from huginn.cli import main

    run, _, _ = _train(training_inputs, tmp_path, epochs=1)
    latency = _latency_report(run, tmp_path / "budget", name="target")
    monkeypatch.setattr(
        mask_runtime, "_isolated", lambda task, timeout, job: mask_runtime._JOBS[job](**task)
    )
    command = ["vehicles", "mask", "evaluate", str(run), "--runtime", "torch-cpu"]
    command += ["--threads", "2", "--output-root", str(tmp_path / "reports")]
    test = [*command, "--split", "test", "--latency", str(latency)]
    approvals = ["--approve-checkpoint-c", "--approve-final-test"]
    for partial in (test, [*test, approvals[0]], [*test, approvals[1]]):
        assert main(partial) == 1 and "approv" in capsys.readouterr().err
    for forgotten in (["--latency", str(latency)], approvals[1:]):  # without --split test
        assert main([*command, *forgotten]) == 1
        assert "--split test" in capsys.readouterr().err
    assert not _ledger(tmp_path) and not (tmp_path / "reports").exists()

    assert main([*test, *approvals]) == 0
    (path,) = (tmp_path / "reports").iterdir()
    out = capsys.readouterr().out
    assert f"mask report: {path}" in out and "fails: overall IoU" in out
    assert main([*test, *approvals]) == 1
    assert "already reserved" in capsys.readouterr().err


# --- latency budget --------------------------------------------------------------------


def _frozen_images(root: Path, count=5) -> Path:
    """A frozen set with images and a manifest only: no references on disk at all."""
    frozen = root / "frozen-set"
    (frozen / "images").mkdir(parents=True)
    items = []
    for item in _items(count):
        (frozen / "images" / item.name).write_bytes(item.raw)
        items.append(
            {
                "name": item.name,
                "sha256": hashlib.sha256(item.raw).hexdigest(),
                "category": "white",
                "tags": [],
                "reference": item.name,
                "reference_sha256": "0" * 64,
            }
        )
    manifest = {"kind": "background-eval-frozen", "frozen_id": frozen.name, "items": items}
    _write_json(frozen / "manifest.json", manifest)
    return frozen


class _StubRuntimes:
    """Budget pairs by design: one fails to convert, one hangs, one crashes; every other one
    segments the input by colour."""

    def unavailable(self, name):
        return None

    def __call__(self, design, name, threads):
        if design == "w16e":  # and which torch limits the process had
            limits = torch.get_num_threads(), torch.get_num_interop_threads()
            raise RuntimeError(f"conversion failed with torch threads {limits}")
        if design == "w64":
            time.sleep(60)
        if design == "w64e":
            os._exit(3)
        return _segmenting(False)


class _WithoutOnnx(_StubRuntimes):
    def unavailable(self, name):
        return "stub: not on this machine" if name == "onnx-cpu" else None


def _budget(tmp_path, **kwargs):
    arguments = {
        "designs": ["w16", "w32e"],
        "runtimes": ["torch-cpu", "onnx-cpu"],
        "threads": [1, 4],
        "usability_threshold": 0.5,
        "output_root": tmp_path / "budget",
        "isolate": False,
        "clock": _ticks(),
    } | kwargs
    return mask_runtime.budget(_frozen_images(tmp_path), _StubRuntimes(), **arguments)


def test_budget_times_every_pair_per_stage(tmp_path):
    lines = []
    destination = _budget(tmp_path, log=lines.append)
    assert len(lines) == 10 and lines[0] == "[1/8] w16 × torch-cpu × 1 threads: p95 5.0 ms"
    assert lines[8].startswith("[parity] w16 × onnx-cpu vs torch-cpu: within tolerance")
    assert [p.name for p in (tmp_path / "budget").iterdir()] == [destination.name]
    report = _strict_json(destination / "report.json")
    assert report["kind"] == "mask-budget" and report["report_id"] == destination.name
    assert [(r["design"], r["runtime"], r["threads"]) for r in report["runs"]] == [
        (design, runtime, threads)
        for design in ("w16", "w32e")
        for runtime in ("torch-cpu", "onnx-cpu")
        for threads in (1, 4)
    ]
    assert report["designs"] == {"w16": 17_905, "w32e": 41_313}
    assert report["frozen_set"]["count"] == 5 and report["warmup"] == 3
    assert report["output"] == {"format": "WebP", "quality": 90, "method": 0, "max_side_px": 400}
    for run in report["runs"]:
        assert run["status"] == "ok" and run["isolated"] is False
        assert [row["name"] for row in run["images"]] == [item.name for item in _items()]
        for row in run["images"]:
            assert tuple(row["times_ms"]) == model.STAGES
            assert sum(row["times_ms"].values()) == pytest.approx(row["total_ms"], abs=1e-9)
        # one tick (1 ms) per stage: hand-computed percentiles
        assert run["latency_ms"]["forward"] == pytest.approx(
            {"mean": 1.0, "p50": 1.0, "p95": 1.0, "max": 1.0}
        )
        assert run["latency_ms"]["total"]["p95"] == pytest.approx(5.0)
        assert run["within_60_ms"] is True and run["within_30_ms"] is True
    summary = (destination / "summary.md").read_text(encoding="utf-8")
    assert "w32e" in summary and "onnx-cpu" in summary and "p95" in summary
    assert "WebP (quality 90, method 0), at most 400 px on the longer side" in summary
    assert "Untrained decoders" in summary
    assert "cpu" in report["environment"] and "code_revision" in report


@pytest.mark.parametrize(
    ("p95", "within_60", "within_30"),
    [(30.0, True, True), (30.01, True, False), (60.0, True, False), (60.01, False, False)],
)
def test_pairs_are_marked_within_60_and_30_ms_at_p95(tmp_path, p95, within_60, within_30):
    assert mask_runtime.within_budget(p95) == {
        "within_60_ms": within_60,
        "within_30_ms": within_30,
    }


@pytest.mark.parametrize("size", [None, 200])
def test_the_budget_times_the_requested_size_and_names_it(tmp_path, monkeypatch, size):
    requested = []
    real = mask_runtime.predict

    def spy(*args, width, height, **kwargs):
        requested.append((width, height))
        return real(*args, width=width, height=height, **kwargs)

    monkeypatch.setattr(mask_runtime, "predict", spy)
    options = {} if size is None else {"size": size}
    destination = _budget(tmp_path, designs=["w16"], runtimes=["torch-cpu"], threads=[1], **options)
    size = size or 400
    assert requested == [(size, size)] * 8  # 3 warm-up images and 5 timed ones
    assert _strict_json(destination / "report.json")["output"]["max_side_px"] == size
    summary = (destination / "summary.md").read_text(encoding="utf-8")
    assert f"at most {size} px on the longer side" in summary


def test_a_budget_size_below_one_pixel_is_refused(tmp_path):
    with pytest.raises(ValueError, match="size"):
        _budget(tmp_path, size=0)


def test_slow_stages_fail_the_marks(tmp_path):
    destination = _budget(tmp_path, clock=_ticks(0.008))
    report = _strict_json(destination / "report.json")
    run = report["runs"][0]
    assert run["latency_ms"]["total"]["p95"] == pytest.approx(40.0)
    assert run["within_60_ms"] is True and run["within_30_ms"] is False
    assert report["within"] == {
        "60_ms": [[r["design"], r["runtime"], r["threads"]] for r in report["runs"]],
        "30_ms": [],
    }
    summary = (destination / "summary.md").read_text(encoding="utf-8")
    assert "✓ within 60 ms, ✓✓ within 30 ms" in summary and "| 40.0 ✓ |" in summary


class _SlowLastImage(_StubRuntimes):
    """Segments by colour on a shared 1 ms-per-mark clock; the 8th forward call (the last
    timed image after 3 warm-up calls) takes 80 ms more."""

    def __init__(self):
        self.now, self.calls = [0.0], 0

    def clock(self):
        self.now[0] += 0.001
        return self.now[0]

    def __call__(self, design, name, threads):
        forward = _segmenting(False)

        def slow(x, size):
            self.calls += 1
            if self.calls == 8:
                self.now[0] += 0.080
            return forward(x, size)

        return slow


def test_marks_use_the_p95_of_the_timed_images_after_warm_up(tmp_path):
    runtimes = _SlowLastImage()
    destination = mask_runtime.budget(
        _frozen_images(tmp_path),
        runtimes,
        designs=["w16"],
        runtimes=["torch-cpu"],
        threads=[1],
        usability_threshold=0.5,
        output_root=tmp_path / "budget",
        isolate=False,
        clock=runtimes.clock,
    )
    (run,) = _strict_json(destination / "report.json")["runs"]
    assert [row["total_ms"] for row in run["images"]] == pytest.approx([5, 5, 5, 5, 85])
    # numpy's linear percentile: p50 = 5, p95 = 5 + 0.8 × 80 = 69
    assert run["latency_ms"]["total"]["p50"] == pytest.approx(5.0)
    assert run["latency_ms"]["total"]["p95"] == pytest.approx(69.0)
    assert run["latency_ms"]["forward"]["max"] == pytest.approx(81.0)
    assert run["within_60_ms"] is False and run["within_30_ms"] is False


def test_the_budget_reads_only_images_never_references(tmp_path, monkeypatch):
    opened = []
    real_open = Image.open

    def spy(path, *args, **kwargs):
        opened.append(str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Image, "open", spy)
    report = _strict_json(_budget(tmp_path, designs=["w16"], threads=[1]) / "report.json")
    assert all(run["status"] == "ok" for run in report["runs"])
    assert not (tmp_path / "frozen-set" / "references").exists()
    assert not any("reference" in path for path in opened)
    assert set(report["runs"][0]["images"][0]) == {
        "name",
        "width",
        "height",
        "empty",
        "times_ms",
        "total_ms",
    }  # no metric is scored


def test_the_budget_verifies_the_images_it_times(tmp_path):
    frozen = _frozen_images(tmp_path)
    image = next((frozen / "images").iterdir())
    image.write_bytes(image.read_bytes() + b"x")
    with pytest.raises(ValueError, match="checksum mismatch"):
        mask_runtime.budget(
            frozen,
            _StubRuntimes(),
            designs=["w16"],
            runtimes=["torch-cpu"],
            threads=[1],
            usability_threshold=0.5,
            output_root=tmp_path / "budget",
            isolate=False,
        )
    with pytest.raises(ValueError, match="unknown mask runtime"):
        _budget(tmp_path / "again", runtimes=["tensorrt"])
    assert not (tmp_path / "budget").exists() or not any((tmp_path / "budget").iterdir())


def test_failing_pairs_are_recorded_and_the_others_still_run(tmp_path):
    destination = mask_runtime.budget(
        _frozen_images(tmp_path),
        _WithoutOnnx(),
        designs=["w16e", "w64", "w64e", "w16"],
        runtimes=["torch-cpu", "onnx-cpu"],
        threads=[2],
        usability_threshold=0.5,
        output_root=tmp_path / "budget",
        timeout=8,
    )
    report = _strict_json(destination / "report.json")
    failed, hung, crashed, ok = report["runs"][::2]
    assert failed["status"] == "failed"
    assert failed["error"] == "RuntimeError: conversion failed with torch threads (2, 2)"
    assert hung["status"] == "failed" and "no result after 8 s" in hung["error"]
    assert crashed["status"] == "failed" and "exited with code 3" in crashed["error"]
    for missing in report["runs"][1::2]:
        assert missing["runtime"] == "onnx-cpu" and missing["status"] == "unavailable"
        assert missing["error"] == "stub: not on this machine"
    assert ok["status"] == "ok" and ok["isolated"] is True
    assert ok["thread_limits"] == {"torch": 2, "onnxruntime": None}
    assert ok["peak_rss_bytes"] > 10_000_000 and ok["setup_s"] > 0
    for row in ok["images"]:  # timed in the child with the real clock
        assert sum(row["times_ms"].values()) == pytest.approx(row["total_ms"], abs=1e-6)
    summary = (destination / "summary.md").read_text(encoding="utf-8")
    assert "conversion failed" in summary and "stub: not on this machine" in summary


def test_thread_limits_follow_the_runtime():
    assert mask_runtime.thread_limits("onnx-cpu", 4) == {"torch": 4, "onnxruntime": 4}
    assert mask_runtime.thread_limits("torch-cpu", 1) == {"torch": 1, "onnxruntime": None}


def test_budget_command_passes_designs_runtimes_and_threads(tmp_path, monkeypatch, capsys):
    from huginn.cli import main

    seen = {}

    def fake_model(run, *, cache_root):
        seen["run"] = run
        return _StubRuntimes(), 0.25, {"usability_run": run}

    def fake_budget(frozen, factory, **kwargs):
        seen.update(frozen=frozen, **kwargs)
        return tmp_path / "budget" / "id"

    monkeypatch.setattr(mask_runtime, "budget_model", fake_model)
    monkeypatch.setattr(mask_runtime, "budget", fake_budget)
    args = ["vehicles", "mask", "budget", "frozen", "--usability-run", "run"]
    assert (
        main(
            [
                *args,
                "--threads",
                "1,4,8",
                "--designs",
                "w16",
                "w64e",
                "--runtimes",
                "torch-cpu",
                "onnx-cpu",
            ]
        )
        == 0
    )
    assert seen["run"] == "run" and seen["frozen"] == "frozen"
    assert seen["threads"] == [1, 4, 8] and seen["usability_threshold"] == 0.25
    assert seen["designs"] == ["w16", "w64e"] and seen["runtimes"] == ["torch-cpu", "onnx-cpu"]
    assert seen["context"] == {"usability_run": "run"} and seen["size"] == 400
    assert seen["trained"] is False
    assert "budget report:" in capsys.readouterr().out
    assert main([*args, "--size", "200"]) == 0 and seen["size"] == 200
    assert seen["runtimes"] == ["torch-cpu", "onnx-cpu"]  # by default too
    capsys.readouterr()
    assert main([*args, "--runtimes", "tensorrt"]) == 1
    assert "unknown mask runtime" in capsys.readouterr().err


def _trained_budget(run, tmp_path, *, onnx=None, **kwargs):
    factory, threshold, context = mask_runtime.trained_model(
        run, onnx=onnx, cache_root=tmp_path / "cache"
    )
    options = {"runtimes": ["torch-cpu", "onnx-cpu"], "threads": [1], "isolate": False} | kwargs
    destination = mask_runtime.budget(
        _frozen_images(tmp_path / f"set-{len(list(tmp_path.iterdir()))}"),
        factory,
        designs=[context["design"]],
        usability_threshold=threshold,
        output_root=tmp_path / "budget",
        context=context,
        trained=True,
        **options,
    )
    return destination, _strict_json(destination / "report.json")


def test_the_budget_times_a_trained_run(training_inputs, tmp_path):
    pytest.importorskip("onnxscript")
    run, _, _ = _train(training_inputs, tmp_path, epochs=1)
    destination, report = _trained_budget(run, tmp_path)
    assert [(r["design"], r["runtime"], r["status"]) for r in report["runs"]] == [
        ("w16", "torch-cpu", "ok"),
        ("w16", "onnx-cpu", "ok"),
    ]
    context = report["context"]
    assert (context["run_id"], context["design"]) == (run.name, "w16")
    assert context["run_manifest_sha256"] == _sha(run / "manifest.json")
    assert context["onnx"] is None and context["onnx_sha256"] is None
    (check,) = report["parity"]["checks"]
    assert check["within_tolerance"] and check["max_abs"]["mask"] > 0
    assert any((tmp_path / "cache").iterdir())  # exported, as no file was given
    # the reference has the run's weights, not the seeded ones of an untrained decoder
    _, vehicle, threshold = model.load_mask_run(run)
    factory, used, _ = mask_runtime.trained_model(run, cache_root=tmp_path / "cache")
    x, size = model.model_input(background.decode_full(_items()[0].raw))
    expected = model.torch_forward(vehicle)(x, size)
    actual = factory("w16", "torch-cpu", 1)(x, size)
    assert used == threshold == 0.7
    assert all((a == b).all() for a, b in zip(actual, expected, strict=True))
    for text in (report["caveat"], (destination / "summary.md").read_text()):
        assert "ntrained decoder" not in text


def test_the_budget_times_the_onnx_file_it_is_given(training_inputs, tmp_path):
    pytest.importorskip("onnxscript")
    run, _, _ = _train(training_inputs, tmp_path, epochs=1)
    _, vehicle, _ = model.load_mask_run(run)
    with torch.no_grad():
        for weight in vehicle.mask.parameters():
            weight.mul_(1.05)  # another model, as int8 is
    other = tmp_path / "other.onnx"
    shutil.copy(mask_runtime.export(vehicle, "onnx", cache_root=tmp_path / "elsewhere"), other)
    _, report = _trained_budget(run, tmp_path, onnx=other, runtimes=["onnx-cpu"])
    assert report["context"]["onnx"] == str(other)
    assert report["context"]["onnx_sha256"] == _sha(other)
    assert not (tmp_path / "cache").exists()  # the run itself wasn't exported
    (check,) = report["parity"]["checks"]  # against the run in PyTorch
    assert check["status"] == "ok" and check["within_tolerance"] is False
    assert check["max_abs"]["mask"] > 1e-3 and check["max_abs"]["orientation"] < 1e-4


def test_a_trained_factory_can_be_sent_to_a_fresh_process(training_inputs, tmp_path):
    run, _, _ = _train(training_inputs, tmp_path, epochs=1)
    factory, _, _ = mask_runtime.trained_model(run, onnx=None, cache_root=tmp_path / "cache")
    assert pickle.loads(pickle.dumps(factory)) == factory


def test_unusable_trained_budgets_are_refused(training_inputs, tmp_path):
    smoke, _, _ = _train(training_inputs, tmp_path, smoke_steps=2)
    run, _, _ = _train(training_inputs, tmp_path, epochs=1)
    with pytest.raises(ValueError, match="smoke run"):
        mask_runtime.trained_model(smoke)
    with pytest.raises(FileNotFoundError):
        mask_runtime.trained_model(run, onnx=tmp_path / "missing.onnx")


def test_budget_command_times_a_trained_run(tmp_path, monkeypatch, capsys):
    from huginn.cli import main

    seen = {}

    def fake_model(run, *, onnx, cache_root):
        seen.update(run=run, onnx=onnx)
        return _StubRuntimes(), 0.25, {"design": "w64e"}

    def fake_budget(frozen, factory, **kwargs):
        seen.update(kwargs)
        return tmp_path / "budget" / "id"

    monkeypatch.setattr(mask_runtime, "trained_model", fake_model)
    monkeypatch.setattr(mask_runtime, "budget", fake_budget)
    args = ["vehicles", "mask", "budget", "frozen"]
    assert main([*args, "--run", "run", "--onnx", "int8.onnx", "--runtimes", "onnx-cpu"]) == 0
    assert (seen["run"], seen["onnx"], seen["trained"]) == ("run", "int8.onnx", True)
    assert seen["designs"] == ["w64e"] and seen["runtimes"] == ["onnx-cpu"]
    assert seen["usability_threshold"] == 0.25
    assert main([*args, "--run", "run"]) == 0 and seen["onnx"] is None
    capsys.readouterr()
    for wrong, message in (
        (["--run", "run", "--designs", "w16"], "--designs"),
        (["--usability-run", "run", "--onnx", "int8.onnx"], "--onnx"),
    ):
        assert main([*args, *wrong]) == 1
        assert message in capsys.readouterr().err
    for wrong in ([], ["--run", "run", "--usability-run", "run"]):  # exactly one of the two
        with pytest.raises(SystemExit):
            main([*args, *wrong])


# --- budget on the x86 target ----------------------------------------------------------


def _cpuinfo(vendor, family, model_number, name, flags, processors=2):
    blocks = [
        f"processor\t: {index}\nvendor_id\t: {vendor}\ncpu family\t: {family}\n"
        f"model\t\t: {model_number}\nmodel name\t: {name}\nphysical id\t: 0\n"
        f"core id\t\t: {index // 2}\nflags\t\t: {flags}\n"
        for index in range(processors)
    ]
    return "\n".join(blocks)


ZEN4 = _cpuinfo("AuthenticAMD", 25, 17, "AMD EPYC 9554 64-Core Processor", "fpu avx2 avx512f")


def test_cpu_record_has_model_cores_and_flags_and_recognises_zen4():
    info = mask_runtime.cpu_info(ZEN4)
    assert info["model"] == "AMD EPYC 9554 64-Core Processor"
    assert (info["vendor"], info["family"], info["model_number"]) == ("AuthenticAMD", 25, 17)
    assert info["logical_cpus"] == 2 and info["cores"] == 1  # two threads of one core
    assert info["usable_cpus"] >= 1
    assert info["flags"] == ["avx2", "avx512f", "fpu"]
    assert info["zen4"] is True and info["warning"] is None


@pytest.mark.parametrize(
    "cpuinfo",
    [
        # Zen 3: the same family, no AVX-512
        _cpuinfo("AuthenticAMD", 25, 1, "AMD EPYC 7763 64-Core Processor", "fpu avx2"),
        # Zen 5: a newer family
        _cpuinfo("AuthenticAMD", 26, 2, "AMD EPYC 9575F", "fpu avx2 avx512f"),
        # Intel with AVX-512
        _cpuinfo("GenuineIntel", 6, 143, "Intel Xeon Platinum 8488C", "fpu avx2 avx512f"),
        "",  # an emulator or a host that tells nothing
    ],
)
def test_any_other_cpu_gets_a_warning(cpuinfo):
    info = mask_runtime.cpu_info(cpuinfo)
    assert info["zen4"] is False
    assert info["warning"].startswith("not Zen 4")


def _segmenting_off_by(orientation=0.0, mask=0.0, on_call=None):
    """The colour-segmenting stub, with offsets on the orientation and mask logits; with
    ``on_call``, only on that call."""
    forward, calls = _segmenting(False), [0]

    def shifted(x, size):
        calls[0] += 1
        logits = forward(x, size)
        if on_call is not None and calls[0] != on_call:
            return logits
        return logits[0] + orientation, logits[1], logits[2] + mask

    return shifted


class _ParityRuntimes(_StubRuntimes):
    """onnx-cpu off by 5e-5 everywhere (within 1e-4) for w16, and by 2e-4 on the third image
    only for w32."""

    def __call__(self, design, name, threads):
        if (design, name) == ("w16", "onnx-cpu"):
            return _segmenting_off_by(mask=5e-5)
        if (design, name) == ("w32", "onnx-cpu"):
            return _segmenting_off_by(orientation=2e-4, on_call=3)
        return super().__call__(design, name, threads)


def _parity_budget(tmp_path, designs, **kwargs):
    return mask_runtime.budget(
        _frozen_images(tmp_path),
        _ParityRuntimes(),
        designs=designs,
        runtimes=["onnx-cpu", "torch-cpu"],
        threads=[4, 1],
        usability_threshold=0.5,
        output_root=tmp_path / "budget",
        isolate=False,
        clock=_ticks(),
        warmup=0,
        **kwargs,
    )


def test_every_measured_design_is_checked_against_pytorch_cpu(tmp_path):
    lines = []
    destination = _parity_budget(tmp_path, ["w16", "w32"], log=lines.append)
    parity = _strict_json(destination / "report.json")["parity"]
    assert parity["reference"] == "torch-cpu"
    close, off = parity["checks"]
    pairs = [(check["design"], check["runtime"]) for check in (close, off)]
    assert pairs == [("w16", "onnx-cpu"), ("w32", "onnx-cpu")]  # PyTorch not against itself
    assert close["status"] == "ok" and close["threads"] == 4 and close["images"] == 5
    assert close["max_abs"]["mask"] == pytest.approx(5e-5, rel=0.1)
    assert close["max_abs"]["orientation"] == 0 and close["max_abs"]["usability"] == 0
    assert close["within_tolerance"] is True
    assert off["max_abs"]["orientation"] == pytest.approx(2e-4, rel=0.1)
    assert off["within_tolerance"] is False  # one image is enough
    assert 0 < close["max_alpha"] < 5e-5 and off["max_alpha"] == 0
    assert close["disagreements"] == off["disagreements"] == []
    assert parity["within_tolerance"] is False
    assert any(line.startswith("[parity] w32 × onnx-cpu") for line in lines)
    summary = (destination / "summary.md").read_text(encoding="utf-8")
    assert "## Parity with torch-cpu" in summary
    assert "| w32 | onnx-cpu | 4 | 5 |" in summary and "**no**" in summary


class _ChangedDecisions(_ParityRuntimes):
    """onnx-cpu calls every image right, as an int8 model might on a few."""

    def __call__(self, design, name, threads):
        forward = _segmenting(False)
        if name == "torch-cpu":
            return forward
        return lambda x, size: (np.array([[-9.0, 9.0]], np.float32), *forward(x, size)[1:])


def test_the_budget_lists_the_decisions_that_differ_from_pytorch(tmp_path):
    lines = []
    destination = mask_runtime.budget(
        _frozen_images(tmp_path),
        _ChangedDecisions(),
        designs=["w16"],
        runtimes=["onnx-cpu"],
        threads=[1],
        usability_threshold=0.5,
        output_root=tmp_path / "budget",
        isolate=False,
        log=lines.append,
    )
    (check,) = _strict_json(destination / "report.json")["parity"]["checks"]
    changes = check["disagreements"]
    assert changes and {change["head"] for change in changes} == {"orientation"}
    assert all(change["actual"]["decision"] == "right" for change in changes)
    assert all(change["expected"]["decision"] != "right" for change in changes)
    assert {change["name"] for change in changes} <= {item.name for item in _items()}
    assert f"{len(changes)} changed decisions" in lines[-1]
    summary = (destination / "summary.md").read_text(encoding="utf-8")
    assert f"| **no** | {len(changes)} |" in summary


def test_parity_skips_pairs_that_were_not_measured(tmp_path):
    destination = _parity_budget(tmp_path, ["w16e", "w16"])  # the first fails
    parity = _strict_json(destination / "report.json")["parity"]
    assert [check["design"] for check in parity["checks"]] == ["w16"]
    assert parity["within_tolerance"] is True


class _BrokenReference(_ParityRuntimes):
    def __call__(self, design, name, threads):
        if name == "torch-cpu":  # only parity builds the reference here
            raise RuntimeError(f"no reference in process {os.getpid()}")
        return super().__call__(design, name, threads)


def test_parity_runs_in_its_own_process_and_a_failure_is_recorded(tmp_path):
    destination = mask_runtime.budget(
        _frozen_images(tmp_path),
        _BrokenReference(),
        designs=["w16"],
        runtimes=["onnx-cpu"],
        threads=[1],
        usability_threshold=0.5,
        output_root=tmp_path / "budget",
        timeout=30,
    )
    parity = _strict_json(destination / "report.json")["parity"]
    (check,) = parity["checks"]
    assert check["status"] == "failed" and "no reference in process" in check["error"]
    assert str(os.getpid()) not in check["error"]
    assert parity["within_tolerance"] is False


@pytest.mark.parametrize(("cpuinfo", "warned"), [(ZEN4, False), ("", True)])
def test_budget_report_records_the_cpu_and_warns_off_zen4(tmp_path, monkeypatch, cpuinfo, warned):
    real = mask_runtime.cpu_info
    monkeypatch.setattr(mask_runtime, "cpu_info", lambda: real(cpuinfo))
    destination = _budget(tmp_path, designs=["w16"], runtimes=["torch-cpu"], threads=[1])
    report = _strict_json(destination / "report.json")
    assert report["cpu"] == real(cpuinfo)
    summary = (destination / "summary.md").read_text(encoding="utf-8")
    assert ("**Warning: not Zen 4" in summary) is warned
    assert report["warnings"] == ([report["cpu"]["warning"]] if warned else [])
    if not warned:
        assert "AMD EPYC 9554 64-Core Processor" in summary and "Zen 4: yes" in summary


def test_dockerfile_installs_optional_groups_only_when_asked():
    dockerfile = (Path(__file__).parents[1] / "Dockerfile").read_text()
    assert 'ARG DEPENDENCY_GROUPS=""' in dockerfile
    assert dockerfile.count("${DEPENDENCY_GROUPS:+--group ${DEPENDENCY_GROUPS}}") == 2


def test_without_git_the_revision_comes_from_the_image(monkeypatch):
    from huginn.vehicles import source

    def no_git(*args, **kwargs):
        raise OSError("no git here")

    monkeypatch.setattr(source.subprocess, "check_output", no_git)
    monkeypatch.delenv("HUGINN_CODE_REVISION", raising=False)
    assert source._code_provenance() == {"code_revision": None, "code_dirty": None}
    monkeypatch.setenv("HUGINN_CODE_REVISION", "abc123")
    assert source._code_provenance() == {"code_revision": "abc123", "code_dirty": None}
    dockerfile = (Path(__file__).parents[1] / "Dockerfile").read_text()
    assert "HUGINN_CODE_REVISION=${CODE_REVISION}" in dockerfile
