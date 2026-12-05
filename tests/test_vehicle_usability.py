"""Offline contracts for vehicle image usability: taxonomy, signals, review, model."""

import io

import pytest
from PIL import Image, ImageDraw, ImageFilter

from huginn.vehicles import usability_data as data


def _jpeg(image: Image.Image, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer)


def _scene(size=(300, 160)) -> Image.Image:
    """A vehicle-like opaque drawing with sharp edges on white."""
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 50, 260, 120), fill=(180, 20, 20))
    draw.ellipse((60, 100, 110, 150), fill="black")
    draw.ellipse((190, 100, 240, 150), fill="black")
    for x in range(50, 250, 12):
        draw.line((x, 55, x + 6, 115), fill=(250, 250, 250), width=2)
    return image


def test_taxonomy():
    assert data.REASONS == ("multiple_vehicles", "no_vehicle", "cut_off", "too_small", "artifacts")
    assert data.OUTPUTS == (*data.REASONS, "unusable")
    assert data.REVIEW_REASONS == (*data.REASONS, "other")
    assert data.LABELS == ("usable", "unusable")


def test_edge_touch_left_right_only():
    assert data.edge_touch([0.5, 10, 100, 50], (200, 80)) == ("left",)
    assert data.edge_touch([20, 10, 199, 50], (200, 80)) == ("right",)
    assert data.edge_touch([1, 0, 199, 80], (200, 80)) == ("left", "right")
    assert data.edge_touch([20, 0, 150, 80], (200, 80)) == ()  # top/bottom do not count


def test_edge_contact_measures_body_on_the_touched_edge():
    sliced = Image.new("RGB", (100, 60), "white")
    ImageDraw.Draw(sliced).rectangle((0, 10, 70, 49), fill="red")  # body cut by the left edge
    assert data.edge_contact(sliced, [0, 10, 70, 50]) == pytest.approx(1.0)
    tight = Image.new("RGB", (100, 60), "white")
    ImageDraw.Draw(tight).rectangle((0, 40, 3, 43), fill="red")  # only a bumper tip touches
    ImageDraw.Draw(tight).rectangle((4, 10, 70, 49), fill="red")
    assert data.edge_contact(tight, [0, 10, 70, 50]) == pytest.approx(0.1)
    transparent = Image.new("RGBA", (100, 60), (200, 0, 0, 0))
    assert data.edge_contact(transparent, [0, 10, 70, 50]) == 0.0
    assert data.edge_contact(sliced, [20, 10, 70, 50]) == 0.0  # no side touched


@pytest.mark.parametrize(("width", "small"), [(119.9, True), (120, False), (300, False)])
def test_too_small(width, small):
    assert data.too_small([10, 10, 10 + width, 80]) is small


def test_jpeg_quality_estimate():
    image = _scene()
    low, high = data.jpeg_quality(_jpeg(image, 10)), data.jpeg_quality(_jpeg(image, 90))
    assert low == pytest.approx(10, abs=2)
    assert high == pytest.approx(90, abs=2)
    assert data.jpeg_quality(image) is None


def test_blur_score_drops_when_blurred():
    image = _scene()
    sharp = data.blur_score(image)
    blurred = data.blur_score(image.filter(ImageFilter.GaussianBlur(4)))
    assert blurred < data.BLUR_THRESHOLD < sharp
    assert data.blur_score(image, [40, 50, 260, 150]) > data.blur_score(image)  # box crop
    assert data.blur_score(Image.new("RGB", (50, 50), "white")) == 0.0


def test_mining_flags():
    box = [0, 10, 200, 90]
    sharp = dict(contact=0.0, quality=90, blur=1000.0)
    assert data.mining_flags((400, 100), box, **sharp) == []
    assert data.mining_flags((400, 100), box, **{**sharp, "contact": 0.5}) == ["cut_off"]
    assert data.mining_flags((400, 100), [0, 0, 100, 50], **sharp) == ["too_small"]
    assert data.mining_flags((100, 60), None, **sharp) == ["too_small"]  # tiny source
    assert data.mining_flags((400, 100), box, **{**sharp, "quality": 20}) == ["artifacts"]
    assert data.mining_flags((400, 100), box, **{**sharp, "blur": 10.0}) == ["artifacts"]
    assert data.mining_flags((400, 100), None, contact=0.0, quality=None, blur=1000.0) == []
