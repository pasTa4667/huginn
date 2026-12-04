"""Offline synthetic contracts for automatic observed-shadow extraction."""

import numpy as np
import pytest
from PIL import Image, ImageDraw

from huginn.vehicles import shadows


def scene(background="white", transparent=False):
    image = Image.new("RGBA", (160, 100), (0, 0, 0, 0) if transparent else background)
    draw = ImageDraw.Draw(image)
    fill = (0, 0, 0, 96) if transparent else (160, 160, 160, 255)
    draw.ellipse((25, 68, 140, 91), fill=fill)
    draw.rectangle((30, 20, 130, 73), fill=(220, 30, 30, 255))
    mask = Image.new("L", image.size)
    ImageDraw.Draw(mask).rectangle((30, 20, 130, 73), fill=255)
    return image, mask


def recover(source, mask):
    return shadows.recover_shadow(
        source, mask, existing_alpha=source.getchannel("A").getextrema()[0] < 255
    )


def test_automatic_ground_follows_body_not_canvas_padding():
    mask = Image.new("L", (160, 100))
    ImageDraw.Draw(mask).polygon([(30, 20), (130, 20), (130, 80), (30, 65)], fill=255)
    ground, metadata = shadows._ground_region(mask)
    assert ground[30, 80] == 0
    assert ground[82, 80] > 0.9
    assert metadata["slope"] > 0.05
    assert ground[65, 50] > ground[65, 115]


def test_white_floor_becomes_soft_shadow_and_body_is_unchanged():
    source, mask = scene()
    before, mask_before = source.tobytes(), mask.tobytes()
    result, info = recover(source, mask)
    assert info["decision"] == "candidate"
    assert info["algorithm_version"] == 1
    assert result.getpixel((20, 85))[3] == 0
    assert 20 < result.getpixel((80, 85))[3] < 200
    assert result.getpixel((80, 50)) == source.getpixel((80, 50))
    assert source.tobytes() == before and mask.tobytes() == mask_before
    assert set(np.asarray(result)[..., 3].ravel()) - {0, 255}
    for colour in ("white", "#17181c", "#0055cc"):
        background = Image.new("RGBA", source.size, colour)
        actual = np.asarray(Image.alpha_composite(background, result))
        outside = np.asarray(mask) == 0
        assert np.all(actual[..., :3][outside] <= np.asarray(background)[..., :3][outside])


def test_clean_existing_alpha_is_preserved_exactly():
    source, mask = scene(transparent=True)
    result, info = recover(source, mask)
    assert info["decision"] == "preserved"
    assert result.tobytes() == source.tobytes()
    assert 96 in result.getchannel("A").tobytes()


@pytest.mark.parametrize("background", ["#808080", "#e0e0ff"])
def test_unsupported_background_is_rejected(background):
    source, mask = scene(background)
    result, info = recover(source, mask)
    assert result is None
    assert info["decision"] == "rejected"
    assert info["reason"]


def test_checkerboard_and_empty_mask_are_rejected():
    source, mask = scene()
    data = np.asarray(source).copy()
    yy, xx = np.indices(data.shape[:2])
    outside = np.asarray(mask) == 0
    data[outside & ((xx // 6 + yy // 6) % 2 == 0)] = (160, 160, 160, 255)
    result, info = recover(Image.fromarray(data), mask)
    assert result is None and info["decision"] == "rejected"
    result, info = recover(source, Image.new("L", source.size))
    assert result is None and info["decision"] == "rejected"
    assert "foreground" in info["reason"]


def test_shadow_at_bottom_border_does_not_invalidate_background():
    source, mask = scene()
    ImageDraw.Draw(source).ellipse((0, 68, 159, 110), fill=(175, 175, 175, 255))
    ImageDraw.Draw(source).rectangle((30, 20, 130, 73), fill=(220, 30, 30, 255))
    result, info = recover(source, mask)
    assert info["decision"] == "candidate"
    assert result.getpixel((80, 85))[3] > 30


def test_existing_white_oval_removed_without_deleting_body_or_hidden_rgb_leak():
    source, mask = scene(transparent=True)
    data = np.asarray(source).copy()
    shadow = (data[..., 3] > 0) & (np.asarray(mask) == 0)
    data[shadow, :3] = 180
    data[shadow, 3] = 255
    source = Image.fromarray(data)
    ImageDraw.Draw(source).rectangle((28, 76, 48, 85), fill="white")
    result, info = recover(source, mask)
    assert info["decision"] == "candidate"
    assert result.getpixel((40, 80))[3] == 0
    assert result.getpixel((80, 50)) == source.getpixel((80, 50))
    transparent = np.asarray(source)[..., 3] == 0
    assert np.all(np.asarray(result)[..., 3][transparent] == 0)


def test_fragmented_body_requires_review():
    source, mask = scene()
    ImageDraw.Draw(mask).rectangle((2, 20, 22, 73), fill=255)
    result, info = recover(source, mask)
    assert result is None and info["decision"] == "rejected"
    assert "fragmented" in info["reason"]


def test_native_analysis_limit_rejects_before_allocating_large_arrays(monkeypatch):
    source, mask = scene()
    monkeypatch.setattr(shadows, "MAX_ANALYSIS_PIXELS", 100)
    result, info = recover(source, mask)
    assert result is None and info["decision"] == "rejected"
    assert "pixels" in info["reason"]


@pytest.mark.parametrize("wrong", [Image.new("L", (2, 2)), Image.new("RGB", (160, 100))])
def test_invalid_mask_contract_is_an_error_not_an_eligible_cutout(wrong):
    source, _ = scene()
    with pytest.raises(ValueError, match="mask"):
        recover(source, wrong)
