"""Offline contracts for vehicle background removal and its evaluation tooling."""

import io
import sys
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
