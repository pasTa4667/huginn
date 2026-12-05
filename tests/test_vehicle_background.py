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
