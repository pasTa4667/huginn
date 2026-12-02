"""Offline, generated-image checks for website normalization."""

import json
import socket
import sys
from types import SimpleNamespace

import pytest
from PIL import Image, ImageOps

from huginn.cli import main
from huginn.vehicles import normalization as n
from huginn.vehicles import training


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("unexpected network access")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)


def vehicle(path):
    image = Image.new("RGBA", (40, 30))
    image.paste((255, 0, 0, 255), (10, 5, 20, 20))
    image.paste((0, 0, 255, 255), (20, 5, 30, 20))
    image.paste((0, 0, 0, 64), (8, 20, 32, 23))
    image.save(path)
    return image


@pytest.fixture
def fake_models(monkeypatch):
    def predict(run, image):
        return dict(label="right", scores={"left": 0.01, "right": 0.99}, reason="model_class")

    monkeypatch.setattr(training, "predict", predict)
    monkeypatch.setattr(n, "create_remover", lambda model: lambda image: image)


@pytest.mark.parametrize("label", ["left", "right", "unknown"])
def test_single_cli_original_alpha_shadow_and_flip(tmp_path, monkeypatch, fake_models, label):
    source = tmp_path / "car.png"
    original = vehicle(source)
    before = source.read_bytes()
    output = tmp_path / "output"

    def predict(run, image):
        assert image == source
        assert image.read_bytes() == before
        return dict(label=label, scores={"left": 0.7, "right": 0.3}, reason="test")

    monkeypatch.setattr(training, "predict", predict)
    monkeypatch.setattr(n, "create_remover", lambda model: lambda image: pytest.fail("alpha lost"))
    assert (
        main(
            [
                "vehicles",
                "normalize",
                str(source),
                "--run",
                str(tmp_path / "run"),
                "--output",
                str(output),
                "--height",
                "22",
            ]
        )
        == 0
    )
    manifest = json.loads((output / "manifest.json").read_text())
    record = manifest["images"][0]
    assert record["label"] == label
    if label == "unknown":
        assert record["status"] == "skipped"
        assert not list(output.glob("*.png"))
    else:
        # Alpha bounds (8, 5, 32, 23), plus two pixels of margin.
        expected = original.crop((6, 3, 34, 25))
        if label == "left":
            expected = ImageOps.mirror(expected)
        with Image.open(output / "car.png.png") as actual:
            assert actual.size == (28, 22)
            assert actual.mode == "RGBA"
            assert actual.tobytes() == expected.tobytes()
            assert 64 in actual.getchannel("A").tobytes()
        assert record["alpha_source"] == "existing"
        assert record["flipped"] == (label == "left")
    assert source.read_bytes() == before


def test_opaque_calls_remover_full_resolution(tmp_path, monkeypatch, fake_models):
    source = tmp_path / "car.jpg"
    Image.new("RGB", (900, 600), "white").save(source)
    seen = []

    def remove(image):
        seen.append((image.size, image.mode))
        cutout = Image.new("RGBA", image.size)
        cutout.paste((255, 0, 0, 255), (100, 100, 800, 500))
        return cutout

    monkeypatch.setattr(n, "create_remover", lambda model: remove)
    n.normalize(source, run=tmp_path / "run", output=tmp_path / "out")
    assert seen == [((900, 600), "RGBA")]
    with Image.open(tmp_path / "out/car.jpg.png") as image:
        assert image.size == (349, 200)
        # Lanczos may blend the two-pixel margin when downsampling.
        assert image.getchannel("A").getextrema()[0] < 5
        assert image.getchannel("A").getextrema()[1] == 255


def test_exif_applied_before_removal(tmp_path, monkeypatch, fake_models):
    source = tmp_path / "car.jpg"
    image = Image.new("RGB", (60, 30), "red")
    exif = image.getexif()
    exif[274] = 6
    image.save(source, exif=exif)

    def remove(image):
        assert image.size == (30, 60)
        assert image.getexif().get(274) is None
        return image

    monkeypatch.setattr(n, "create_remover", lambda model: remove)
    n.normalize(source, run=tmp_path / "run", output=tmp_path / "out")
    with Image.open(tmp_path / "out/car.jpg.png") as actual:
        assert actual.size == (100, 200)


@pytest.mark.parametrize("kind", ["corrupt", "empty", "multiframe", "oversized"])
def test_bad_image_recorded_without_export(tmp_path, monkeypatch, fake_models, kind):
    source = tmp_path / "car.png"
    if kind == "corrupt":
        source.write_bytes(b"not an image")
    elif kind == "multiframe":
        Image.new("RGBA", (5, 5), "red").save(
            source, save_all=True, append_images=[Image.new("RGBA", (5, 5), "blue")]
        )
    else:
        Image.new("RGBA", (5, 5)).save(source)
    if kind == "oversized":
        monkeypatch.setattr(n, "MAX_PIXELS", 20)
    result = n.normalize(source, run=tmp_path / "run", output=tmp_path / "out")
    assert result["images"][0]["status"] == "error"
    assert not list((tmp_path / "out").glob("*.png"))


def test_output_protection_and_invalid_options(tmp_path, fake_models):
    source = tmp_path / "car.png"
    vehicle(source)
    output = tmp_path / "out"
    output.mkdir()
    (output / "keep.txt").write_text("keep")
    for options in [
        dict(output=output),
        dict(output=source.parent),
        dict(output=tmp_path / "fresh", height=0),
        dict(output=tmp_path / "fresh", model="withoutbg"),
    ]:
        with pytest.raises(ValueError):
            n.normalize(source, run=tmp_path / "run", **options)
    assert (output / "keep.txt").read_text() == "keep"
    assert not (tmp_path / "fresh").exists()


def test_remover_is_lazy_reuses_explicit_local_cpu_session(monkeypatch):
    sessions = []
    token = object()

    def new_session(model, **kwargs):
        sessions.append((model, kwargs))
        return token

    def remove(image, *, session):
        assert session is token
        return image

    monkeypatch.setitem(
        sys.modules, "rembg", SimpleNamespace(new_session=new_session, remove=remove)
    )
    remover = n.create_remover("u2net")
    assert sessions == []
    image = Image.new("RGBA", (2, 2))
    assert remover(image) is image
    assert remover(image) is image
    assert sessions == [("u2net", {"providers": ["CPUExecutionProvider"]})]


def test_remover_setup_failure_aborts(monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("weight unavailable")

    monkeypatch.setitem(sys.modules, "rembg", SimpleNamespace(new_session=fail, remove=fail))
    with pytest.raises(n.ModelSetupError, match="weight unavailable"):
        n.create_remover("u2net")(Image.new("RGBA", (2, 2)))


def test_cli_returns_nonzero_on_image_error(tmp_path, fake_models):
    source = tmp_path / "car.png"
    source.write_bytes(b"bad")
    assert (
        main(
            [
                "vehicles",
                "normalize",
                str(source),
                "--run",
                str(tmp_path / "run"),
                "--output",
                str(tmp_path / "out"),
            ]
        )
        == 1
    )
