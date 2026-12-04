"""Offline, generated-image checks for website normalization."""

import json
import socket
import sys
from threading import Event
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw, ImageOps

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
    original_remover = n.create_remover

    def predict(run, image):
        return dict(label="right", scores={"left": 0.01, "right": 0.99}, reason="model_class")

    monkeypatch.setattr(training, "predict", predict)
    monkeypatch.setattr(training, "load_run", lambda run: (None, {"run_id": "test"}))
    monkeypatch.setattr(
        training,
        "predict_loaded",
        lambda model, manifest, path: training.predict(None, path),
        raising=False,
    )
    monkeypatch.setattr(n, "create_remover", lambda model: lambda image: image)
    return original_remover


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


@pytest.mark.parametrize("sequential", [False, True])
@pytest.mark.parametrize("padding", [0, 5])
@pytest.mark.parametrize("corner_alpha", [0, 254])
def test_white_matte_with_partial_alpha_calls_remover_once(
    tmp_path, monkeypatch, fake_models, sequential, padding, corner_alpha
):
    source = tmp_path / "car.png"
    original = Image.new("RGBA", (80, 60), (255, 255, 255, 0))
    original.paste((248, 249, 250, 255), (padding, padding, 80 - padding, 60 - padding))
    # Three white sides are enough; the top need not be a clean white edge.
    original.paste((70, 70, 70, 255), (padding, padding, 80 - padding, padding + 1))
    original.paste((0, 0, 200, 255), (20, 15, 60, 45))
    original.putpixel((padding, padding), (255, 255, 255, corner_alpha))
    original.save(source)
    before = source.read_bytes()
    cutout = vehicle(tmp_path / "cutout.png")
    calls = []

    def remove(image):
        calls.append(image)
        assert image.size == original.size
        assert image.tobytes() == original.tobytes()
        return cutout

    monkeypatch.setattr(n, "create_remover", lambda model: remove)
    result = n.normalize(
        source, run=tmp_path / "run", output=tmp_path / "out", height=22, sequential=sequential
    )
    record = result["images"][0]
    assert record["status"] == "exported"
    assert record["alpha_source"] == "rembg"
    assert len(calls) == 1
    with Image.open(record["output"]) as actual:
        assert actual.tobytes() == cutout.crop((6, 3, 34, 25)).tobytes()
    assert source.read_bytes() == before


@pytest.mark.parametrize("kind", ["white_car", "soft_white", "two_white_sides"])
def test_usable_alpha_is_preserved_without_removal(tmp_path, kind):
    source = tmp_path / "car.png"
    original = Image.new("RGBA", (80, 60), (255, 255, 255, 0))
    draw = ImageDraw.Draw(original)
    draw.ellipse((10, 10, 70, 45), fill="white")
    draw.ellipse((15, 40, 65, 53), fill=(0, 0, 0, 64))
    if kind == "soft_white":
        # Bright, visible soft pixels are not an opaque background rectangle.
        original.paste((255, 255, 255, 128), (0, 0, 80, 5))
    elif kind == "two_white_sides":
        original.paste("white", (0, 0, 80, 1))
        original.paste("white", (0, 59, 80, 60))
    original.save(source)

    def remove(image):
        pytest.fail("usable alpha/shadow should bypass background removal")

    actual, alpha_source = n.prepare_cutout(source, remove)
    left, top, right, bottom = original.getchannel("A").getbbox()
    expected = original.crop(
        (max(0, left - 2), max(0, top - 2), min(80, right + 2), min(60, bottom + 2))
    )
    assert alpha_source == "existing"
    assert actual.tobytes() == expected.tobytes()
    assert 64 in actual.getchannel("A").tobytes()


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


@pytest.mark.parametrize("sequential", [False, True])
def test_batch_paths_limits_outcomes_and_model_reuse(
    tmp_path, monkeypatch, fake_models, sequential
):
    source = tmp_path / "inputs"
    source.mkdir()
    Image.new("RGB", (40, 30), "red").save(source / "a.jpg")
    Image.new("RGB", (40, 30), "blue").save(source / "a.png")
    (source / "nested").mkdir()
    vehicle(source / "nested/b.png")
    (source / "nested/c.png").write_bytes(b"corrupt")
    vehicle(source / "z.png")
    (source / "ignored.txt").write_text("not an image")
    loads, sessions = [], []
    calls = []

    def load(run):
        loads.append(run)
        return object(), {"run_id": "test"}

    def predict(model, manifest, path):
        calls.append(path.relative_to(source).as_posix())
        return dict(
            label="unknown" if path.name == "b.png" else "right",
            scores={"left": 0.1, "right": 0.9},
            reason="test",
        )

    def new_session(model, **kwargs):
        sessions.append(model)
        return object()

    # Exercise the real lazy-remover wrapper without importing/downloading rembg.
    monkeypatch.setattr(n, "create_remover", fake_models)
    monkeypatch.setattr(training, "load_run", load)
    monkeypatch.setattr(training, "predict_loaded", predict, raising=False)
    monkeypatch.setitem(
        sys.modules,
        "rembg",
        SimpleNamespace(new_session=new_session, remove=lambda image, **kwargs: image),
    )
    result = n.normalize(
        source, run=tmp_path / "run", output=tmp_path / "out", limit=4, sequential=sequential
    )
    assert len(loads) == 1
    assert sessions == ["u2net"]
    assert calls == ["a.jpg", "a.png", "nested/b.png", "nested/c.png"]
    assert [r["status"] for r in result["images"]] == ["exported", "exported", "skipped", "error"]
    assert (tmp_path / "out/a.jpg.png").exists()
    assert (tmp_path / "out/a.png.png").exists()
    assert not (tmp_path / "out/nested/b.png.png").exists()
    assert result["timing"]["attempted"] == 4
    assert result["timing"]["errors"] == 1


@pytest.mark.parametrize("label", ["right", "unknown", "error"])
def test_parallel_branches_overlap_and_join(tmp_path, monkeypatch, fake_models, label):
    source = tmp_path / "car.png"
    vehicle(source)
    classify_started, cutout_started, cutout_finished = Event(), Event(), Event()
    original_cutout = n.prepare_cutout

    def predict(*args):
        classify_started.set()
        assert cutout_started.wait(5), "cutout branch did not start concurrently"
        if label == "error":
            raise ValueError("bad classifier input")
        return dict(label=label, scores={"left": 0.1, "right": 0.9}, reason="test")

    def prepare(*args):
        cutout_started.set()
        assert classify_started.wait(5), "classification branch did not start concurrently"
        result = original_cutout(*args)
        cutout_finished.set()
        return result

    monkeypatch.setattr(training, "predict_loaded", predict, raising=False)
    monkeypatch.setattr(n, "prepare_cutout", prepare)
    result = n.normalize(source, run=tmp_path / "run", output=tmp_path / "out")
    assert cutout_finished.is_set()
    assert (
        result["images"][0]["status"]
        == {"right": "exported", "unknown": "skipped", "error": "error"}[label]
    )


def test_sequential_unknown_does_not_prepare_background(tmp_path, monkeypatch, fake_models):
    source = tmp_path / "car.png"
    vehicle(source)
    monkeypatch.setattr(
        training,
        "predict_loaded",
        lambda *a: dict(label="unknown", scores={"left": 0.5, "right": 0.5}, reason="score_tie"),
        raising=False,
    )
    monkeypatch.setattr(n, "prepare_cutout", lambda *a: pytest.fail("unnecessary cutout"))
    result = n.normalize(source, run=tmp_path / "run", output=tmp_path / "out", sequential=True)
    assert result["images"][0]["status"] == "skipped"
    assert result["timing"]["per_image_seconds"] == dict(mean=None, min=None, max=None)


def test_timing_uses_wall_time_and_successes_only(tmp_path, monkeypatch, fake_models):
    source = tmp_path / "inputs"
    source.mkdir()
    for name in ("a.png", "b.png", "c.png"):
        vehicle(source / name)
    (source / "d.png").write_bytes(b"corrupt")

    def predict(model, manifest, path):
        return dict(
            label="unknown" if path.name == "c.png" else "right",
            scores={"left": 0.1, "right": 0.9},
            reason="test",
        )

    monkeypatch.setattr(training, "predict_loaded", predict, raising=False)
    times = iter([0, 10, 12, 20, 24, 30, 31, 40, 43, 50])
    monkeypatch.setattr(n, "perf_counter", lambda: next(times), raising=False)
    result = n.normalize(source, run=tmp_path / "run", output=tmp_path / "out")
    assert [r["elapsed_seconds"] for r in result["images"]] == [2, 4, 1, 3]
    assert result["timing"] == dict(
        attempted=4,
        exported=2,
        skipped=1,
        errors=1,
        per_image_seconds=dict(mean=3, min=2, max=4),
        total_seconds=50,
    )
    disk = json.loads((tmp_path / "out/manifest.json").read_text())
    assert disk["mode"] == "parallel"
    assert disk["images"] == result["images"]


@pytest.mark.parametrize("reserved", [True, False])
def test_destination_namespace_conflicts_abort_before_output(tmp_path, fake_models, reserved):
    source = tmp_path / "inputs"
    source.mkdir()
    if reserved:
        folder = source / "manifest.json"
    else:
        vehicle(source / "car.png")
        folder = source / "car.png.png"
    folder.mkdir()
    vehicle(folder / "nested.png")
    with pytest.raises(ValueError, match="output.*conflict"):
        n.normalize(source, run=tmp_path / "run", output=tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("sequential", [False, True])
def test_cutout_error_keeps_successful_prediction(tmp_path, fake_models, sequential):
    source = tmp_path / "empty.png"
    Image.new("RGBA", (20, 20)).save(source)
    result = n.normalize(
        source, run=tmp_path / "run", output=tmp_path / "out", sequential=sequential
    )
    record = result["images"][0]
    assert record["status"] == "error"
    assert "empty foreground mask" in record["reason"]
    assert record["label"] == "right"
    assert record["scores"] == {"left": 0.01, "right": 0.99}


def test_setup_failure_aborts_before_output(tmp_path, monkeypatch, fake_models):
    source = tmp_path / "car.png"
    vehicle(source)

    def fail(run):
        raise ValueError("invalid run")

    monkeypatch.setattr(training, "load_run", fail)
    with pytest.raises(ValueError, match="invalid run"):
        n.normalize(source, run=tmp_path / "run", output=tmp_path / "out")
    assert not (tmp_path / "out").exists()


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


@pytest.fixture
def shadow_models(monkeypatch, fake_models):
    sessions, seen = [], []
    mask = Image.new("L", (160, 100))
    ImageDraw.Draw(mask).rectangle((30, 20, 130, 73), fill=255)

    def new_session(model, **kwargs):
        sessions.append((model, kwargs))
        return "shared"

    def remove(image, *, session, only_mask=False):
        assert session == "shared" and only_mask
        seen.append(image.copy())
        return mask.copy()

    monkeypatch.setattr(n, "create_remover", fake_models)
    monkeypatch.setitem(
        sys.modules, "rembg", SimpleNamespace(new_session=new_session, remove=remove)
    )
    return sessions, seen


def shadow_source(path, kind="opaque"):
    colour = (0, 0, 0, 0) if kind == "alpha" else "white"
    image = Image.new("RGBA", (160, 100), colour)
    draw = ImageDraw.Draw(image)
    draw.ellipse(
        (25, 68, 140, 91),
        fill=(0, 0, 0, 96) if kind == "alpha" else (160, 160, 160, 255),
    )
    draw.rectangle((30, 20, 130, 73), fill=(220, 30, 30, 255))
    if kind == "matte":
        image.putpixel((0, 0), (255, 255, 255, 0))
    image.save(path)
    return image


@pytest.mark.parametrize("sequential", [False, True])
@pytest.mark.parametrize("kind", ["opaque", "alpha", "matte"])
def test_auto_shadow_original_mask_routing_and_manifest(
    tmp_path, monkeypatch, shadow_models, sequential, kind
):
    source = tmp_path / "car.png"
    original = shadow_source(source, kind)
    before = source.read_bytes()
    classified = []

    def predict(model, manifest, path):
        assert path == source and path.read_bytes() == before
        classified.append(path)
        return dict(label="left", scores={"left": 0.9, "right": 0.1}, reason="test")

    monkeypatch.setattr(training, "predict_loaded", predict)
    result = n.normalize(
        source,
        run=tmp_path / "run",
        output=tmp_path / "out",
        shadow_mode="auto",
        sequential=sequential,
    )
    record = result["images"][0]
    expected_decision = "preserved" if kind == "alpha" else "candidate"
    assert record["status"] == "exported" and record["flipped"]
    assert record["shadow"]["decision"] == expected_decision
    assert record["shadow"]["algorithm_version"] == 1
    assert result["shadow_mode"] == "auto"
    assert result["shadow_counts"][expected_decision] == 1
    assert result["shadow_counts"]["not_evaluated"] == 0
    assert classified == [source] and source.read_bytes() == before
    sessions, seen = shadow_models
    assert sessions == [("u2net", {"providers": ["CPUExecutionProvider"]})]
    assert len(seen) == 1 and seen[0].size == original.size
    if kind == "alpha":
        expected = Image.alpha_composite(Image.new("RGBA", original.size, "white"), original)
        assert seen[0].tobytes() == expected.convert("RGB").tobytes()
        assert record["alpha_source"] == "existing"
        n.export_image(n.prepare_cutout(source, None)[0], "left", 200, tmp_path / "expected.png")
        with Image.open(tmp_path / "expected.png") as a, Image.open(record["output"]) as b:
            assert a.tobytes() == b.tobytes() and a.size == b.size
    else:
        assert seen[0].tobytes() == original.tobytes()
        assert record["alpha_source"] == "rembg"
    with Image.open(record["output"]) as exported:
        assert exported.height == 200 and exported.mode == "RGBA"
        assert any(0 < a < 255 for a in exported.getchannel("A").tobytes())
    disk = json.loads((tmp_path / "out/manifest.json").read_text())
    assert disk["shadow_counts"] == result["shadow_counts"]
    assert disk["images"] == result["images"]


@pytest.mark.parametrize("sequential", [False, True])
def test_auto_shadow_rejection_continues_batch_without_baseline_fallback(
    tmp_path, shadow_models, sequential
):
    source = tmp_path / "inputs"
    source.mkdir()
    Image.new("RGBA", (160, 100), "#808080").save(source / "a.png")
    shadow_source(source / "b.png")
    result = n.normalize(
        source,
        run=tmp_path / "run",
        output=tmp_path / "out",
        shadow_mode="auto",
        sequential=sequential,
    )
    rejected, exported = result["images"]
    assert rejected["status"] == "skipped" and rejected["output"] is None
    assert rejected["shadow"]["decision"] == "rejected"
    assert rejected["reason"] == rejected["shadow"]["reason"]
    assert rejected["label"] == "right" and rejected["scores"]
    assert not (tmp_path / "out/a.png.png").exists()
    assert exported["status"] == "exported"
    assert result["timing"]["skipped"] == 1 and result["timing"]["errors"] == 0
    assert result["shadow_counts"] == dict(candidate=1, preserved=0, rejected=1, not_evaluated=0)
    assert len(shadow_models[0]) == 1 and len(shadow_models[1]) == 2


def test_auto_cli_rejected_images_are_nonzero_and_summary_is_explicit(
    tmp_path, shadow_models, capsys
):
    source = tmp_path / "grey.png"
    Image.new("RGBA", (160, 100), "grey").save(source)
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
                "--shadow-mode",
                "auto",
            ]
        )
        == 1
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["shadow_mode"] == "auto"
    assert summary["shadow_counts"]["rejected"] == 1
    assert "first evaluated image" in summary["note"]


def test_invalid_shadow_mode_aborts_before_output_or_model_loading(tmp_path, monkeypatch):
    source = tmp_path / "car.png"
    shadow_source(source)
    monkeypatch.setattr(training, "load_run", lambda *a: pytest.fail("model loaded"))
    with pytest.raises(ValueError, match="shadow_mode"):
        n.normalize(source, run=tmp_path / "run", output=tmp_path / "out", shadow_mode="guess")
    assert not (tmp_path / "out").exists()


def test_auto_large_image_requires_review_before_mask_inference(
    tmp_path, monkeypatch, shadow_models
):
    from huginn.vehicles import shadows

    source = tmp_path / "car.png"
    shadow_source(source)
    monkeypatch.setattr(shadows, "MAX_ANALYSIS_PIXELS", 100)
    result = n.normalize(source, run=tmp_path / "run", output=tmp_path / "out", shadow_mode="auto")
    assert result["images"][0]["shadow"]["decision"] == "rejected"
    assert "pixels" in result["images"][0]["reason"]
    assert shadow_models == ([], [])


@pytest.mark.parametrize("sequential", [False, True])
def test_auto_unknown_orientation_skips_and_joins_background(
    tmp_path, monkeypatch, shadow_models, sequential
):
    source = tmp_path / "car.png"
    shadow_source(source)
    classifier_started, background_started, background_done = Event(), Event(), Event()
    original_prepare = n.prepare_shadow_cutout

    def predict(*args):
        classifier_started.set()
        if not sequential:
            assert background_started.wait(5)
        return dict(label="unknown", scores={"left": 0.5, "right": 0.5}, reason="score_tie")

    def prepare(*args):
        background_started.set()
        assert classifier_started.wait(5)
        value = original_prepare(*args)
        background_done.set()
        return value

    monkeypatch.setattr(training, "predict_loaded", predict)
    monkeypatch.setattr(n, "prepare_shadow_cutout", prepare)
    result = n.normalize(
        source,
        run=tmp_path / "run",
        output=tmp_path / "out",
        shadow_mode="auto",
        sequential=sequential,
    )
    assert result["images"][0]["status"] == "skipped"
    assert result["shadow_counts"] == dict(candidate=0, preserved=0, rejected=0, not_evaluated=1)
    assert background_done.is_set() is not sequential


def test_auto_modes_match_and_cli_success_is_zero(tmp_path, shadow_models, capsys):
    source = tmp_path / "car.png"
    shadow_source(source)
    results = [
        n.normalize(
            source,
            run=tmp_path / "run",
            output=tmp_path / name,
            shadow_mode="auto",
            sequential=sequential,
        )
        for name, sequential in (("parallel", False), ("sequential", True))
    ]
    with (
        Image.open(results[0]["images"][0]["output"]) as a,
        Image.open(results[1]["images"][0]["output"]) as b,
    ):
        assert a.size == b.size and a.tobytes() == b.tobytes()
    assert results[0]["shadow_counts"] == results[1]["shadow_counts"]
    assert (
        main(
            [
                "vehicles",
                "normalize",
                str(source),
                "--run",
                str(tmp_path / "run"),
                "--output",
                str(tmp_path / "cli"),
                "--shadow-mode",
                "auto",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["shadow_counts"]["candidate"] == 1


def test_auto_model_setup_failure_aborts_and_bad_mask_retains_prediction(
    tmp_path, monkeypatch, shadow_models
):
    source = tmp_path / "car.png"
    shadow_source(source)
    import rembg

    def fail(*args, **kwargs):
        raise OSError("missing weights")

    monkeypatch.setattr(rembg, "new_session", fail)
    with pytest.raises(n.ModelSetupError, match="missing weights"):
        n.normalize(source, run=tmp_path / "run", output=tmp_path / "out", shadow_mode="auto")
    monkeypatch.setattr(rembg, "new_session", lambda *a, **k: "shared")
    monkeypatch.setattr(rembg, "remove", lambda *a, **k: Image.new("RGB", (2, 2)))
    result = n.normalize(source, run=tmp_path / "run", output=tmp_path / "out2", shadow_mode="auto")
    row = result["images"][0]
    assert row["status"] == "error" and row["label"] == "right"
    assert "mask" in row["reason"]
