import hashlib
import json
import shutil
import socket

import pytest
import torch
from PIL import Image
from torch import nn

from kobalos.cli import main
from kobalos.vehicles import training as t


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.BatchNorm2d(3), nn.Flatten())
        self.fc = nn.Linear(3, 3)

    def forward(self, x):
        return self.fc(self.features(x))


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(socket.socket, "connect", lambda *_: pytest.fail("network access"))


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    root = tmp_path / "dataset"
    (root / "images").mkdir(parents=True)
    (root / "manifest.json").write_text("{}")
    rows, splits = [], {}
    for split, n in [("train", 36), ("validation", 6), ("test", 3)]:
        splits[split] = []
        for i in range(n):
            name = f"{split}{i}.png"
            path = root / "images" / name
            if split != "test":
                Image.new("RGB", (8, 3), (30, 40 + i, 50)).save(path)
            rows.append(
                dict(
                    path=name,
                    image_id=name,
                    label=t.CLASS_ORDER[i % 3],
                    sha256=hashlib.sha256(path.read_bytes() if path.exists() else b"").hexdigest(),
                )
            )
            splits[split].append(name)
    monkeypatch.setattr(
        t,
        "load_dataset",
        lambda _: dict(path=root, examples=rows, splits=splits, manifest={"dataset_id": "fixture"}),
    )
    monkeypatch.setattr(t, "_initial_model", Tiny)
    monkeypatch.setattr(t, "_empty_model", Tiny)
    return root


@pytest.mark.parametrize(
    "scores,expected",
    [
        ([0.60, 0.2, 0.2], ("left", "model_class")),
        ([0.2, 0.61, 0.19], ("right", "model_class")),
        ([0.19, 0.2, 0.61], ("unknown", "model_class")),
        ([0.3, 0.31, 0.39], ("unknown", "low_confidence")),
        ([0.49, 0.49, 0.02], ("unknown", "score_tie")),
    ],
)
def test_decision(scores, expected):
    assert t.decide(scores) == expected


@pytest.mark.parametrize(
    "scores", [[float("nan"), 0, 1], [float("inf"), 0, 1], [1.1, 0, -0.1], [0.1, 0.1, 0.1], [1]]
)
def test_invalid_scores(scores):
    with pytest.raises(ValueError):
        t.decide(scores)


def test_wheel_install_checks_project_lock_before_training(dataset, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        t, "__file__", str(tmp_path / "prefix/site-packages/kobalos/vehicles/training.py")
    )
    monkeypatch.setattr(
        t, "_initial_model", lambda: pytest.fail("initialized without lockfile provenance")
    )
    with pytest.raises(ValueError, match=r"uv\.lock"):
        t.train_dataset(dataset, approve_checkpoint_b=True, output_root=tmp_path / "runs")
    monkeypatch.setattr(t, "_initial_model", Tiny)
    (tmp_path / "uv.lock").write_bytes(b"fixture lock")
    run = t.train_dataset(
        dataset, approve_checkpoint_b=True, smoke_steps=2, output_root=tmp_path / "runs"
    )
    assert (
        json.loads((run / "manifest.json").read_bytes())["uv_lock_sha256"]
        == hashlib.sha256(b"fixture lock").hexdigest()
    )


def test_requires_approval(tmp_path, capsys):
    assert main(["vehicles", "train", str(tmp_path / "missing")]) != 0
    assert "checkpoint B" in capsys.readouterr().err


def test_smoke(dataset, tmp_path):
    for path in (dataset / "images").glob("validation*"):
        path.unlink()
    run = t.train_dataset(
        dataset, approve_checkpoint_b=True, output_root=tmp_path / "runs", smoke_steps=2
    )
    m = json.loads((run / "manifest.json").read_text())
    assert m["steps"] == 2 and m["selected_epoch"] is None
    with pytest.raises(ValueError, match="smoke|unselected"):
        t.load_run(run)


def test_training_and_isolated_prediction(dataset, tmp_path, monkeypatch, capsys):
    states, opts = [], []

    def validation(model, loader):
        states.append({k: v.clone() for k, v in model.state_dict().items()})
        assert not model.training
        return 0.5 if len(states) in (3, 7) else 0.9

    monkeypatch.setattr(t, "_validation_loss", validation)
    adam = torch.optim.AdamW

    def optimizer(params, **kw):
        opt = adam(params, **kw)
        opts.append(opt)
        return opt

    monkeypatch.setattr(torch.optim, "AdamW", optimizer)
    run = t.train_dataset(dataset, approve_checkpoint_b=True, output_root=tmp_path / "runs")
    m = json.loads((run / "manifest.json").read_text())
    assert (m["selected_epoch"], m["steps"]) == (3, 20)
    assert [o.param_groups[0]["lr"] for o in opts] == [1e-3, 1e-4]
    assert [len(o.state) for o in opts] == [2, 4]
    for key in ["features.1.running_mean", "features.1.weight"]:
        assert torch.equal(states[0][key], states[4][key])
        assert not torch.equal(states[4][key], states[5][key])
    assert not torch.equal(states[0]["fc.weight"], states[4]["fc.weight"])
    image = tmp_path / "example.png"
    shutil.copyfile(dataset / "images/train0.png", image)
    shutil.rmtree(dataset)
    monkeypatch.setattr(t, "_initial_model", lambda: pytest.fail("accessed pretrained weights"))
    expected = Tiny().eval()
    expected.load_state_dict(states[2])
    x = t.image_tensor(image.read_bytes())
    before = {p: p.stat().st_mtime_ns for p in [run, *run.iterdir(), image]}
    capsys.readouterr()
    assert main(["vehicles", "predict", str(run), "--image", str(image)]) == 0
    result = json.loads(capsys.readouterr().out)
    scores = torch.tensor(list(result["scores"].values()))
    torch.testing.assert_close(scores, expected(x[None]).softmax(1)[0], atol=1e-6, rtol=0)
    assert before == {p: p.stat().st_mtime_ns for p in [run, *run.iterdir(), image]}
    image.write_bytes(b"invalid")
    assert main(["vehicles", "predict", str(run), "--image", str(image)]) != 0
    extra = run / "extra"
    extra.touch()
    with pytest.raises(ValueError):
        t.load_run(run)
    extra.unlink()
    (run / "model.pt").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="checksum"):
        t.load_run(run)
    # A matching digest is not a valid weights-only checkpoint schema.
    m["file_sha256"]["model.pt"] = hashlib.sha256(b"damaged").hexdigest()
    (run / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="state dictionary"):
        t.load_run(run)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("dataset_manifest_sha256", "garbage"),
        ("initialization", {}),
        ("settings", {}),
        ("environment", {}),
        ("threshold", 0.9),
        ("uv_lock_sha256", float("nan")),
        ("run_id", "../evil"),
    ],
)
def test_invalid_manifest_rejected_before_model_loading(dataset, tmp_path, monkeypatch, field, bad):
    run = t.train_dataset(dataset, approve_checkpoint_b=True, output_root=tmp_path / "runs")
    manifest = run / "manifest.json"
    data = json.loads(manifest.read_bytes())
    data[field] = bad
    manifest.write_text(json.dumps(data))
    monkeypatch.setattr(
        torch, "load", lambda *a, **kw: pytest.fail("deserialized before validation")
    )
    with pytest.raises(ValueError):
        t.load_run(run)


def test_reject_nested_artifact_output(dataset, tmp_path):
    previous = tmp_path / "previous-run"
    previous.mkdir()
    (previous / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="artifact"):
        t.train_dataset(
            dataset, approve_checkpoint_b=True, output_root=previous / "nested", smoke_steps=2
        )
    assert not (previous / "nested").exists()


def test_nonfinite_gradient(dataset, tmp_path, monkeypatch):
    def bad_gradient():
        model = Tiny()
        model.fc.weight.register_hook(lambda g: g * float("nan"))
        return model

    monkeypatch.setattr(t, "_initial_model", bad_gradient)
    with pytest.raises(ValueError, match="gradients"):
        t.train_dataset(dataset, approve_checkpoint_b=True, output_root=tmp_path / "runs")
    assert not list((tmp_path / "runs").iterdir())


def test_pretrained_cache_verified_before_deserialization(tmp_path, monkeypatch):
    cache = tmp_path / "checkpoints"
    cache.mkdir()
    (cache / t.WEIGHT.url.rsplit("/", 1)[1]).write_bytes(b"corrupt")
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("unverified weights loaded"))
    with pytest.raises(ValueError, match="pretrained weight checksum"):
        t._initial_model()


def test_validation_is_example_weighted():
    batches = [
        (torch.tensor([[3.0, 1.0, 0.0], [1.0, 3.0, 0.0]]), torch.tensor([0, 1])),
        (torch.tensor([[0.0, 0.0, 3.0]]), torch.tensor([1])),
    ]
    expected = nn.functional.cross_entropy(
        torch.cat([x for x, _ in batches]), torch.tensor([0, 1, 1])
    )
    assert t._validation_loss(nn.Identity(), batches) == pytest.approx(expected.item())


def test_nonfinite_failure_does_not_publish(dataset, tmp_path, monkeypatch):
    def broken():
        model = Tiny()
        model.fc.bias.data.fill_(float("nan"))
        return model

    monkeypatch.setattr(t, "_initial_model", broken)
    with pytest.raises(ValueError, match="nonfinite"):
        t.train_dataset(dataset, approve_checkpoint_b=True, output_root=tmp_path / "runs")
    assert not list((tmp_path / "runs").iterdir())
