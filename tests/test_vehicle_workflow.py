"""Offline CLI contract, with synthetic labels only and no pretrained weights."""

import csv
import hashlib
import json
import random
import socket
from importlib.resources import files
from pathlib import Path

from PIL import Image
from torch import nn

from huginn.cli import main
from huginn.vehicles import evaluation, training


def test_complete_local_workflow(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def offline(*args, **kwargs):
        raise AssertionError("network access")

    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.setattr(socket, "getaddrinfo", offline)

    # Linear features/backbone plus the replaceable two-class head.
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Linear(3, 8)
            self.fc = nn.Linear(8, 2)

        def forward(self, x):
            return self.fc(self.features(x.mean(dim=(2, 3))).relu())

    monkeypatch.setattr(training, "_initial_model", Tiny)
    monkeypatch.setattr(training, "_empty_model", Tiny)

    def cli(*args):
        assert main(["vehicles", *map(str, args)]) == 0
        return capsys.readouterr().out.strip().splitlines()[-1]

    original = tmp_path / "original"
    original.mkdir()
    rng = random.Random(19)
    for i in range(216):
        Image.frombytes("RGB", (12, 8), rng.randbytes(12 * 8 * 3)).save(original / f"{i:03}.png")
    cli("import", "--source", original)
    (source,) = Path("data/vehicles/sources").iterdir()
    original.rename(tmp_path / "external-offline")
    cli("prepare", source, "--candidate-count", "216")
    (batch,) = Path("data/vehicles/labeling").iterdir()
    assert (batch / "labeling-guide.md").read_bytes() == files("huginn.vehicles").joinpath(
        "labeling-guide.md"
    ).read_bytes()
    with (batch / "labels.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    for i, r in enumerate(rows):
        label = ("left", "right", "excluded")[i % 3]
        r.update(
            label=label,
            review_status="reviewed",
            annotator_type="agent",
            annotator_id="synthetic-test",
            annotated_at="2026-01-01T00:00:00Z",
            exclusion_reason="front_rear" if label == "excluded" else "",
            notes="Synthetic fixture.",
        )
    with (batch / "labels.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cli("freeze", batch, "--approve-review")
    (ds,) = Path("data/vehicles/datasets").glob("2*")
    source.rename(tmp_path / "source-offline")
    batch.rename(tmp_path / "batch-offline")
    splits = json.loads((ds / "splits.json").read_bytes())
    examples = json.loads((ds / "examples.json").read_bytes())
    forbidden = {r["sha256"] for r in examples if r["image_id"] in splits["test"]}

    def guard(fn):
        def wrapped(raw):
            assert hashlib.sha256(raw).hexdigest() not in forbidden, "test image decoded"
            return fn(raw)

        return wrapped

    monkeypatch.setattr(training, "image_tensor", guard(training.image_tensor))
    monkeypatch.setattr(evaluation, "image_tensor", guard(evaluation.image_tensor))
    monkeypatch.setattr(evaluation, "decode_image", guard(evaluation.decode_image))
    run = Path(cli("train", ds, "--approve-checkpoint-b"))
    image = tmp_path / "new.png"
    Image.new("RGB", (20, 20), "red").save(image)
    prediction = json.loads(cli("predict", run, "--image", image))
    assert prediction["run_id"] == run.name
    report = Path(cli("evaluate", run, "--split", "validation", "--approve-checkpoint-c"))
    data = json.loads((report / "report.json").read_bytes())
    assert data["image_ids"] == splits["validation"]
    assert len(data["metrics"]) == 3 and sum(data["train_counts"].values()) == len(splits["train"])
    assert not (ds.parent / ".final-test-evaluations").exists()
