import csv
import hashlib
import json
import shutil
import socket

import pytest
import torch
from PIL import Image
from torch import nn

from huginn.cli import main
from huginn.vehicles import evaluation as e


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Left(nn.Module):
    def forward(self, x):
        return torch.tensor([3.0, 1.0]).expand(len(x), -1)


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(socket.socket, "connect", lambda *_: pytest.fail("network"))
    run = tmp_path / "runs" / "run"
    ds = tmp_path / "datasets" / "set"
    ledger = ds.parent / ".final-test-evaluations"
    run.mkdir(parents=True)
    (ds / "images").mkdir(parents=True)
    dataset = dict(dataset_id="set", holdout=dict(holdout_id="a" * 64, ledger_root=str(ledger)))
    (ds / "manifest.json").write_text(json.dumps(dataset))
    manifest = dict(
        run_id="run",
        dataset_path=str(ds),
        dataset_id="set",
        dataset_manifest_sha256=digest(ds / "manifest.json"),
        file_sha256={"config.json": "b" * 64},
        selected_epoch=7,
    )
    (run / "manifest.json").write_text(json.dumps(manifest))
    rows = []
    splits = {}
    for split in ["train", "validation", "test"]:
        splits[split] = []
        for i, label in enumerate(e.CLASS_ORDER):
            name = f"{split}-{i}"
            path = ds / "images" / f"{name}.png"
            Image.new("RGB", (8, 10), (len(split), 20, i)).save(path)
            rows.append(
                dict(
                    image_id=name,
                    path=path.name,
                    label=label,
                    sha256=digest(path),
                    duplicate_group=name,
                )
            )
            splits[split].append(name)
    monkeypatch.setattr(
        e, "load_run", lambda p: (Left().eval(), json.loads((p / "manifest.json").read_bytes()))
    )
    monkeypatch.setattr(
        e,
        "load_dataset",
        lambda p: dict(
            manifest=json.loads((p / "manifest.json").read_bytes()),
            examples=rows,
            splits=splits,
            path=p,
        ),
    )
    return run, ds, ledger


def test_metrics():
    report = e.summarize(["left", "right", "left", "right"], ["left", "left", "unknown", "right"])
    assert report["labels"] == ["left", "right", "unknown"]
    assert report["confusion_matrix"][2] == [0, 0, 0]
    assert report["accuracy"] == 0.5 and report["directional_coverage"] == 0.75
    assert report["directional_accuracy"] == pytest.approx(2 / 3)
    assert report["macro_f1"] == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert report["wilson95"]["left_precision"] == pytest.approx([0.09453, 0.90547], abs=1e-4)
    assert (
        report["wilson95"]["directional_coverage"][0]
        < 0.75
        < report["wilson95"]["directional_coverage"][1]
    )
    assert not any("unknown" in w for w in report["warnings"])
    with pytest.raises(ValueError, match="directional"):
        e.summarize(["unknown"], ["left"])
    undefined = e.summarize(["left"], ["unknown"])
    assert undefined["macro_f1"] is None
    assert undefined["directional_coverage"] == 0 and undefined["directional_accuracy"] is None
    assert undefined["wilson95"]["right_precision"] is None and undefined["warnings"]
    assert e.summarize([], [])["directional_coverage"] is None


def test_validation_report(inputs, tmp_path, monkeypatch):
    run, ds, ledger = inputs
    for f in (ds / "images").glob("test-*"):
        f.unlink()  # Cannot decode a test example.
    before = {p: digest(p) for root in [ds, run] for p in root.rglob("*") if p.is_file()}
    matrices = []
    plot = e.plot_confusion_matrix

    def record(report, *, title):
        matrices.append(report["confusion_matrix"])
        return plot(report, title=title)

    monkeypatch.setattr(e, "plot_confusion_matrix", record)
    assert (
        main(
            [
                "vehicles",
                "evaluate",
                str(run),
                "--split",
                "validation",
                "--approve-checkpoint-c",
                "--output-root",
                str(tmp_path / "reports"),
            ]
        )
        == 0
    )
    (path,) = (tmp_path / "reports").iterdir()
    m = json.loads((path / "manifest.json").read_bytes())
    r = json.loads((path / "report.json").read_bytes())
    assert r["majority_class"] == "left" and r["train_counts"] == {
        "left": 1,
        "right": 1,
    }
    raw, final, majority = [r["metrics"][name] for name in ("raw", "final", "training_majority")]
    assert set(r["metrics"]) == {"raw", "final", "training_majority"}
    assert raw == final == majority and final["accuracy"] == pytest.approx(1 / 2)
    assert matrices == [
        raw["confusion_matrix"],
        final["confusion_matrix"],
        majority["confusion_matrix"],
    ]
    assert list(path.glob("validation-errors-*.png"))
    assert len(list(csv.DictReader((path / "predictions.csv").open()))) == 2
    assert m["split"] == "validation" and not m["approvals"]["final_test"] and not ledger.exists()
    assert m["file_sha256"] == {
        p.name: digest(p) for p in path.iterdir() if p.name != "manifest.json"
    }
    assert before == {p: digest(p) for root in [ds, run] for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize(
    "split,approved,final",
    [
        ("test", False, True),
        ("test", True, False),
        ("validation", False, False),
        ("train", True, True),
    ],
)
def test_gate_before_loading(tmp_path, split, approved, final):
    with pytest.raises(ValueError):
        e.evaluate_run(
            tmp_path / "missing",
            split=split,
            approve_checkpoint_c=approved,
            approve_final_test=final,
        )


@pytest.mark.parametrize("interrupted", [False, True])
def test_canonical_reservation_before_inference(inputs, tmp_path, monkeypatch, interrupted):
    run, ds, ledger = inputs
    copy = tmp_path / "relocated"
    shutil.copytree(ds, copy)

    def forward(self, x):
        assert (ledger / ("a" * 64 + ".json")).is_file()
        if interrupted:
            raise RuntimeError("interrupted")
        return torch.tensor([1.0, 3.0]).expand(len(x), -1)

    monkeypatch.setattr(Left, "forward", forward)

    def attempt(dataset, out):
        return e.evaluate_run(
            run,
            dataset=dataset,
            split="test",
            approve_checkpoint_c=True,
            approve_final_test=True,
            output_root=out,
        )

    if interrupted:
        with pytest.raises(RuntimeError, match="interrupted"):
            attempt(copy, tmp_path / "out")
        assert not list((tmp_path / "out").iterdir())
    else:
        report = attempt(copy, tmp_path / "out")
        assert not list(report.glob("*errors*"))
    # A different derived dataset/run (same inherited holdout) cannot reset the ledger.
    m = json.loads((ds / "manifest.json").read_bytes())
    m["dataset_id"] = "derived"
    (ds / "manifest.json").write_text(json.dumps(m))
    m = json.loads((run / "manifest.json").read_bytes())
    m.update(
        dataset_id="derived", dataset_manifest_sha256=digest(ds / "manifest.json"), run_id="another"
    )
    (run / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="reserved"):
        attempt(ds, tmp_path / "other-reports")


def test_abstention_and_argmax_are_not_conflated(inputs, tmp_path, monkeypatch):
    run, _, _ = inputs

    def forward(self, x):
        return torch.tensor([[0.2, 0.0], [2.0, 2.0]])

    monkeypatch.setattr(Left, "forward", forward)
    path = e.evaluate_run(run, approve_checkpoint_c=True, output_root=tmp_path / "out")
    report = json.loads((path / "report.json").read_bytes())
    assert report["abstentions"] == dict(low_confidence=1, score_tie=1)
    assert report["metrics"]["final"]["directional_coverage"] == 0
    assert report["metrics"]["final"]["directional_accuracy"] is None
    assert report["metrics"]["raw"]["directional_coverage"] == 1


def test_plot_failure_discards_staged_report(inputs, tmp_path, monkeypatch):
    run, _, ledger = inputs

    def broken(*args, **kwargs):
        raise RuntimeError("plot failed")

    monkeypatch.setattr(e, "plot_confusion_matrix", broken)
    with pytest.raises(RuntimeError, match="plot failed"):
        e.evaluate_run(run, approve_checkpoint_c=True, output_root=tmp_path / "out")
    assert not list((tmp_path / "out").iterdir()) and not ledger.exists()


def test_mismatch_and_overlap(inputs, tmp_path):
    run, ds, ledger = inputs
    for root in [run / "inside", ds, ledger / "inside"]:
        with pytest.raises(ValueError):
            e.evaluate_run(run, approve_checkpoint_c=True, output_root=root)
    (ds / "manifest.json").write_text((ds / "manifest.json").read_text() + " ")
    with pytest.raises(ValueError, match="mismatch"):
        e.evaluate_run(run, approve_checkpoint_c=True, output_root=tmp_path / "output")
    assert not ledger.exists()
