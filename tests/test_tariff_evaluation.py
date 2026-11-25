"""Offline evaluation using synthetic frozen data and tiny saved BERT artifacts."""

import csv
import hashlib
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from kobalos.cli import main
from kobalos.tariffs.evaluation import evaluate_run
from kobalos.tariffs.model import TariffModel
from kobalos.tariffs.training import load_frozen_data
from tests import test_tariff_inference as inference_tests
from tests import test_tariff_training as training_tests
from tests.test_tariff_inference import save_constant_heads

# Reuse real artifact factories and network denial, without collecting their tests.
offline = inference_tests.offline
saved_run = inference_tests.saved
frozen_dataset = training_tests.dataset


def dump(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def rebind(dataset, saved):
    manifest = json.loads((dataset / "manifest.json").read_text())
    for name in manifest["file_sha256"]:
        manifest["file_sha256"][name] = hashlib.sha256((dataset / name).read_bytes()).hexdigest()
    manifest["review"]["guide_sha256"] = manifest["file_sha256"]["guide.md"]
    dump(dataset / "manifest.json", manifest)
    _, provenance = load_frozen_data(dataset)
    saved[3]["dataset"] = provenance
    saved[3]["run_id"] = "synthetic-run"
    dump(saved[0] / "manifest.json", saved[3])


@pytest.fixture
def experiment(frozen_dataset, saved_run, tmp_path):
    rebind(frozen_dataset, saved_run)
    save_constant_heads(saved_run, -2, 2)  # tariff gate misses every true tariff
    return frozen_dataset, saved_run, tmp_path / "reports"


def evaluate(experiment, **kwargs):
    _, saved, root = experiment
    return evaluate_run(saved[0], output_root=root, checkpoint_c_approved=True, **kwargs)


def read_report(directory):
    return json.loads((directory / "report.json").read_text())


def test_three_views_keep_gate_misses_and_train_only_tied_majorities(experiment, monkeypatch):
    dataset, saved, root = experiment
    before = {p: p.read_bytes() for d in (dataset, saved[0]) for p in d.iterdir()}
    forward = TariffModel.forward
    batch_sizes = []

    def check(model, **inputs):
        assert not model.training and not torch.is_grad_enabled()
        assert inputs["input_ids"].shape[1] == 256
        batch_sizes.append(len(inputs["input_ids"]))
        return forward(model, **inputs)

    monkeypatch.setattr(TariffModel, "forward", check)
    directory = evaluate(experiment)
    report = read_report(directory)
    assert batch_sizes == [8] * 6 + [2]
    assert report["split"]["name"] == "validation"
    assert report["split"]["post_ids"] == [str(i) for i in range(201, 251)]
    assert report["baseline"]["tariff_related"] == 0
    assert report["baseline"]["impact_bullish"] == 0
    assert report["baseline"]["tariff_counts"] == [100, 100]
    assert report["baseline"]["impact_counts"] == [50, 50]
    model = report["reports"]["model"]
    assert model["tariff"]["confusion_matrix"] == [[25, 0], [25, 0]]
    assert model["impact"]["confusion_matrix"] == [[0, 13], [0, 12]]
    assert model["outcome"]["confusion_matrix"] == [[25, 0, 0], [13, 0, 0], [12, 0, 0]]
    assert model["impact"]["accuracy"] == 12 / 25
    assert report["reports"]["baseline"]["impact"]["confusion_matrix"] == [[13, 0], [12, 0]]
    assert len(report["libraries"]) >= 4
    assert report["dataset"]["manifest_sha256"] == saved[3]["dataset"]["manifest_sha256"]
    assert report["settings"]["thresholds"] == {"tariff": 0.5, "impact": 0.5}
    with (directory / "predictions.csv").open(newline="") as file:
        predictions = list(csv.DictReader(file))
    assert len(predictions) == 50
    assert predictions[0]["impact_bullish"] == ""
    assert predictions[1]["impact_prediction"] == "1"  # retained despite gate miss
    assert predictions[1]["outcome_prediction"] == "non-tariff"
    assert "text" not in predictions[0]
    json.dumps(report, allow_nan=False)
    for source, prefix in (("model", ""), ("baseline", "baseline_")):
        for view, true_key in (
            ("tariff", "tariff_related"),
            ("impact", "impact_bullish"),
            ("outcome", "true_outcome"),
        ):
            view_report = report["reports"][source][view]
            labels = [str(label) for label in view_report["labels"]]
            matrix = [[0] * len(labels) for _ in labels]
            for row in predictions:
                if view == "impact" and row["tariff_related"] == "0":
                    continue
                matrix[labels.index(row[true_key])][
                    labels.index(row[f"{prefix}{view}_prediction"])
                ] += 1
            assert matrix == view_report["confusion_matrix"]
    assert float(predictions[0]["tariff_probability"]) == pytest.approx(0.1192029)
    assert len(list(directory.glob("*.png"))) == 6
    assert all(p.read_bytes().startswith(b"\x89PNG") for p in directory.glob("*.png"))
    marker = json.loads((directory / "COMPLETE").read_text())
    assert set(marker) == {p.name for p in directory.iterdir() if p.name != "COMPLETE"}
    assert all(
        hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest
        for name, digest in marker.items()
    )
    assert before == {p: p.read_bytes() for p in before}
    assert directory.parent == root


def test_plots_receive_exact_json_reports_and_do_not_accumulate_figures(experiment, monkeypatch):
    from matplotlib import pyplot as plt

    import kobalos.tariffs.evaluation as evaluation

    original = evaluation.plot_confusion_matrix
    plotted = []

    def capture(report, **kwargs):
        plotted.append(deepcopy(report))
        return original(report, **kwargs)

    monkeypatch.setattr(evaluation, "plot_confusion_matrix", capture)
    before = plt.get_fignums()
    report = read_report(evaluate(experiment))
    assert plotted == [
        report["reports"][source][view]
        for source in ("model", "baseline")
        for view in ("tariff", "impact", "outcome")
    ]
    assert plt.get_fignums() == before


def test_saved_thresholds_and_one_model_load(experiment, monkeypatch):
    import kobalos.tariffs.evaluation as evaluation

    _, saved, _ = experiment
    saved[3]["settings"]["thresholds"] = {"tariff": 0.1, "impact": 0.9}
    saved[3]["settings"]["max_length"] = 16
    dump(saved[0] / "manifest.json", saved[3])
    original = evaluation.load_run
    calls = []

    def load(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(evaluation, "load_run", load)
    report = read_report(evaluate(experiment))
    assert len(calls) == 1
    assert report["reports"]["model"]["outcome"]["confusion_matrix"] == [
        [0, 25, 0],
        [0, 13, 0],
        [0, 12, 0],
    ]


def test_empty_impact_and_unavailable_baseline_are_not_fabricated(experiment):
    dataset, saved, _ = experiment
    rows = json.loads((dataset / "posts.json").read_text())
    for row in rows:
        row.update(tariff_related=0, impact_bullish=None)
    dump(dataset / "posts.json", rows)
    rebind(dataset, saved)
    report_dir = evaluate(experiment)
    report = read_report(report_dir)
    assert report["baseline"]["impact_bullish"] is None
    assert report["reports"]["baseline"]["impact"] is None
    assert report["reports"]["baseline"]["outcome"]["sample_count"] == 50
    assert report["reports"]["model"]["impact"]["accuracy"] is None
    assert report["reports"]["model"]["impact"]["confusion_matrix"] == [[0, 0], [0, 0]]
    assert len(list(report_dir.glob("*.png"))) == 5
    assert any("unavailable" in w for w in report["warnings"])
    assert any("impact support: 0" in w for w in report["warnings"])


@pytest.mark.parametrize(
    "options, message",
    [
        ({}, "checkpoint C"),
        ({"split": "test", "checkpoint_c_approved": True}, "final-test"),
        ({"split": "train", "checkpoint_c_approved": True}, "split"),
    ],
)
def test_authorization_before_loading_or_writing(tmp_path, options, message):
    with pytest.raises(ValueError, match=message):
        evaluate_run(tmp_path / "missing", output_root=tmp_path / "reports", **options)
    assert not (tmp_path / "reports").exists()


@pytest.mark.parametrize(
    "mutation", ["mismatch", "tampered", "smoke", "settings", "batch_size", "nonfinite"]
)
def test_bad_artifacts_never_publish_complete_report(experiment, mutation):
    dataset, saved, root = experiment
    if mutation == "mismatch":
        saved[3]["dataset"]["manifest_sha256"] = "0" * 64
    elif mutation == "tampered":
        (dataset / "posts.json").write_text("[]")
    elif mutation == "smoke":
        saved[3]["mode"] = "training_only_smoke"
    elif mutation == "settings":
        saved[3]["settings"]["thresholds"]["impact"] = float("nan")
    elif mutation == "batch_size":
        saved[3]["settings"]["batch_size"] = 0
    else:
        save_constant_heads(saved, float("nan"), 0)
    dump(saved[0] / "manifest.json", saved[3])
    with pytest.raises(ValueError):
        evaluate(experiment)
    assert not list(root.glob("*/COMPLETE"))


def test_report_failure_is_partial_and_preserves_first_success(experiment, monkeypatch):
    import kobalos.tariffs.evaluation as evaluation

    first = evaluate(experiment)
    before = {p: p.read_bytes() for p in first.iterdir()}

    def fail(*args, **kwargs):
        raise OSError("synthetic PNG failure")

    monkeypatch.setattr(evaluation, "plot_confusion_matrix", fail)
    with pytest.raises(OSError, match="PNG"):
        evaluate(experiment)
    assert before == {p: p.read_bytes() for p in before}
    partial = [p for p in experiment[2].iterdir() if p != first]
    assert len(partial) == 1
    assert not (partial[0] / "COMPLETE").exists()


def test_final_test_is_once_per_dataset_across_run_ids_and_report_roots(experiment, tmp_path):
    dataset, saved, _ = experiment
    first = evaluate(experiment, split="test", final_test_approved=True)
    assert read_report(first)["split"]["post_ids"] == [str(i) for i in range(251, 301)]
    before = {p: p.read_bytes() for p in first.iterdir()}
    saved[3]["run_id"] = "different-run"
    dump(saved[0] / "manifest.json", saved[3])
    with pytest.raises(ValueError, match="already reserved"):
        evaluate_run(
            saved[0],
            output_root=tmp_path / "different-reports",
            split="test",
            checkpoint_c_approved=True,
            final_test_approved=True,
        )
    assert before == {p: p.read_bytes() for p in before}
    assert not (tmp_path / "different-reports").exists()


def test_failed_test_attempt_stays_reserved_before_any_retry(experiment, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("inference failure")

    with monkeypatch.context() as patch:
        patch.setattr(TariffModel, "forward", fail)
        with pytest.raises(RuntimeError, match="inference failure"):
            evaluate(experiment, split="test", final_test_approved=True)
    with pytest.raises(ValueError, match="already reserved"):
        evaluate(experiment, split="test", final_test_approved=True)


def test_interrupted_completion_write_never_publishes_marker(experiment, monkeypatch):
    import kobalos.tariffs.evaluation as evaluation

    original = evaluation._json

    def fail_marker(path, value):
        if path.name in ("COMPLETE", ".complete.tmp"):
            path.write_text("{")
            raise OSError("interrupted marker write")
        original(path, value)

    monkeypatch.setattr(evaluation, "_json", fail_marker)
    with pytest.raises(OSError, match="interrupted"):
        evaluate(experiment)
    assert not list(experiment[2].glob("*/COMPLETE"))


def test_validation_never_tokenizes_training_or_test_text(experiment, monkeypatch):
    from transformers import BertTokenizer

    dataset, saved, _ = experiment
    rows = json.loads((dataset / "posts.json").read_text())
    for i, row in enumerate(rows):
        row["text"] = "other" if 200 <= i < 250 else "FORBIDDEN"
    dump(dataset / "posts.json", rows)
    rebind(dataset, saved)
    original = BertTokenizer.__call__
    tokenized = []

    def check(tokenizer, texts, **kwargs):
        assert all(text == "other" for text in texts)
        tokenized.extend(texts)
        return original(tokenizer, texts, **kwargs)

    monkeypatch.setattr(BertTokenizer, "__call__", check)
    evaluate(experiment)
    assert len(tokenized) == 50


@pytest.mark.parametrize("impact", [0, 1])
def test_training_majority_gate_and_absent_evaluation_classes(experiment, impact):
    dataset, saved, _ = experiment
    rows = json.loads((dataset / "posts.json").read_text())
    for row in rows[:200]:
        row.update(tariff_related=1, impact_bullish=impact)
    for row in rows[200:]:
        row.update(tariff_related=0, impact_bullish=None)
    dump(dataset / "posts.json", rows)
    rebind(dataset, saved)
    report_dir = evaluate(experiment)
    report = read_report(report_dir)
    assert report["baseline"]["tariff_related"] == 1
    assert report["baseline"]["impact_bullish"] == impact
    expected = [[0, 0, 0] for _ in range(3)]
    expected[0][impact + 1] = 50
    assert report["reports"]["baseline"]["outcome"]["confusion_matrix"] == expected
    assert report["reports"]["baseline"]["impact"]["sample_count"] == 0
    assert report["reports"]["baseline"]["impact"]["accuracy"] is None
    assert len(list(report_dir.glob("*.png"))) == 6


def test_unique_report_collision_preserves_every_byte(experiment, monkeypatch):
    import kobalos.tariffs.evaluation as evaluation

    instant = evaluation.datetime.fromisoformat("2025-01-01T00:00:00+00:00")
    monkeypatch.setattr(evaluation, "datetime", SimpleNamespace(now=lambda tz: instant))
    monkeypatch.setattr(evaluation, "uuid4", lambda: SimpleNamespace(hex="0" * 32))
    first = evaluate(experiment)
    before = {p.name: p.read_bytes() for p in first.iterdir()}
    with pytest.raises(FileExistsError):
        evaluate(experiment)
    assert before == {p.name: p.read_bytes() for p in first.iterdir()}


def test_cli_help_and_errors_remain_thin(experiment, capsys):
    dataset, saved, root = experiment
    with pytest.raises(SystemExit) as exc:
        main(["tariffs", "evaluate", "--help"])
    assert exc.value.code == 0
    assert "--approve-final-test" in capsys.readouterr().out
    assert main(["tariffs", "evaluate", str(saved[0])]) == 1
    assert "checkpoint C" in capsys.readouterr().err
    assert (
        main(
            [
                "tariffs",
                "evaluate",
                str(saved[0]),
                "--approve-checkpoint-c",
                "--dataset",
                str(dataset),
                "--output-root",
                str(root),
            ]
        )
        == 0
    )
    assert "saved local evaluation report" in capsys.readouterr().out
