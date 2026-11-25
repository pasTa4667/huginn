"""Generic single-label reports, using synthetic data only."""

import json
import subprocess
import sys
from copy import deepcopy

import numpy as np
import pytest

from kobalos.visualization.classification import build_classification_report


def test_binary_metrics_use_explicit_order_and_do_not_mutate_inputs():
    arguments = {
        "y_true": [0, 0, 0, 1, 1],
        "y_pred": [0, 1, 0, 1, 1],
        "labels": [1, 0],
        "display_labels": ["Positive", "Negative"],
    }
    original = deepcopy(arguments)
    report = build_classification_report(**arguments)

    assert arguments == original
    assert report["labels"] == [1, 0]
    assert report["display_labels"] == ["Positive", "Negative"]
    assert report["sample_count"] == 5
    assert report["accuracy"] == pytest.approx(4 / 5)
    assert report["confusion_matrix"] == [[2, 0], [1, 2]]
    assert report["per_class"] == [
        {
            "label": 1,
            "precision": pytest.approx(2 / 3),
            "recall": 1.0,
            "f1": pytest.approx(4 / 5),
            "support": 2,
        },
        {
            "label": 0,
            "precision": 1.0,
            "recall": pytest.approx(2 / 3),
            "f1": pytest.approx(4 / 5),
            "support": 3,
        },
    ]
    assert report["warnings"] == []
    assert json.loads(json.dumps(report, allow_nan=False)) == report

    report["labels"].append(2)
    report["display_labels"].append("Other")
    assert arguments == original


def test_synthetic_multiclass_reuse():
    report = build_classification_report(
        ["cat", "dog", "bird", "cat", "dog", "bird"],
        ["cat", "bird", "dog", "cat", "cat", "dog"],
        labels=["bird", "dog", "cat"],
    )
    assert report["display_labels"] == ["bird", "dog", "cat"]
    assert report["confusion_matrix"] == [[0, 2, 0], [1, 0, 1], [0, 0, 2]]
    assert report["accuracy"] == pytest.approx(1 / 3)
    assert [row["support"] for row in report["per_class"]] == [2, 2, 2]
    assert [row["f1"] for row in report["per_class"]] == [0.0, 0.0, 0.8]
    assert report["warnings"] == []


def test_undefined_metrics_are_null_but_defined_zero_is_preserved():
    report = build_classification_report(
        ["seen", "seen"],
        ["predicted", "predicted"],
        labels=["seen", "predicted", "absent"],
    )
    assert report["per_class"] == [
        {"label": "seen", "precision": None, "recall": 0.0, "f1": 0.0, "support": 2},
        {"label": "predicted", "precision": 0.0, "recall": None, "f1": 0.0, "support": 0},
        {"label": "absent", "precision": None, "recall": None, "f1": None, "support": 0},
    ]
    assert report["confusion_matrix"] == [[0, 2, 0], [0, 0, 0], [0, 0, 0]]
    assert report["accuracy"] == 0.0
    assert any("precision" in warning and "seen" in warning for warning in report["warnings"])
    assert any("recall" in warning and "predicted" in warning for warning in report["warnings"])
    assert any("f1" in warning and "absent" in warning for warning in report["warnings"])
    json.dumps(report, allow_nan=False)


def test_empty_inputs_keep_requested_classes_and_no_examples_warning():
    report = build_classification_report([], [], labels=[10, -2])
    assert report["labels"] == [10, -2]
    assert report["display_labels"] == ["10", "-2"]
    assert report["sample_count"] == 0
    assert report["accuracy"] is None
    assert report["confusion_matrix"] == [[0, 0], [0, 0]]
    assert all(
        row == {"label": label, "precision": None, "recall": None, "f1": None, "support": 0}
        for row, label in zip(report["per_class"], [10, -2], strict=True)
    )
    assert any("no examples" in warning.lower() for warning in report["warnings"])
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("label", [7, "", "☃", 10**40, -(10**40)])
def test_single_class_and_arbitrary_integer_or_string_labels(label):
    report = build_classification_report([label], [label], labels=[label])
    assert report["confusion_matrix"] == [[1]]
    assert report["accuracy"] == 1.0
    assert report["per_class"] == [
        {"label": label, "precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 1}
    ]


def test_numpy_integer_sequences_are_copied_to_json_native_values():
    report = build_classification_report(
        np.array([3, -4], dtype=np.int64),
        np.array([-4, -4], dtype=np.int64),
        labels=np.array([-4, 3], dtype=np.int64),
        display_labels=np.array(["A", "B"]),
    )
    assert report["labels"] == [-4, 3]
    assert report["confusion_matrix"] == [[1, 0], [1, 0]]
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"y_pred": []}, "length"),
        ({"labels": []}, "nonempty"),
        ({"labels": [0, 0]}, "unique"),
        ({"labels": [0, "1"]}, "type"),
        ({"y_true": ["0"]}, "type"),
        ({"y_pred": [2]}, "unknown"),
        ({"y_true": [2]}, "unknown"),
        ({"y_true": [True]}, "integer or string"),
        ({"y_pred": [1.0]}, "integer or string"),
        ({"labels": [False, True]}, "integer or string"),
        ({"labels": [0.0, 1.0]}, "integer or string"),
        ({"y_true": [None]}, "integer or string"),
        ({"y_pred": [float("nan")]}, "integer or string"),
        ({"y_true": [[0]]}, "1-D"),
        ({"y_pred": np.array([[0]])}, "1-D"),
        ({"labels": [[0], [1]]}, "1-D"),
        ({"y_true": "0"}, "1-D"),
        ({"y_pred": 0}, "1-D"),
        ({"labels": {0, 1}}, "1-D"),
        ({"y_true": {0: "value"}}, "1-D"),
        ({"display_labels": ["Zero"]}, "length"),
        ({"display_labels": ["Same", "Same"]}, "unique"),
        ({"display_labels": ["Zero", 1]}, "string"),
        ({"display_labels": [["Zero"], ["One"]]}, "1-D"),
        ({"display_labels": "01"}, "1-D"),
    ],
)
def test_reject_invalid_inputs_clearly(changes, message):
    arguments = {"y_true": [0], "y_pred": [0], "labels": [0, 1]}
    arguments.update(changes)
    with pytest.raises(ValueError, match=message):
        build_classification_report(**arguments)


def test_empty_multidimensional_arrays_are_not_treated_as_valid_empty_sequences():
    with pytest.raises(ValueError, match="1-D"):
        build_classification_report(np.empty((0, 2), dtype=int), [], labels=[0, 1])


def test_module_is_independent_of_plotting_models_database_and_network():
    script = """
import importlib.abc
import json
import sys

class ForbidDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"torch", "transformers", "matplotlib", "sqlalchemy"}:
            raise AssertionError(f"Forbidden import: {fullname}")
        if fullname.startswith(("kobalos.tariffs", "kobalos.db", "kobalos.data")):
            raise AssertionError(f"Forbidden import: {fullname}")

sys.meta_path.insert(0, ForbidDependencies())

def no_network(event, args):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise AssertionError("Network access forbidden")
sys.addaudithook(no_network)

from kobalos.visualization.classification import build_classification_report
report = build_classification_report(
    ["cat", "dog", "bird"], ["cat", "cat", "bird"], labels=["cat", "dog", "bird"]
)
print(json.dumps(report, allow_nan=False))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=30, check=False
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["sample_count"] == 3
