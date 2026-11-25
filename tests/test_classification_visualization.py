"""Headless generic confusion matrices, using only synthetic reports."""

import os
import subprocess
import sys
from copy import deepcopy
from io import BytesIO

import numpy as np
import pytest

from kobalos.visualization.classification import build_classification_report
from kobalos.visualization.plotting import plot_confusion_matrix


def test_multiclass_plot_preserves_counts_order_labels_and_inputs(tmp_path, monkeypatch):
    from matplotlib import pyplot as plt
    from matplotlib.figure import Figure

    report = build_classification_report(
        ["cat", "dog", "bird", "cat", "dog", "bird"],
        ["cat", "bird", "dog", "cat", "cat", "dog"],
        labels=["bird", "dog", "cat"],
        display_labels=["Bird", "Dog", "Cat"],
    )
    original = deepcopy(report)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(plt, "show", lambda *a, **kw: pytest.fail("Unexpected window"))
    figure = plot_confusion_matrix(report, title="Animal classifier")
    try:
        assert isinstance(figure, Figure)
        axes = figure.axes[0]
        np.testing.assert_array_equal(axes.images[0].get_array(), report["confusion_matrix"])
        assert axes.images[0].origin == "upper"
        assert [tick.get_text() for tick in axes.get_xticklabels()] == ["Bird", "Dog", "Cat"]
        assert [tick.get_text() for tick in axes.get_yticklabels()] == ["Bird", "Dog", "Cat"]
        assert axes.get_xlabel() == "Predicted label"
        assert axes.get_ylabel() == "True label"
        assert axes.get_title() == "Animal classifier"
        text = [item.get_text() for item in figure.findobj() if hasattr(item, "get_text")]
        assert "Samples: 6" in text
        for row in range(3):
            for column in range(3):
                cell = next(item for item in axes.texts if item.get_position() == (column, row))
                assert cell.get_text() == str(report["confusion_matrix"][row][column])
        assert report == original
        assert list(tmp_path.iterdir()) == []  # Plotting itself writes nothing.
        output = BytesIO()
        figure.savefig(output, format="png")
        assert output.getvalue().startswith(b"\x89PNG\r\n\x1a\n")
        assert len(output.getvalue()) > 1000
    finally:
        plt.close(figure)


def test_empty_report_is_annotated_and_missing_classes_remain_visible():
    from matplotlib import pyplot as plt

    report = build_classification_report([], [], labels=[1, 0], display_labels=["Yes", "No"])
    figure = plot_confusion_matrix(report)
    try:
        axes = figure.axes[0]
        np.testing.assert_array_equal(axes.images[0].get_array(), [[0, 0], [0, 0]])
        assert axes.images[0].norm.vmin == 0
        assert axes.images[0].norm.vmax >= 1
        assert all(item.get_color() == "white" for item in axes.texts if item.get_text() == "0")
        text = [item.get_text() for item in figure.findobj() if hasattr(item, "get_text")]
        assert "No examples" in text
        assert "Samples: 0" in text
        assert axes.get_title() == ""
        output = BytesIO()
        figure.savefig(output, format="png")
        assert output.getbuffer().nbytes > 1000
    finally:
        plt.close(figure)


@pytest.mark.parametrize(
    "matrix",
    [
        [],
        [[1]],
        [[1, 0, 0], [0, 0, 0]],
        [[1, 0], [0]],
        [1, 0],
        [[[1, 0], [0, 0]]],
        [[-1, 1], [0, 1]],
        [[1.0, 0], [0, 0]],
        [[True, 0], [0, 0]],
        [["1", 0], [0, 0]],
        [[None, 0], [0, 0]],
        [[float("nan"), 0], [0, 0]],
        [[float("inf"), 0], [0, 0]],
        [[2**63, 0], [0, 0]],
        [[np.uint64(2**63), 0], [0, 0]],
    ],
)
def test_invalid_matrix_dimensions_and_counts_are_rejected(matrix):
    report = build_classification_report([0], [0], labels=[0, 1])
    report["confusion_matrix"] = matrix
    with pytest.raises(ValueError, match="matrix"):
        plot_confusion_matrix(report)


@pytest.mark.parametrize(
    "changes",
    [
        {"labels": []},
        {"labels": [[0, 1]]},
        {"display_labels": ["Only one"]},
        {"display_labels": [["Zero", "One"]]},
        {"display_labels": [0, 1]},
        {"sample_count": -1},
        {"sample_count": 1.0},
        {"sample_count": True},
        {"sample_count": 2},
    ],
)
def test_inconsistent_report_metadata_is_rejected(changes):
    report = build_classification_report([0], [0], labels=[0, 1])
    report.update(changes)
    with pytest.raises(ValueError):
        plot_confusion_matrix(report)


@pytest.mark.parametrize("labels", [["only"], ["only", "absent"]])
def test_integer_annotations_are_not_rounded_and_absent_classes_remain(labels):
    from matplotlib import pyplot as plt

    report = build_classification_report(["only"], ["only"], labels=labels)
    report["confusion_matrix"][0][0] = 12345
    report["sample_count"] = 12345
    figure = plot_confusion_matrix(report)
    try:
        axes = figure.axes[0]
        np.testing.assert_array_equal(axes.images[0].get_array(), report["confusion_matrix"])
        assert "12345" in [item.get_text() for item in axes.texts]
        assert [tick.get_text() for tick in axes.get_xticklabels()] == labels
    finally:
        plt.close(figure)


def test_invalid_title_is_rejected():
    report = build_classification_report([0], [1], labels=[0, 1])
    with pytest.raises(ValueError, match="title"):
        plot_confusion_matrix(report, title=1)


def test_repeated_figures_do_not_accumulate_pyplot_managers():
    from matplotlib import pyplot as plt

    before = plt.get_fignums()
    report = build_classification_report([0, 1], [1, 1], labels=[0, 1])
    for _ in range(5):
        figure = plot_confusion_matrix(report)
        plt.close(figure)
    assert plt.get_fignums() == before


@pytest.mark.parametrize("backend", ["Agg", "svg"])
def test_import_and_render_preserve_backend_without_models_network_or_implicit_writes(backend):
    script = """
import importlib.abc
import sys
from io import BytesIO
import matplotlib

before = matplotlib.get_backend()
class ForbidDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"torch", "transformers", "sqlalchemy"}:
            raise AssertionError(f"Forbidden import: {fullname}")
        if fullname.startswith(("kobalos.tariffs", "kobalos.db", "kobalos.data")):
            raise AssertionError(f"Forbidden import: {fullname}")
sys.meta_path.insert(0, ForbidDependencies())
def no_network(event, args):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise AssertionError("Network access forbidden")
sys.addaudithook(no_network)
from kobalos.visualization.plotting import plot_confusion_matrix
assert matplotlib.get_backend() == before
from kobalos.visualization.classification import build_classification_report
from matplotlib import pyplot as plt
plt.show = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Unexpected window"))
fig = plot_confusion_matrix(build_classification_report([0], [1], labels=[0, 1]))
assert plt.get_fignums() == []
output = BytesIO()
fig.savefig(output, format="png")
assert output.getbuffer().nbytes > 1000
assert matplotlib.get_backend() == before
plt.close(fig)
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        env={**os.environ, "MPLBACKEND": backend},
    )
    assert completed.returncode == 0, completed.stderr
