"""Render generic classification reports without owning display or persistence."""

from numbers import Integral

import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay

from kobalos.visualization.classification import ClassificationReport


def plot_confusion_matrix(report: ClassificationReport, *, title: str | None = None) -> Figure:
    """Return a figure of raw counts in the report's explicit class order.

    Rows are true labels and columns are predictions. Matrix dimensions, display
    names, and sample count must agree; counts must be nonnegative signed-64-bit
    integers (not booleans or floats). Invalid plotting data raises ValueError.
    Metrics not used in rendering are not revalidated or recomputed.

    No backend selection, show(), or save occurs here. The figure is not registered
    with pyplot; callers own notebook display, savefig(), and cleanup/references.
    """
    labels = np.asarray(report["labels"], dtype=object)
    names = np.asarray(report["display_labels"], dtype=object)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("labels must be a nonempty 1-D sequence")
    if names.shape != labels.shape or any(not isinstance(name, str) for name in names):
        raise ValueError("display_labels must contain one string per label")
    matrix = np.asarray(report["confusion_matrix"], dtype=object)
    if matrix.shape != (labels.size, labels.size):
        raise ValueError("confusion matrix dimensions must match labels")
    if any(
        not isinstance(value, Integral) or isinstance(value, bool) or value < 0
        for value in matrix.flat
    ):
        raise ValueError("confusion matrix counts must be nonnegative integers")
    try:
        counts = matrix.astype(np.int64)
    except OverflowError as error:
        raise ValueError("confusion matrix counts must fit signed 64-bit integers") from error
    sample_count = report["sample_count"]
    if (
        not isinstance(sample_count, Integral)
        or isinstance(sample_count, bool)
        or sample_count < 0
        or sample_count != sum(int(value) for value in counts.flat)
    ):
        raise ValueError("sample_count must equal the sum of confusion matrix counts")
    if title is not None and not isinstance(title, str):
        raise ValueError("title must be a string or None")

    figure = Figure(figsize=(7, 6), layout="constrained")
    axes = figure.subplots()
    ConfusionMatrixDisplay(counts, display_labels=names).plot(
        ax=axes,
        values_format="d",
        im_kw={"vmin": 0, "vmax": max(1, int(counts.max()))},
        text_kw={"color": "white"} if sample_count == 0 else None,
    )
    axes.set_title(title or "")
    figure.supxlabel(f"Samples: {sample_count}")
    if sample_count == 0:
        axes.text(
            0.5,
            0.5,
            "No examples",
            transform=axes.transAxes,
            ha="center",
            va="center",
            bbox={"facecolor": "white", "edgecolor": "gray", "alpha": 0.9},
        )
    return figure
