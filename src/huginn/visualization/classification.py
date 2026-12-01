"""JSON-safe single-label classification metrics, independent of models and plots."""

from collections.abc import Mapping, Sequence, Set
from math import isnan, nan
from numbers import Integral
from typing import TypedDict

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

type Label = int | str


class ClassMetrics(TypedDict):
    label: Label
    precision: float | None
    recall: float | None
    f1: float | None
    support: int


class ClassificationReport(TypedDict):
    labels: list[Label]
    display_labels: list[str]
    sample_count: int
    accuracy: float | None
    confusion_matrix: list[list[int]]
    per_class: list[ClassMetrics]
    warnings: list[str]


def _sequence[T](values: Sequence[T], name: str) -> list[T]:
    if isinstance(values, (str, bytes, Mapping, Set)) or getattr(values, "ndim", 1) != 1:
        raise ValueError(f"{name} must be a 1-D sequence")
    try:
        return list(values)
    except TypeError as error:
        raise ValueError(f"{name} must be a 1-D sequence") from error


def _labels(values: Sequence[Label], name: str) -> list[Label]:
    result: list[Label] = []
    for value in _sequence(values, name):
        if isinstance(value, str):
            result.append(str(value))
        elif isinstance(value, Integral) and not isinstance(value, bool):
            result.append(int(value))
        else:
            raise ValueError(f"{name} must be a 1-D sequence of integer or string labels")
    return result


def _score(value: float) -> float | None:
    return None if isnan(value) else float(value)


def build_classification_report(
    y_true: Sequence[Label],
    y_pred: Sequence[Label],
    *,
    labels: Sequence[Label],
    display_labels: Sequence[str] | None = None,
) -> ClassificationReport:
    """Compute metrics without fitting, plotting, persistence, or input mutation.

    Labels must be all integers (not booleans/floats) or all strings. Explicit
    nonempty, unique labels define the order of matrix rows (truth), columns
    (prediction), and per_class entries, retaining absent classes. Display names
    default to stringified labels; supplied names must be unique and aligned.
    Malformed dimensions, types, names, lengths, or unknown labels raise ValueError.

    Undefined precision (no predictions), recall (no true examples), and F1
    (neither) are None, with per-class warnings. Defined zeros remain zero.
    Empty inputs retain a zero matrix/support and undefined accuracy/scores.
    No macro/weighted summaries are included. The returned TypedDict contains
    only native JSON values and supports json.dumps(..., allow_nan=False).
    """
    classes = _labels(labels, "labels")
    truth = _labels(y_true, "y_true")
    prediction = _labels(y_pred, "y_pred")
    if not classes:
        raise ValueError("labels must be nonempty")
    label_type = type(classes[0])
    if any(
        type(value) is not label_type for group in (classes, truth, prediction) for value in group
    ):
        raise ValueError("labels, y_true, and y_pred must use one consistent label type")
    if len(set(classes)) != len(classes):
        raise ValueError("labels must be unique")
    if len(truth) != len(prediction):
        raise ValueError("y_true and y_pred must have equal lengths")
    positions = {label: index for index, label in enumerate(classes)}
    if any(value not in positions for group in (truth, prediction) for value in group):
        raise ValueError("y_true or y_pred contains unknown labels")

    names = [str(label) for label in classes]
    if display_labels is not None:
        names = _sequence(display_labels, "display_labels")
        if any(not isinstance(name, str) for name in names):
            raise ValueError("display_labels must be a 1-D sequence of strings")
        names = [str(name) for name in names]
        if len(names) != len(classes):
            raise ValueError("display_labels length must match labels")
        if len(set(names)) != len(names):
            raise ValueError("display_labels must be unique")

    # Encode to bounded indices so sklearn never coerces large integers or strings.
    true_indices = [positions[value] for value in truth]
    predicted_indices = [positions[value] for value in prediction]
    indices = list(range(len(classes)))
    if truth:
        matrix = confusion_matrix(true_indices, predicted_indices, labels=indices).tolist()
        precision, recall, f1, support = precision_recall_fscore_support(
            true_indices, predicted_indices, labels=indices, average=None, zero_division=nan
        )
    else:
        # sklearn requires at least one example; empty reports are our explicit contract.
        matrix = [[0 for _ in classes] for _ in classes]
        precision = recall = f1 = [nan] * len(classes)
        support = [0] * len(classes)
    warnings = [] if truth else ["No examples: accuracy and per-class scores are undefined."]
    per_class: list[ClassMetrics] = []
    for index, label in enumerate(classes):
        row: ClassMetrics = {
            "label": label,
            "precision": _score(precision[index]),
            "recall": _score(recall[index]),
            "f1": _score(f1[index]),
            "support": int(support[index]),
        }
        per_class.append(row)
        undefined = [metric for metric in ("precision", "recall", "f1") if row[metric] is None]
        if undefined:
            warnings.append(f"Undefined {', '.join(undefined)} for class {label!r}.")

    return {
        "labels": classes,
        "display_labels": names,
        "sample_count": len(truth),
        "accuracy": float(accuracy_score(true_indices, predicted_indices)) if truth else None,
        "confusion_matrix": matrix,
        "per_class": per_class,
        "warnings": warnings,
    }
