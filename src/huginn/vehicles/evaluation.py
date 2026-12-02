"""Evaluate a selected vehicle run offline; reserve held-out content before test use."""

import hashlib
import json
import math
import re
from collections import Counter
from datetime import UTC, datetime
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image, ImageDraw

from huginn.visualization.classification import build_classification_report
from huginn.visualization.plotting import plot_confusion_matrix

from .dataset import CLASS_ORDER, _json, _read_bytes, _write_csv, load_dataset
from .images import MAX_BYTES, decode_image
from .source import _publish, _safe_absolute, _sha256
from .training import ABSTAIN, decide, image_tensor, load_run

# Abstention is a prediction-only column: truth is always a direction.
REPORT_LABELS = (*CLASS_ORDER, ABSTAIN)


def _wilson(k, n):
    if not n:
        return None
    z = 1.959963984540054
    p = k / n
    center = p + z * z / (2 * n)
    delta = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    denominator = 1 + z * z / n
    return [max(0.0, (center - delta) / denominator), min(1.0, (center + delta) / denominator)]


def summarize(truth: list[str], labels: list[str]) -> dict:
    """Add selective-classification metrics to the shared fixed-class report.

    Accuracy counts abstentions as errors; directional_accuracy is accuracy on
    answered images and directional_coverage the answered fraction.
    """
    if ABSTAIN in truth:
        raise ValueError("truth labels must be directional")
    report = build_classification_report(truth, labels, labels=REPORT_LABELS)
    # The abstain row never has support; its undefined scores are expected.
    report["warnings"] = [w for w in report["warnings"] if repr(ABSTAIN) not in w]
    matrix = report["confusion_matrix"]
    predicted = [sum(col) for col in zip(*matrix, strict=True)]
    directional = sum(predicted[:2])
    f1 = [r["f1"] for r in report["per_class"][:2]]
    report.update(
        macro_f1=sum(f1) / 2 if None not in f1 else None,
        directional_coverage=directional / len(labels) if labels else None,
        directional_accuracy=(matrix[0][0] + matrix[1][1]) / directional if directional else None,
        wilson95={
            "left_precision": _wilson(matrix[0][0], predicted[0]),
            "right_precision": _wilson(matrix[1][1], predicted[1]),
            "directional_coverage": _wilson(directional, len(labels)),
        },
    )
    if not directional:
        report["warnings"].append("No directional predictions: conditional accuracy is undefined.")
    if None in f1:
        report["warnings"].append("Macro-F1 undefined: not both F1 values are defined.")
    return report


def _verified_image(root, row):
    raw = _read_bytes(root, "images/" + row["path"], MAX_BYTES)
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError("evaluation image checksum mismatch")
    return raw


@torch.inference_mode()
def _predict(model, root, rows, majority):
    predictions = []
    model.eval()
    for batch in batched(rows, 32):
        x = torch.stack([image_tensor(_verified_image(root, row)) for row in batch])
        logits = model(x)
        if logits.shape != (len(batch), len(CLASS_ORDER)) or not torch.isfinite(logits).all():
            raise ValueError("invalid evaluation logits")
        for row, scores in zip(batch, logits.softmax(1).tolist(), strict=True):
            label, reason = decide(scores)
            predictions.append(
                dict(
                    image_id=row["image_id"],
                    group=row["duplicate_group"],
                    truth=row["label"],
                    raw=CLASS_ORDER[scores.index(max(scores))],
                    final=label,
                    reason=reason,
                    training_majority=majority,
                    **{f"score_{c}": s for c, s in zip(CLASS_ORDER, scores, strict=True)},
                )
            )
    return predictions


def _error_sheets(stage, root, examples, predictions):
    errors = (p for p in predictions if p["final"] != p["truth"])
    for page, group in enumerate(batched(errors, 24), 1):
        sheet = Image.new("RGB", (4 * 224, math.ceil(len(group) / 4) * 260), "white")
        draw = ImageDraw.Draw(sheet)
        for i, p in enumerate(group):
            x, y = i % 4 * 224, i // 4 * 260
            sheet.paste(decode_image(_verified_image(root, examples[p["image_id"]])), (x, y))
            draw.multiline_text(
                (x + 3, y + 224),
                f"{p['image_id']}\n{p['truth']} -> {p['final']} ({p['reason']})",
                fill="black",
            )
        sheet.save(stage / f"validation-errors-{page:03}.png")


def _manifest_hash(root, verified):
    raw = _read_bytes(root, "manifest.json")
    if json.loads(raw) != verified:
        raise ValueError("manifest changed during verification")
    return hashlib.sha256(raw).hexdigest()


def _overlap(a, b):
    return a.is_relative_to(b) or b.is_relative_to(a)


def _reserve(ledger, holdout_id, record):
    # Exclusive creation is the point of no return, even if writing the record fails.
    ledger.mkdir(exist_ok=True)
    path = ledger / (holdout_id + ".json")
    try:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, allow_nan=False, indent=2)
    except FileExistsError as exc:
        raise ValueError(f"final test already reserved: {path}") from exc


def evaluate_run(
    run: str | Path,
    *,
    dataset: str | Path | None = None,
    split: str = "validation",
    output_root: str | Path = "data/vehicles/reports",
    approve_checkpoint_c: bool = False,
    approve_final_test: bool = False,
) -> Path:
    """Publish one immutable report. Flags attest actual, split-specific approval."""
    if split not in ("validation", "test"):
        raise ValueError("split must be validation or test")
    if not approve_checkpoint_c:
        raise ValueError("checkpoint C approval required")
    if split == "test" and not approve_final_test:
        raise ValueError("separate final-test approval required")
    run = _safe_absolute(run)
    model, m = load_run(run)
    run_hash = _manifest_hash(run, m)
    original = Path(m["dataset_path"])
    root = _safe_absolute(dataset if dataset is not None else original)
    data = load_dataset(root)
    ds = data["manifest"]
    ds_hash = _manifest_hash(root, ds)
    if ds_hash != m["dataset_manifest_sha256"] or ds["dataset_id"] != m["dataset_id"]:
        raise ValueError("dataset/run provenance mismatch")
    holdout = ds["holdout"]
    ledger = Path(holdout["ledger_root"])
    holdout_id = holdout["holdout_id"]
    if (
        not ledger.is_absolute()
        or ledger.name != ".final-test-evaluations"
        or not re.fullmatch("[a-f0-9]{64}", holdout_id)
    ):
        raise ValueError("invalid holdout ledger identity")
    ledger = _safe_absolute(ledger)
    out = _safe_absolute(output_root)
    if (
        any(_overlap(out, p) for p in (root, original, run, ledger, ledger.parent / ".holdouts"))
        or any(_overlap(ledger, p) for p in (root, original, run))
        or any((p / "manifest.json").exists() for p in (out, *out.parents))
    ):
        raise ValueError("report, ledger and input artifacts must not overlap")
    examples = {r["image_id"]: r for r in data["examples"]}
    splits = data["splits"]
    ids = splits[split]
    train_counts = Counter(examples[i]["label"] for i in splits["train"])
    majority = max(CLASS_ORDER, key=train_counts.__getitem__)
    now = datetime.now(UTC)
    report_id = f"{now:%Y%m%dT%H%M%S.%fZ}-{uuid4().hex}"
    dest = out / report_id
    provenance = dict(
        format_version=1,
        report_id=report_id,
        created_at=now.isoformat(),
        split=split,
        run_id=m["run_id"],
        selected_epoch=m["selected_epoch"],
        run_manifest_sha256=run_hash,
        config_sha256=m["file_sha256"]["config.json"],
        dataset_id=ds["dataset_id"],
        dataset_manifest_sha256=ds_hash,
        holdout_id=holdout_id,
        approvals=dict(checkpoint_c=True, final_test=split == "test", basis="caller attestation"),
    )
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".evaluate-", dir=out) as tmp:
        stage = Path(tmp) / "report"
        stage.mkdir()
        if split == "test":
            _reserve(ledger, holdout_id, dict(report_path=str(dest), **provenance))
        predictions = _predict(model, root, [examples[i] for i in ids], majority)
        truth = [p["truth"] for p in predictions]
        metrics = {}
        for key in ("raw", "final", "training_majority"):
            report = summarize(truth, [p[key] for p in predictions])
            metrics[key] = report
            fig = plot_confusion_matrix(report, title=f"{key} ({split})")
            try:
                FigureCanvasAgg(fig).print_png(stage / f"{key}.png")
            finally:
                fig.clear()
        if split == "validation":
            _error_sheets(stage, root, examples, predictions)
        _write_csv(stage / "predictions.csv", tuple(predictions[0]), predictions)
        reasons = Counter(p["reason"] for p in predictions)
        _json(
            stage / "report.json",
            dict(
                split=split,
                image_ids=ids,
                group_count=len({p["group"] for p in predictions}),
                metrics=metrics,
                train_counts=train_counts,
                majority_class=majority,
                majority_rule="most frequent train label; ties use fixed class order",
                raw_rule="argmax; first class wins ties",
                abstentions=dict(
                    low_confidence=reasons["low_confidence"],
                    score_tie=reasons["score_tie"],
                ),
                limitations=[
                    "Wilson 95% intervals ignore within-group correlation.",
                    "Agent labels are fallible; curated class balance "
                    "is not deployment prevalence.",
                    "Epoch selection used validation. Softmax scores are not calibrated.",
                ],
            ),
        )
        _json(
            stage / "manifest.json",
            dict(**provenance, file_sha256={p.name: _sha256(p) for p in sorted(stage.iterdir())}),
        )
        _publish(stage, dest)
    return dest
