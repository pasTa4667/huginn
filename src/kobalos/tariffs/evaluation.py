"""Offline split evaluation; generic metrics/figures remain model-independent."""

import csv
import hashlib
import json
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg

from kobalos.tariffs.inference import prediction_settings
from kobalos.tariffs.training import SETTINGS, _hash, _json, load_frozen_data, load_run
from kobalos.visualization.classification import build_classification_report
from kobalos.visualization.plotting import plot_confusion_matrix

VIEWS = {
    "tariff": ["non-tariff", "tariff"],
    "impact": ["bearish", "bullish"],
    "outcome": ["non-tariff", "tariff-bearish", "tariff-bullish"],
}


def _majority(values):
    counts = [values.count(label) for label in (0, 1)]
    # Explicit class order [0, 1]: the first class wins a tie.
    return (None if not values else int(counts[1] > counts[0])), counts


def _baseline(rows):
    tariff, tariff_counts = _majority([row["tariff_related"] for row in rows])
    impact, impact_counts = _majority(
        [row["impact_bullish"] for row in rows if row["tariff_related"] == 1]
    )
    return {
        "tariff_related": tariff,
        "impact_bullish": impact,
        "tariff_counts": tariff_counts,
        "impact_counts": impact_counts,
        "class_order": [0, 1],
        "tie_rule": "first class in class_order",
        "fit_split": "train",
    }


def _outcome(tariff, impact):
    if tariff == 0:
        return "non-tariff"
    if tariff is None or impact is None:
        return None
    return "tariff-bullish" if impact else "tariff-bearish"


def _predictions(model, tokenizer, rows, settings, baseline):
    predictions = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(rows), settings["batch_size"]):
            batch = rows[start : start + settings["batch_size"]]
            inputs = tokenizer(
                [row["text"] for row in batch],
                padding=settings["padding"],
                truncation=settings["truncation"],
                max_length=settings["max_length"],
                return_tensors="pt",
            )
            logits = torch.stack(model(**inputs), dim=1)
            if logits.shape != (len(batch), 2) or not torch.isfinite(logits).all():
                raise ValueError("invalid or nonfinite evaluation logits")
            for row, (tariff, impact) in zip(batch, logits.sigmoid().tolist(), strict=True):
                related = int(tariff >= settings["thresholds"]["tariff"])
                bullish = int(impact >= settings["thresholds"]["impact"])
                predictions.append(
                    {
                        "post_id": row["post_id"],
                        "tariff_related": row["tariff_related"],
                        "impact_bullish": row["impact_bullish"],
                        "true_outcome": _outcome(row["tariff_related"], row["impact_bullish"]),
                        "tariff_probability": tariff,
                        "impact_bullish_probability": impact,
                        "tariff_prediction": related,
                        "impact_prediction": bullish,
                        "outcome_prediction": _outcome(related, bullish),
                        "baseline_tariff_prediction": baseline["tariff_related"],
                        "baseline_impact_prediction": baseline["impact_bullish"],
                        "baseline_outcome_prediction": _outcome(
                            baseline["tariff_related"], baseline["impact_bullish"]
                        ),
                    }
                )
    return predictions


def _reports(predictions, prefix):
    reports = {}
    for view, names in VIEWS.items():
        rows = (
            [row for row in predictions if row["tariff_related"] == 1]
            if view == "impact"
            else predictions
        )
        truth = {"tariff": "tariff_related", "impact": "impact_bullish", "outcome": "true_outcome"}
        predicted = [row[f"{prefix}{view}_prediction"] for row in rows]
        # Empty subsets still have a report unless the baseline itself is unavailable.
        if any(value is None for value in predicted):
            reports[view] = None
        else:
            reports[view] = build_classification_report(
                [row[truth[view]] for row in rows],
                predicted,
                labels=names if view == "outcome" else [0, 1],
                display_labels=names,
            )
    return reports


def evaluate_run(
    run,
    *,
    dataset=None,
    split="validation",
    output_root="data/tariffs/reports",
    checkpoint_c_approved=False,
    final_test_approved=False,
):
    """Save one report without fitting or modifying any run/dataset files.

    Approval flags are caller attestations, not automatic human approval. A test
    attempt reserves a dataset-hash ledger entry beside the ORIGINAL dataset's
    directory, independent of run/report IDs or output_root. Keep that ledger:
    interrupted attempts also stay reserved, since inference may have occurred.
    Missing COMPLETE identifies any partial report; there is no automatic retry.
    """
    if split not in ("validation", "test"):
        raise ValueError("split must be validation or test")
    if not checkpoint_c_approved:
        raise ValueError("checkpoint C approval required; use --approve-checkpoint-c")
    if split == "test" and not final_test_approved:
        raise ValueError("separate final-test approval required; use --approve-final-test")
    model, tokenizer, manifest = load_run(run)
    settings = prediction_settings(model, manifest)
    if type(settings.get("batch_size")) is not int or not 1 <= settings["batch_size"] <= 200:
        raise ValueError("incompatible evaluation batch_size settings")
    try:
        reference = manifest["dataset"]
        original_dataset = Path(reference["path"]).resolve()
        groups, provenance = load_frozen_data(original_dataset if dataset is None else dataset)
        if any(
            provenance[key] != reference[key]
            for key in ("dataset_id", "manifest_sha256", "file_sha256")
        ):
            raise ValueError("dataset/run provenance mismatch")
    except (KeyError, TypeError) as exc:
        raise ValueError("missing or invalid run dataset reference") from exc
    rows = groups[split]
    baseline = _baseline(groups["train"])
    now = datetime.now(UTC)
    report_id = f"{now:%Y%m%dT%H%M%S.%fZ}-{uuid4().hex[:8]}"
    directory = Path(output_root).resolve() / report_id
    if split == "test":
        # This is not inside an immutable dataset/run or a caller-selected report root.
        ledger = original_dataset.parent / ".final-test-evaluations"
        ledger.mkdir(parents=True, exist_ok=True)
        reservation = ledger / f"{provenance['manifest_sha256']}.json"
        try:
            with reservation.open("x", encoding="utf-8") as file:
                json.dump(
                    {
                        "report": str(directory),
                        "reserved_at": now.isoformat(),
                        "dataset_manifest_sha256": provenance["manifest_sha256"],
                        "run_manifest_sha256": _hash(Path(run).resolve() / "manifest.json"),
                    },
                    file,
                    allow_nan=False,
                    indent=2,
                )
        except FileExistsError as exc:
            raise ValueError(
                f"final test already reserved; preserve and inspect {reservation}"
            ) from exc
    directory.mkdir(parents=True, exist_ok=False)
    predictions = _predictions(model, tokenizer, rows, settings, baseline)
    reports = {"model": _reports(predictions, ""), "baseline": _reports(predictions, "baseline_")}
    warnings = [
        "Scores reflect subjective text labels, not calibrated market odds or actual returns.",
        f"{split} impact support: {sum(row['tariff_related'] for row in rows)}; "
        "small subsets give noisy metrics; inspect per-class support.",
    ]
    if baseline["impact_bullish"] is None:
        reports["baseline"]["impact"] = None
        warnings.append("Impact baseline unavailable: no true tariff training examples.")
    for source, views in reports.items():
        for view, report in views.items():
            if report is None:
                warnings.append(f"{source}/{view} unavailable; no matrix exported.")
                continue
            warnings.extend(f"{source}/{view}: {warning}" for warning in report["warnings"])
            figure = plot_confusion_matrix(report, title=f"{source}: {view} ({split})")
            try:
                FigureCanvasAgg(figure).print_png(directory / f"{source}_{view}.png")
            finally:
                figure.clear()
    with (directory / "predictions.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    split_ids = [row["post_id"] for row in rows]
    _json(
        directory / "report.json",
        {
            "format_version": 1,
            "report_id": report_id,
            "created_at": now.isoformat(),
            "split": {
                "name": split,
                "post_ids": split_ids,
                "ids_sha256": hashlib.sha256(
                    json.dumps(split_ids, separators=(",", ":")).encode()
                ).hexdigest(),
            },
            "run": {
                "path": str(Path(run).resolve()),
                "manifest_sha256": _hash(Path(run).resolve() / "manifest.json"),
                "file_sha256": manifest["file_sha256"],
                "selected_epoch": manifest["selected_epoch"],
            },
            "dataset": provenance,
            "settings": {key: settings[key] for key in SETTINGS if key in settings},
            "approvals": {
                "checkpoint_c": True,
                "final_test": split == "test" and bool(final_test_approved),
                "basis": "caller attestation",
            },
            "baseline": baseline,
            "reports": reports,
            "warnings": warnings,
            "libraries": {
                name: version(name)
                for name in ("torch", "transformers", "scikit-learn", "matplotlib")
            },
        },
    )
    # Only this marker makes the artifact complete, after JSON, CSV and all PNGs.
    marker = directory / ".complete.tmp"
    _json(marker, {p.name: _hash(p) for p in sorted(directory.iterdir())})
    marker.rename(directory / "COMPLETE")
    return directory
