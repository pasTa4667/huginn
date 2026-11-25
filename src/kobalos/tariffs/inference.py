"""Offline, CPU prediction from a validation-selected local experiment artifact."""

import torch

from kobalos.tariffs.training import load_run


def prediction_settings(model, manifest):
    """Validate the selected run's shared prediction/evaluation contract."""
    try:
        if (
            manifest["mode"] != "fine_tune"
            or type(manifest["selected_epoch"]) is not int
            or manifest["selected_epoch"] < 1
        ):
            raise ValueError("prediction requires a validation-selected fine-tune run, not a smoke")
        settings = manifest["settings"]
        max_length = settings["max_length"]
        thresholds = settings["thresholds"]
        if (
            settings["device"] != "cpu"
            or settings["padding"] != "max_length"
            or settings["truncation"] is not True
            or type(max_length) is not int
            or not 2 <= max_length <= model.encoder.config.max_position_embeddings
            or not isinstance(thresholds, dict)
            or set(thresholds) != {"tariff", "impact"}
            or any(
                type(value) not in (int, float) or not 0 <= value <= 1
                for value in thresholds.values()
            )
        ):
            raise ValueError("incompatible prediction settings")
    except (KeyError, TypeError) as exc:
        raise ValueError("missing or invalid prediction settings") from exc

    return settings


def predict(run, *, text: str) -> dict:
    """Return gated scores, not market odds; never read the dataset or write files.

    Saved thresholds use inclusive >= comparisons. Deterministic CPU round trips
    are checked at absolute tolerance 1e-6 (relative tolerance zero).
    """
    if not isinstance(text, str) or not text.strip() or len(text) > 65536:
        raise ValueError("text must be nonempty and at most 65,536 characters")
    model, tokenizer, manifest = load_run(run)
    settings = prediction_settings(model, manifest)
    thresholds = settings["thresholds"]
    inputs = tokenizer(
        [text],
        padding=settings["padding"],
        truncation=settings["truncation"],
        max_length=settings["max_length"],
        return_tensors="pt",
    )
    model.eval()
    with torch.inference_mode():
        logits = torch.stack(model(**inputs))
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite prediction logits")
        tariff, impact = torch.sigmoid(logits).flatten().tolist()
    related = tariff >= thresholds["tariff"]
    result = {
        "tariff_probability": tariff,
        "tariff_related": related,
        "warning": (
            "Model scores are not calibrated market odds or forecasts of actual S&P 500 returns. "
            "Impact, when shown, is conditional on tariff-related text "
            "and reflects label interpretation."
        ),
    }
    if related:
        result["impact_bullish_probability"] = impact
        result["impact_direction"] = "bullish" if impact >= thresholds["impact"] else "bearish"
    return result
