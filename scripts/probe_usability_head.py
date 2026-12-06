"""Fail-fast probe: do frozen orientation features separate the usability reasons?

Provisional data only (agent labels from a review batch plus quick synthetic composites
from usable images). 5-fold cross-validated head training; the threshold is set on the
pooled out-of-fold scores of real usable images at <= 1% false rejection.

    uv run python scripts/probe_usability_head.py <review batch> <orientation run>

Writes data/vehicles/usability/reports/probe-<id>/ (report.json, report.md).
"""

import argparse
import csv
import hashlib
import io
import json
import random
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from huginn.vehicles import usability_model as um
from huginn.vehicles.background import decode_full, flatten_on_white
from huginn.vehicles.dataset import _snapshot_bytes
from huginn.vehicles.source import _code_provenance
from huginn.vehicles.training import load_run
from huginn.vehicles.usability_data import OUTPUTS, REASONS

PER_RECIPE = 60
FOLDS = 5
MAX_REJECTION = 0.01


def _jpeg(image: Image.Image, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def _fit_width(image: Image.Image, width: int) -> Image.Image:
    height = max(1, round(image.height * width / image.width))
    return image.resize((width, height), Image.Resampling.LANCZOS)


def _box(row: dict, image: Image.Image) -> tuple[int, int, int, int]:
    """Vehicle bounds: visible alpha, else the non-white extent."""
    alpha = image.getchannel("A")
    if alpha.getextrema()[0] < 255:
        return alpha.point(lambda v: 255 if v > 128 else 0).getbbox() or (0, 0, *image.size)
    grey = flatten_on_white(image).convert("L").point(lambda v: 255 if v < 235 else 0)
    return grey.getbbox() or (0, 0, *image.size)


def synthesize(rng: random.Random, sources: list[tuple[dict, Image.Image]]) -> list[tuple]:
    """Quick probe composites: (recipe, reasons, source sha, image)."""
    out = []
    alpha = [(r, im) for r, im in sources if im.getchannel("A").getextrema()[0] < 255]
    font = ImageFont.load_default(size=28)
    for _ in range(PER_RECIPE):
        # multiple_vehicles: two or three cars side by side or staggered on white
        picks = rng.sample(sources, rng.choice((2, 3)))
        canvas = Image.new("RGB", (640, 360), "white")
        for index, (_, image) in enumerate(picks):
            car = _fit_width(flatten_on_white(image), rng.randint(220, 320))
            x = int(index * (640 - car.width) / max(1, len(picks) - 1))
            y = rng.randint(0, max(0, 360 - car.height))
            canvas.paste(car, (x, y))
        out.append(("multiple_vehicles", ["multiple_vehicles"], picks[0][0]["sha256"], canvas))

        # no_vehicle: grey silhouette (alpha source) or a text card
        row, image = rng.choice(alpha or sources)
        if alpha and rng.random() < 0.5:
            silhouette = Image.new("RGB", image.size, "white")
            silhouette.paste((150, 150, 150), mask=image.getchannel("A"))
            card = silhouette
        else:
            card = Image.new("RGB", (400, 260), rng.choice(["white", "#f2c200", "#dddddd"]))
            ImageDraw.Draw(card).text((60, 110), rng.choice(["COMING SOON", "PHOTO TO FOLLOW",
                                      "MANAGER'S SPECIAL"]), fill="black", font=font)  # fmt: skip
        out.append(("no_vehicle", ["no_vehicle"], row["sha256"], card))

        # cut_off: crop so 25-60% of the vehicle bounds is outside, left or right
        row, image = rng.choice(sources)
        flat = flatten_on_white(image)
        left, top, right, bottom = _box(row, image)
        cut = int((right - left) * rng.uniform(0.25, 0.6))
        crop = (left + cut, 0, flat.width, flat.height)
        if rng.random() < 0.5:
            crop = (0, 0, right - cut, flat.height)
        out.append(("cut_off", ["cut_off"], row["sha256"], flat.crop(crop)))

        # too_small: vehicle 15-38 px tall (limit: 40 px)
        row, image = rng.choice(sources)
        flat = flatten_on_white(image)
        _, top, _, bottom = _box(row, image)
        scale = rng.randint(15, 38) / max(1, bottom - top)
        small = flat.resize((max(8, round(flat.width * scale)), max(8, round(flat.height * scale))))
        out.append(("too_small", ["too_small"], row["sha256"], small))

        # artifacts: heavy JPEG, down-up scaling or blur
        row, image = rng.choice(sources)
        flat = _fit_width(flatten_on_white(image), 400)
        kind = rng.choice(("jpeg", "updown", "blur"))
        if kind == "jpeg":
            broken = _jpeg(flat, rng.randint(3, 8))
        elif kind == "updown":
            broken = _fit_width(_fit_width(flat, rng.randint(32, 60)), 400)
        else:
            broken = flat.filter(ImageFilter.GaussianBlur(rng.uniform(3, 6)))
        out.append(("artifacts", ["artifacts"], row["sha256"], broken))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("batch", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("data/vehicles/usability/features"))
    parser.add_argument("--output-root", type=Path, default=Path("data/vehicles/usability/reports"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = json.loads((args.batch / "manifest.json").read_text())
    snapshot = Path(manifest["snapshot_path"])
    pool = {r["name"]: r for r in json.loads((args.batch / "pool.json").read_text())}
    with (args.batch / "review.csv").open(newline="") as stream:
        review = list(csv.DictReader(stream))
    if any(not r["label"] for r in review):
        raise SystemExit("review has unlabelled rows; run the agent review first")
    encoder, run = load_run(args.run)
    cache = um.FeatureCache(args.cache, encoder, run["file_sha256"]["model.pt"])

    real = []
    for row in review:
        raw = _snapshot_bytes(snapshot, pool[row["name"]])
        real.append((row, raw))
    rng = random.Random(args.seed)
    usable = [(pool[r["name"]], raw) for r, raw in real if r["label"] == "usable"]
    sources = [(entry, decode_full(raw)) for entry, raw in rng.sample(usable, 400)]
    synthetic = synthesize(rng, sources)

    items, meta = [], []
    for row, raw in real:
        reasons = row["reasons"].split()
        items.append((row["sha256"], raw))
        meta.append(("real", row["label"], reasons, row["sha256"]))
    for recipe, reasons, source, image in synthetic:
        raw = um.encode_png(image)
        sha = hashlib.sha256(raw).hexdigest()
        items.append((sha, raw))
        meta.append((f"synthetic:{recipe}", "unusable", reasons, source))
    features, sizes = cache.features(items)
    labels = torch.tensor([um.targets(label, reasons) for _, label, reasons, _ in meta])

    # Folds grouped by (source) image hash so composites never leak across folds.
    fold_of = {}
    groups = sorted({source for *_, source in meta})
    random.Random(args.seed).shuffle(groups)
    for index, group in enumerate(groups):
        fold_of[group] = index % FOLDS
    folds = torch.tensor([fold_of[source] for *_, source in meta])
    out_of_fold = torch.zeros(len(meta), len(OUTPUTS))
    for fold in range(FOLDS):
        train, test = folds != fold, folds == fold
        head, _ = um.fit_head(features[train], sizes[train], labels[train], seed=args.seed)
        out_of_fold[test] = um.scores(head, features[test], sizes[test])

    unusable_scores = out_of_fold[:, -1].tolist()
    real_usable = [kind == "real" and label == "usable" for kind, label, _, _ in meta]
    threshold = um.choose_threshold(unusable_scores, real_usable, MAX_REJECTION)
    rejected = [s >= threshold for s in unusable_scores]
    counts = defaultdict(lambda: [0, 0])
    for (kind, label, reasons, _), hit in zip(meta, rejected, strict=True):
        if label == "usable":
            counts["real usable (false rejections)"][0] += hit
            counts["real usable (false rejections)"][1] += 1
            continue
        keys = ["all unusable", "real unusable" if kind == "real" else "synthetic unusable"]
        keys += [f"{kind.split(':')[0]} {reason}" for reason in reasons]
        for key in keys:
            counts[key][0] += hit
            counts[key][1] += 1
    created = datetime.now(UTC)
    report = {
        "created_at": created.isoformat(),
        "batch": str(args.batch),
        "orientation_run": run["run_id"],
        "labels": "provisional agent labels (not human-checked)",
        "folds": FOLDS,
        "max_false_rejection": MAX_REJECTION,
        "threshold": threshold,
        "synthetic_per_recipe": PER_RECIPE,
        "recall_at_threshold": {
            k: {"hit": h, "n": n, "rate": h / n} for k, (h, n) in sorted(counts.items())
        },  # fmt: skip
        "reasons": list(REASONS),
        **_code_provenance(),
    }
    output = args.output_root / f"probe-{created:%Y%m%dT%H%M%S.%fZ}-{uuid4().hex}"
    output.mkdir(parents=True)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# Usability probe (frozen orientation features)",
        "",
        f"Provisional agent labels, {FOLDS}-fold CV grouped by source image; threshold "
        f"{threshold:.4f} at <= {MAX_REJECTION:.0%} false rejection of real usable images.",
        "",
        "| Group | Rejected | n | Rate |",
        "|---|---:|---:|---:|",
        *(f"| {k} | {h} | {n} | {h / n:.1%} |" for k, (h, n) in sorted(counts.items())),
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n")
    misses = output / "misses"
    misses.mkdir()
    for index, ((kind, label, _reasons, _), hit) in enumerate(zip(meta, rejected, strict=True)):
        if kind == "real" and label == "unusable" and not hit:
            raw = items[index][1]
            ImageOps.contain(decode_full(raw), (400, 300)).save(misses / f"{index}.png")
    print(output)
    print("\n".join(lines[4:]))


if __name__ == "__main__":
    main()
