"""Mine supplier images for usability problems with a pretrained COCO detector.

One-off research step before an "image usability" spec: estimates how common
multi-vehicle, no-vehicle and small-vehicle images are, and produces review
candidates. Detections are signals for review, not labels.

    uv run python scripts/mine_vehicle_issues.py data/vehicles/sources/<snapshot-id>

Writes data/vehicles/usability/mining/<id>/: detections.jsonl (every unique image),
candidates-<flag>.csv, sheets/<flag>/NNN.jpg (boxes drawn) and summary.json.
"""

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import torch
from PIL import Image, ImageDraw, ImageOps
from torchvision.models import detection
from torchvision.ops import nms
from torchvision.transforms.functional import to_tensor

from huginn.vehicles.background import decode_full, flatten_on_white
from huginn.vehicles.source import _code_provenance

VEHICLES = {3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}  # COCO category ids
KEEP_SCORE = 0.3  # recorded
VEHICLE_SCORE = 0.5  # counted as a vehicle
SIGNIFICANT = 0.15  # second vehicle box must be >= this share of the largest box's area
SMALL = 0.15  # largest vehicle box below this share of the image area
FLAGS = ("multiple_vehicles", "no_vehicle", "small_vehicle", "undecodable")


def detect(model, device, image: Image.Image) -> list[dict]:
    with torch.inference_mode():
        output = model([to_tensor(image).to(device)])[0]
    boxes, scores, labels = (output[key].cpu() for key in ("boxes", "scores", "labels"))
    keep = torch.tensor([int(label) in VEHICLES for label in labels], dtype=torch.bool)
    keep &= scores >= KEEP_SCORE
    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    order = nms(boxes, scores, 0.5)  # class-agnostic: car and truck boxes on one pickup
    return [
        {
            "label": VEHICLES[int(labels[i])],
            "score": round(float(scores[i]), 4),
            "box": [round(float(v), 1) for v in boxes[i]],
        }
        for i in order
    ]


def signals(row: dict) -> dict:
    width, height = row["width"], row["height"]
    vehicles = [d for d in row["detections"] if d["score"] >= VEHICLE_SCORE]
    areas = sorted((d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]) for d in vehicles)
    areas.reverse()
    significant = [a for a in areas if areas and a >= SIGNIFICANT * areas[0]]
    largest = areas[0] / (width * height) if areas else 0.0
    flags = []
    if len(significant) >= 2:
        flags.append("multiple_vehicles")
    if not vehicles:
        flags.append("no_vehicle")
    elif largest < SMALL:
        flags.append("small_vehicle")
    return {
        "vehicles": len(vehicles),
        "significant_vehicles": len(significant),
        "top_score": max((d["score"] for d in row["detections"]), default=0.0),
        "largest_box_share": round(largest, 4),
        "flags": flags,
    }


def sheet(rows: list[dict], images_root: Path, directory: Path) -> None:
    directory.mkdir(parents=True)
    cell, columns, per_sheet = (240, 170), 5, 40
    for start in range(0, len(rows), per_sheet):
        chunk = rows[start : start + per_sheet]
        lines = -(-len(chunk) // columns)
        page = Image.new("RGB", (columns * cell[0], lines * cell[1]), (60, 60, 60))
        draw = ImageDraw.Draw(page)
        for offset, row in enumerate(chunk):
            image = flatten_on_white(decode_full(images_root / row["path"]))
            marked = image.copy()
            pen = ImageDraw.Draw(marked)
            for d in row["detections"]:
                colour = (230, 30, 30) if d["score"] >= VEHICLE_SCORE else (240, 170, 0)
                pen.rectangle(d["box"], outline=colour, width=max(1, image.width // 150))
            thumb = ImageOps.contain(marked, (cell[0] - 6, cell[1] - 22))
            x, y = offset % columns * cell[0], offset // columns * cell[1]
            page.paste(thumb, (x + 3, y + 19))
            label = f"{start + offset + 1} {row['sha256'][:12]} v{row['vehicles']}"
            draw.text((x + 4, y + 4), f"{label} top {row['top_score']:.2f}", fill=(255, 220, 0))
        page.save(directory / f"{start // per_sheet + 1:03}.jpg", quality=90)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--output-root", type=Path, default=Path("data/vehicles/usability/mining"))
    parser.add_argument("--limit", type=int, help="only the first N unique images (smoke test)")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()

    inventory = json.loads((args.snapshot / "inventory.json").read_text())
    unique = {}
    for row in sorted(inventory, key=lambda row: row["path"]):
        unique.setdefault(row["sha256"], row)
    rows = list(unique.values())[: args.limit]
    weights = detection.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    model = detection.fasterrcnn_resnet50_fpn_v2(weights=weights).eval().to(args.device)

    created = datetime.now(UTC)
    output = args.output_root / f"{created:%Y%m%dT%H%M%S.%fZ}-{uuid4().hex}"
    output.mkdir(parents=True, exist_ok=False)
    images_root = args.snapshot / "images"
    results, started = [], perf_counter()
    with (output / "detections.jsonl").open("x", encoding="utf-8") as stream:
        for index, source in enumerate(rows, start=1):
            row = {"path": source["path"], "sha256": source["sha256"]}
            try:
                image = flatten_on_white(decode_full(images_root / source["path"]))
            except ValueError as exc:
                row |= {"error": str(exc), "flags": ["undecodable"], "detections": []}
            else:
                row |= {"width": image.width, "height": image.height}
                row["detections"] = detect(model, args.device, image)
                row |= signals(row)
            stream.write(json.dumps(row) + "\n")
            results.append(row)
            if index % 250 == 0 or index == len(rows):
                rate = (perf_counter() - started) / index
                print(f"{index}/{len(rows)} {rate * 1000:.0f} ms/img", file=sys.stderr, flush=True)

    counts = Counter(flag for row in results for flag in row["flags"])
    fields = ("path", "sha256", "vehicles", "significant_vehicles", "top_score",
              "largest_box_share", "error")  # fmt: skip
    for flag in FLAGS:
        flagged = [row for row in results if flag in row["flags"]]
        flagged.sort(key=lambda row: (-row.get("significant_vehicles", 0), row.get("top_score", 0)))
        with (output / f"candidates-{flag}.csv").open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(flagged)
        if flagged and flag != "undecodable":
            sheet(flagged, images_root, output / "sheets" / flag)
    summary = {
        "created_at": created.isoformat(),
        "snapshot": str(args.snapshot),
        "unique_images": len(rows),
        "flag_counts": {flag: counts.get(flag, 0) for flag in FLAGS},
        "vehicle_count_histogram": dict(
            sorted(Counter(row.get("significant_vehicles", 0) for row in results).items())
        ),
        "detector": f"torchvision fasterrcnn_resnet50_fpn_v2 {weights.name} (COCO)",
        "device": args.device,
        "thresholds": {
            "recorded_score": KEEP_SCORE,
            "vehicle_score": VEHICLE_SCORE,
            "significant_area_share_of_largest": SIGNIFICANT,
            "small_vehicle_image_share": SMALL,
            "nms_iou_class_agnostic": 0.5,
        },
        "seconds": round(perf_counter() - started, 1),
        "torch": torch.__version__,
        **_code_provenance(),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(output)
    print(json.dumps(summary["flag_counts"]))


if __name__ == "__main__":
    main()
