#!/usr/bin/env python3
"""One-off agent pseudo-labeling for a prepared vehicle review batch (test pipelines)."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import torch

from huginn.vehicles.dataset import LABEL_FIELDS, PAIR_FIELDS, _snapshot_bytes
from huginn.vehicles.training import decide, image_tensor, load_run

UNKNOWN_REASON = {
    "low_confidence": "insufficient_evidence",
    "score_tie": "insufficient_evidence",
    "model_class": "insufficient_evidence",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("batch", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--annotator-id", default="cursor-agent-pseudo")
    parser.add_argument(
        "--note",
        default="Pipeline test run; pseudo-label from prior CPU run (not human ground truth).",
    )
    args = parser.parse_args()
    batch = args.batch.resolve()
    manifest = json.loads((batch / "manifest.json").read_text())
    snapshot = Path(manifest["snapshot_path"]).resolve()
    candidates = json.loads((batch / "candidates.json").read_text())
    run_path = args.run.resolve()

    model, _run_manifest = load_run(run_path)
    model.eval()
    stamped = datetime.now(UTC).replace(microsecond=0).isoformat()
    by_id: dict[str, dict] = {}

    for rank, row in enumerate(candidates, 1):
        if rank % 100 == 0:
            print(f"labeling {rank}/{len(candidates)}...", flush=True)
        raw = _snapshot_bytes(snapshot, row)
        with torch.inference_mode():
            scores = model(image_tensor(raw).unsqueeze(0)).softmax(dim=1)[0].tolist()
        label, reason = decide(scores)
        unknown_reason = UNKNOWN_REASON[reason] if label == "unknown" else ""
        by_id[row["image_id"]] = {
            "image_id": row["image_id"],
            "path": row["path"],
            "sha256": row["sha256"],
            "label": label,
            "review_status": "reviewed",
            "annotator_type": "agent",
            "annotator_id": args.annotator_id,
            "annotated_at": stamped,
            "unknown_reason": unknown_reason,
            "notes": f"{args.note} run={run_path.name}; reason={reason}.",
            "duplicate_group": row["image_id"],
        }

    parent = {cid: cid for cid in by_id}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    dup_path = batch / "duplicate_review.csv"
    with dup_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        dup_rows = list(reader)
        fieldnames = reader.fieldnames

    for pair in dup_rows:
        a, b = pair["first_id"], pair["second_id"]
        kind = pair["kind"]
        if kind in {"byte", "pixel"}:
            pair["decision"] = "same_group"
            pair["reviewer"] = args.annotator_id
            pair["reviewed_at"] = stamped
            pair["notes"] = "Same bytes/pixels; merged group for pipeline test."
            union(a, b)
            # Equal identity requires one label; keep first id's label.
            by_id[b]["label"] = by_id[a]["label"]
            by_id[b]["unknown_reason"] = by_id[a]["unknown_reason"]
        else:
            pair["decision"] = "different"
            pair["reviewer"] = args.annotator_id
            pair["reviewed_at"] = stamped
            pair["notes"] = (
                "Agent default: treat perceptual suggestion as different unless byte/pixel."
            )

    for row in by_id.values():
        row["duplicate_group"] = find(row["image_id"])

    counts = Counter(r["label"] for r in by_id.values())
    print("class counts:", dict(counts))

    labels_path = batch / "labels.csv"
    with labels_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(LABEL_FIELDS))
        writer.writeheader()
        for row in candidates:
            writer.writerow({k: by_id[row["image_id"]][k] for k in LABEL_FIELDS})

    with dup_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames or list(PAIR_FIELDS))
        writer.writeheader()
        writer.writerows(dup_rows)

    print("wrote", labels_path)
    print("wrote", dup_path)


if __name__ == "__main__":
    main()
