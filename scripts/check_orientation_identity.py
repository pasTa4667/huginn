"""Check that the usability head leaves orientation predictions bit-identical.

For every image of the orientation dataset's split (validation by default) it compares the
orientation logits of the plain orientation run (`training.load_run`, `model(x)`) with the
orientation logits of `UsabilityModel(encoder, head)(x, size)` from the usability run, with
`torch.equal`, and the resulting `vehicles predict` label and reason. Batch 1, CPU.

    uv run python scripts/check_orientation_identity.py data/vehicles/usability/runs/<run-id>

Writes data/vehicles/usability/reports/orientation-identity-<id>/report.json; exits 1 on any
difference.
"""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import torch

from huginn.vehicles import training
from huginn.vehicles import usability_model as model
from huginn.vehicles.source import _code_provenance


@torch.inference_mode()
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--output-root", type=Path, default=Path("data/vehicles/usability/reports"))
    args = parser.parse_args()

    _, config, head, encoder = model.load_usability_run(args.run)
    orientation, orientation_manifest = training.load_run(config["orientation_run_path"])
    orientation.eval()
    combined = model.UsabilityModel(encoder, head).eval()
    dataset = Path(orientation_manifest["dataset_path"])
    ids = set(json.loads((dataset / "splits.json").read_text(encoding="utf-8"))[args.split])
    examples = json.loads((dataset / "examples.json").read_text(encoding="utf-8"))
    rows = sorted((e for e in examples if e["image_id"] in ids), key=lambda e: e["image_id"])

    differences = []
    for row in rows:
        raw = (dataset / "images" / row["path"]).read_bytes()
        x = training.image_tensor(raw).unsqueeze(0)
        _, size = model.image_input(raw)
        plain = orientation(x)
        attached, _ = combined(x, torch.tensor([size]))
        same_label = training.decide(plain.softmax(dim=1)[0].tolist()) == training.decide(
            attached.softmax(dim=1)[0].tolist()
        )
        if not (torch.equal(plain, attached) and same_label):
            differences.append(row["image_id"])

    report_id = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%S.%fZ')}-{uuid4().hex}"
    report = {
        "kind": "orientation-identity",
        "report_id": report_id,
        "usability_run_id": config.get("run_id") or Path(args.run).name,
        "orientation_run_id": orientation_manifest["run_id"],
        "orientation_dataset": str(dataset),
        "split": args.split,
        "images": len(rows),
        "bit_identical": len(rows) - len(differences),
        "differences": differences,
        "torch_threads": torch.get_num_threads(),
        **_code_provenance(),
    }
    output = args.output_root / f"orientation-identity-{report_id}"
    output.mkdir(parents=True)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{output}: {report['bit_identical']}/{len(rows)} bit-identical ({args.split})")
    return 1 if differences or not rows else 0


if __name__ == "__main__":
    sys.exit(main())
