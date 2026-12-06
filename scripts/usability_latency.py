"""Measure the usability head's added CPU latency on real images (batch 1).

For each image (decoded once, outside the timing) it times, interleaved and repeated:
the orientation encoder alone (`encoder(x)`), the combined pass
(`UsabilityModel(encoder, head)(x, size)`) and the head alone on the layer4 map.
Medians per image, then median / p95 over images.

    uv run python scripts/usability_latency.py data/vehicles/usability/runs/<run-id>

Writes data/vehicles/usability/reports/latency-<id>/report.json.
"""

import argparse
import json
import platform
import random
import statistics
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns
from uuid import uuid4

import torch

from huginn.vehicles import usability_model as model
from huginn.vehicles.source import _code_provenance


def _ms(repeats: int, function, *inputs) -> float:
    times = []
    for _ in range(repeats):
        start = perf_counter_ns()
        function(*inputs)
        times.append((perf_counter_ns() - start) / 1e6)
    return statistics.median(times)


def _summary(values: list[float]) -> dict:
    ordered = sorted(values)
    return {
        "median_ms": round(statistics.median(ordered), 3),
        "mean_ms": round(statistics.fmean(ordered), 3),
        "p95_ms": round(ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))], 3),
    }


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--images", type=int, default=100)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, help="torch CPU threads (default: torch's)")
    parser.add_argument("--output-root", type=Path, default=Path("data/vehicles/usability/reports"))
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    manifest, config, head, encoder = model.load_usability_run(args.run)
    dataset = Path(manifest["dataset_path"])
    examples = json.loads((dataset / "examples.json").read_text(encoding="utf-8"))
    rows = sorted((e for e in examples if e["split"] == args.split), key=lambda e: e["name"])
    rows = random.Random(args.seed).sample(rows, min(args.images, len(rows)))
    combined = model.UsabilityModel(encoder, head)

    decode, orientation, both, head_only = [], [], [], []
    for index, row in enumerate(rows):
        raw = (dataset / "images" / row["name"]).read_bytes()
        start = perf_counter_ns()
        x, size = model.image_input(raw)
        decode.append((perf_counter_ns() - start) / 1e6)
        x, size = x.unsqueeze(0), torch.tensor([size])
        layer4, _ = model.encode(encoder, x)
        if index == 0:  # warm-up
            for _ in range(10):
                encoder(x), combined(x, size), head(layer4, size)
        orientation.append(_ms(args.repeats, encoder, x))
        both.append(_ms(args.repeats, combined, x, size))
        head_only.append(_ms(args.repeats, head, layer4, size))

    created = datetime.now(UTC)
    report = {
        "created_at": created.isoformat(),
        "run_id": manifest["run_id"],
        "orientation_run_id": config["orientation_run_id"],
        "images": len(rows),
        "split": args.split,
        "seed": args.seed,
        "repeats": args.repeats,
        "batch_size": 1,
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "decode_and_preprocess": _summary(decode),
        "orientation_forward": _summary(orientation),
        "combined_forward": _summary(both),
        "head_only": _summary(head_only),
        "added_by_head": _summary([b - o for b, o in zip(both, orientation, strict=True)]),
        "environment": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        **_code_provenance(),
    }
    output = args.output_root / f"latency-{created:%Y%m%dT%H%M%S.%fZ}-{uuid4().hex}"
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(output)
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k.endswith(("forward", "only", "head", "preprocess"))
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
