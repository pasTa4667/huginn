"""Quick background-removal baseline: rembg vs direct onnxruntime, u2net vs u2netp.

Measures single-image latency (decode excluded, mask + alpha application
included) on a fixed, seeded sample of opaque source images, and mask agreement
with the current rembg/u2net path. Writes a visual comparison sheet.

    uv run --with onnx python scripts/benchmark_background_baseline.py [--limit 60]

The "aspect" variants rewrite the fixed 320x320 ONNX input to dynamic H/W (the
network is fully convolutional) and keep the source aspect ratio: long side
320, both sides rounded to a multiple of 32. Needs `onnx` (only for that
rewrite), hence `--with onnx`.
"""

import argparse
import json
import random
import statistics
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
from PIL import Image
from rembg import new_session, remove

from huginn.vehicles.normalization import decode_full

SOURCES = Path("data/vehicles/sources/20261201T092816.068320Z-c5982ae8d3dd4135886c98e6179171b9")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def sample(limit: int, seed: int = 0) -> list[Path]:
    rows = json.loads((SOURCES / "inventory.json").read_text())
    seen, paths = set(), []
    for row in rows:
        if row["sha256"] in seen or Path(row["path"]).suffix.lower() not in {
            ".jpg",
            ".jpeg",
            ".png",
            ".webp",
        }:
            continue
        seen.add(row["sha256"])
        paths.append(SOURCES / "images" / row["path"])
    random.Random(seed).shuffle(paths)
    chosen = []
    for path in paths:
        try:
            image = decode_full(path)
        except Exception:
            continue
        if image.getchannel("A").getextrema()[0] == 255:  # opaque only: needs a model
            chosen.append((path, image))
        if len(chosen) == limit:
            break
    return chosen


def dynamic_model(model_path: str, out_dir: Path) -> str:
    import onnx

    graph = onnx.load(model_path)
    for value in [graph.graph.input[0], *graph.graph.output]:
        for dim, name in zip(value.type.tensor_type.shape.dim[2:], "hw", strict=True):
            dim.ClearField("dim_value")
            dim.dim_param = name
    del graph.graph.value_info[:]
    out = out_dir / (Path(model_path).stem + "_dynamic.onnx")
    onnx.save(graph, str(out))
    return str(out)


def aspect_size(image: Image.Image, long_side: int = 320) -> tuple[int, int]:
    scale = long_side / max(image.size)
    return tuple(max(32, round(side * scale / 32) * 32) for side in image.size)


def direct_remover(model_path: str, providers: list[str], *, aspect: bool = False):
    """Minimal rembg-equivalent u2net inference, without rembg's PIL-heavy path."""
    options = ort.SessionOptions()
    session = ort.InferenceSession(model_path, options, providers=providers)
    name = session.get_inputs()[0].name
    fixed = (320, 320)

    def remove_background(image: Image.Image) -> Image.Image:
        size = aspect_size(image) if aspect else fixed
        rgb = image.convert("RGB").resize(size, Image.Resampling.BILINEAR)
        x = np.asarray(rgb, dtype=np.float32)
        x = (x / max(float(x.max()), 1e-6) - MEAN) / STD
        pred = session.run(None, {name: x.transpose(2, 0, 1)[None]})[0][0, 0]
        pred = (pred - pred.min()) / max(float(pred.max() - pred.min()), 1e-6)
        mask = Image.fromarray((pred * 255).astype(np.uint8), "L")
        mask = mask.resize(image.size, Image.Resampling.BILINEAR)
        out = image.copy()
        out.putalpha(mask)
        return out

    return remove_background


def rembg_remover(model: str):
    session = new_session(model, providers=["CPUExecutionProvider"])
    return lambda image: remove(image, session=session)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a >= 128, b >= 128
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 1.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--out", type=Path, default=Path("data/vehicles/normalized/baseline-bench"))
    args = parser.parse_args()

    images = sample(args.limit)
    model_dir = Path.home() / ".rembg/models"
    model_path = {m: str(model_dir / m / f"{m}.onnx") for m in ("u2net", "u2netp")}
    rembg_remover("u2net"), rembg_remover("u2netp")  # ensure weights are downloaded
    args.out.mkdir(parents=True, exist_ok=True)
    dynamic = {m: dynamic_model(path, args.out) for m, path in model_path.items()}
    cpu, coreml = ["CPUExecutionProvider"], ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    variants = {
        "rembg u2net (current)": lambda: rembg_remover("u2net"),
        "rembg u2netp": lambda: rembg_remover("u2netp"),
        "direct u2net cpu": lambda: direct_remover(model_path["u2net"], cpu),
        "direct u2netp cpu": lambda: direct_remover(model_path["u2netp"], cpu),
        "direct u2net coreml": lambda: direct_remover(model_path["u2net"], coreml),
        "direct u2netp coreml": lambda: direct_remover(model_path["u2netp"], coreml),
        "direct u2net cpu aspect": lambda: direct_remover(dynamic["u2net"], cpu, aspect=True),
        "direct u2netp cpu aspect": lambda: direct_remover(dynamic["u2netp"], cpu, aspect=True),
        "direct u2netp coreml aspect": lambda: direct_remover(
            dynamic["u2netp"], coreml, aspect=True
        ),
    }
    pixels = [im.width * im.height for _, im in images]
    print(
        f"{len(images)} opaque unique images; median {statistics.median(pixels) / 1e3:.0f} kpx,"
        f" max {max(pixels) / 1e6:.2f} Mpx\n"
    )
    results, alphas = {}, {}
    for label, factory in variants.items():
        started = perf_counter()
        remover = factory()
        for _, image in images[:3]:  # warm-up (CoreML compiles on first run)
            remover(image)
        setup = perf_counter() - started
        times, outs = [], []
        for _, image in images:
            t = perf_counter()
            outs.append(np.asarray(remover(image).getchannel("A")))
            times.append((perf_counter() - t) * 1000)
        alphas[label] = outs
        reference = alphas["rembg u2net (current)"]
        results[label] = dict(
            setup_and_warmup_s=round(setup, 2),
            mean_ms=round(statistics.mean(times), 1),
            p50_ms=round(statistics.median(times), 1),
            p95_ms=round(float(np.percentile(times, 95)), 1),
            max_ms=round(max(times), 1),
            iou_vs_current=round(statistics.mean(map(iou, outs, reference)), 4),
            mean_abs_alpha_diff=round(
                statistics.mean(
                    float(np.abs(a.astype(int) - r.astype(int)).mean())
                    for a, r in zip(outs, reference, strict=True)
                ),
                2,
            ),
        )
        row = results[label]
        print(
            f"{label:28} mean {row['mean_ms']:7.1f}  p50 {row['p50_ms']:7.1f}  "
            f"p95 {row['p95_ms']:7.1f}  max {row['max_ms']:7.1f} ms   "
            f"IoU {row['iou_vs_current']:.3f}  |Δα| {row['mean_abs_alpha_diff']:5.2f}  "
            f"(setup {row['setup_and_warmup_s']} s)"
        )

    (args.out / "results.json").write_text(
        json.dumps(dict(images=[str(p) for p, _ in images], results=results), indent=2) + "\n"
    )
    # Sheet: original | rembg u2net | direct u2netp cpu, on a dark backdrop.
    shown = ["rembg u2net (current)", "direct u2netp cpu", "direct u2netp cpu aspect"]
    cell_w, cell_h, rows = 220, 130, min(24, len(images))
    sheet = Image.new("RGB", (cell_w * (1 + len(shown)), cell_h * rows), (40, 40, 48))
    for i, (_, image) in enumerate(images[:rows]):
        cells = [image] + [image.copy() for _ in shown]
        for cell, label in zip(cells[1:], shown, strict=True):
            cell.putalpha(Image.fromarray(alphas[label][i]))
        for j, cell in enumerate(cells):
            cell = cell.copy()
            cell.thumbnail((cell_w - 4, cell_h - 4))
            sheet.paste(cell, (j * cell_w + 2, i * cell_h + 2), cell)
    sheet.save(args.out / "sheet.png")
    print(f"\nwrote {args.out / 'results.json'} and {args.out / 'sheet.png'}")


if __name__ == "__main__":
    main()
