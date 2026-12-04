#!/usr/bin/env python3
"""Benchmark the full vehicle normalization pipeline per image.

Runs the real `normalize()` (decode -> classify || cutout -> crop/flip/resize -> PNG
write) on a folder of images and reports mean/median/p95/min/max seconds per image.
Outputs go to a throwaway temp dir; inputs are never modified.

By default the classifier and rembg session are warmed once before timing, so the
per-image numbers reflect steady state rather than one-off model startup (which is
reported separately). Use --cold to measure exactly what the CLI would report.

--keep-background swaps rembg for a no-op: images keep their background and only
the orientation pipeline runs (decode, classify, flip-if-left, resize, PNG write).

    uv run python scripts/benchmark_vehicle_normalize.py IMAGES --run RUN \
        [--model u2net] [--shadow-mode off|auto] [--keep-background] [--sequential] \
        [--limit N] [--repeat N]
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import tempfile
from pathlib import Path
from time import perf_counter

from PIL import Image

from huginn.vehicles import normalization as n
from huginn.vehicles import training


def stats(rows: list[dict]) -> dict | None:
    if not rows:
        return None
    rows = sorted(rows, key=lambda r: r["elapsed_seconds"])
    times = [r["elapsed_seconds"] for r in rows]
    return dict(
        count=len(times),
        mean=statistics.fmean(times),
        median=statistics.median(times),
        p95=times[min(len(times) - 1, round(0.95 * (len(times) - 1)))],
        stdev=statistics.stdev(times) if len(times) > 1 else 0.0,
        min=dict(seconds=times[0], input=rows[0]["input"]),
        max=dict(seconds=times[-1], input=rows[-1]["input"]),
    )


def install_warmup(startup: dict) -> None:
    """Pay model startup once, outside per-image timings (still inside total)."""
    create_remover, load_run = n.create_remover, training.load_run

    def warm_remover(model, **kwargs):
        remover = create_remover(model, **kwargs)
        started = perf_counter()
        remover(Image.new("RGB", (64, 64), "white"))
        startup["rembg_seconds"] = perf_counter() - started
        return remover

    def warm_load_run(run):
        classifier, manifest = load_run(run)
        started = perf_counter()
        with tempfile.TemporaryDirectory() as tmp:
            dummy = Path(tmp).resolve() / "warmup.png"
            Image.new("RGB", (64, 64), "white").save(dummy)
            training.predict_loaded(classifier, manifest, dummy)
        startup["classifier_seconds"] = perf_counter() - started
        return classifier, manifest

    n.create_remover, training.load_run = warm_remover, warm_load_run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="image file or directory")
    parser.add_argument("--run", type=Path, required=True, help="selected classifier run")
    parser.add_argument("--model", choices=n.LOCAL_MODELS, default="u2net")
    parser.add_argument("--shadow-mode", choices=["off", "auto"], default="off")
    parser.add_argument("--height", type=int, default=200)
    parser.add_argument("--sequential", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--repeat", type=int, default=1, help="full passes (default 1)")
    parser.add_argument("--cold", action="store_true", help="don't pre-warm models")
    parser.add_argument(
        "--keep-background", action="store_true", help="skip rembg; orientation only"
    )
    parser.add_argument("--json", type=Path, help="also write the report here")
    args = parser.parse_args()
    if args.keep_background and args.shadow_mode != "off":
        parser.error("--keep-background requires --shadow-mode off")

    startup: dict = {}
    if not args.cold:
        install_warmup(startup)
    if args.keep_background:
        # Identity "remover": opaque images keep their full background (the alpha
        # bbox is the whole image, so cropping is a no-op); no model is loaded.
        n.create_remover = lambda model, **kwargs: lambda image: image

    records, passes = [], []
    for index in range(args.repeat):
        with tempfile.TemporaryDirectory() as tmp:
            started = perf_counter()
            result = n.normalize(
                args.source,
                run=args.run,
                output=Path(tmp).resolve() / "out",
                height=args.height,
                model=args.model,
                shadow_mode=args.shadow_mode,
                limit=args.limit,
                sequential=args.sequential,
                started=started,
            )
        records += result["images"]
        timing = result["timing"]
        passes.append({"pass": index + 1, "total_seconds": timing["total_seconds"], **startup})
        print(
            f"pass {index + 1}/{args.repeat}: {timing['attempted']} images, "
            f"{timing['exported']} exported, {timing['skipped']} skipped, "
            f"{timing['errors']} errors, total {timing['total_seconds']:.2f}s",
            flush=True,
        )

    exported = [r for r in records if r["status"] == "exported"]
    report = dict(
        settings=dict(
            source=str(args.source),
            run=str(args.run),
            model=args.model,
            shadow_mode=args.shadow_mode,
            mode="sequential" if args.sequential else "parallel",
            height=args.height,
            limit=args.limit,
            repeat=args.repeat,
            warmed=not args.cold,
            keep_background=args.keep_background,
        ),
        environment=dict(system=platform.platform(), python=platform.python_version()),
        passes=passes,
        per_image_seconds=dict(
            exported=stats(exported),
            all_attempted=stats(records),
            **{
                f"by_alpha_source_{key}": stats(
                    [r for r in exported if r.get("alpha_source") == key]
                )
                for key in ("existing", "rembg")
            },
        ),
        counts={
            s: sum(r["status"] == s for r in records) for s in ("exported", "skipped", "error")
        },
    )

    e = report["per_image_seconds"]["exported"]
    if e:
        print(
            f"\nper exported image ({e['count']}): mean {e['mean'] * 1000:.0f} ms, "
            f"median {e['median'] * 1000:.0f} ms, p95 {e['p95'] * 1000:.0f} ms, "
            f"min {e['min']['seconds'] * 1000:.0f} ms, max {e['max']['seconds'] * 1000:.0f} ms"
        )
        print(f"  slowest: {e['max']['input']}")
    else:
        print("\nno images exported; per-image statistics unavailable")
    text = json.dumps(report, indent=2)
    print(text)
    if args.json:
        args.json.write_text(text + "\n")
    return int(report["counts"]["error"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
