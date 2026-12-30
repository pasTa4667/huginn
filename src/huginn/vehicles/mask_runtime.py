"""Exports of the combined vehicle model and the two runtimes that run it.

A ``VehicleModel`` runs in PyTorch, the reference, or is exported to ONNX
(``torch.onnx.export`` on ``torch.export``) for ONNX Runtime on the CPU, which suits
production. Each runtime is a ``Forward`` callable for the timed path
(``mask_model.predict``): numpy in, (orientation, usability, mask) logits out, with
PyTorch's shapes.

Exports are cached by content: the key hashes the model's state dict, the export kind and
the exporter versions, so the same weights are never converted twice and a changed
weight or exporter always gives a new export. ``onnx``, ``onnxscript`` and
``onnxruntime`` come from the optional ``background`` group and are imported lazily.

For ``vision``, the model is also written as safetensors, with batch norm folded into the
convolutions (docs/vehicle-mask-export.md). ``export_run`` publishes a trained run in both
forms, each checked against PyTorch on the validation images. ``evaluate_run`` scores a trained
run on one runtime, on the validation images and the held-out composites. ``final_test``
scores it on the frozen set, once.
"""

import copy
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path, PurePosixPath
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn.utils import fuse_conv_bn_eval

from .background import _require, decode_full, session_options
from .background_eval import WARMUP, _json, _new_id, _peak_rss, environment, load_frozen_set
from .evaluation import _reserve
from .mask_data import MaskDataset, _checked, load_mask_dataset
from .mask_model import (
    DESIGNS,
    GOAL_P95_MS,
    INPUT,
    MAX_P95_MS,
    MEASURED_SIZE,
    STAGES,
    WEBP,
    Evaluation,
    Forward,
    Item,
    VehicleModel,
    _answers,
    decoder,
    evaluate_items,
    load_mask_run,
    model_input,
    parameter_counts,
    predict,
    publish_report,
    stage_latency,
    torch_forward,
)
from .mask_synthetic import load_composites
from .source import _code_provenance, _publish, _safe_absolute, _sha256
from .training import CLASS_ORDER, CONFIG
from .usability_data import OUTPUTS as USABILITY_OUTPUTS
from .usability_model import load_usability_run

EXPORT_ROOT = "data/vehicles/mask/exports"
EXPORT_VERSION = 2  # bump when the export code changes what a file contains; 2: torch.export
INPUTS = ("x", "size")
OUTPUTS = ("orientation", "usability", "mask")
# Parity with PyTorch on the logits: a share of the output's largest magnitude, which counts
# as at least the floor. Rounding grows with the logits, and a trained mask's reach 50.
# So 1e-4 up to 10; the trained w64e needed at most 67% of what's allowed.
TOLERANCE = 1e-5
FLOOR = 10

RUNTIMES = ("torch-cpu", "onnx-cpu")
PARITY_REFERENCE = "torch-cpu"
LOGITS_RULE = (
    "every image's logits within the tolerance of PyTorch CPU, per output: "
    f"{TOLERANCE:g} of the largest magnitude (at least {FLOOR})"
)
PARITY_RULE = (
    f"{LOGITS_RULE}; orientation and usability decide the same, unless PyTorch was within the "
    "tolerance of the threshold"
)

# export kind -> (file name, exporter packages whose versions join the cache key)
EXPORTS = {
    "safetensors": ("model.safetensors", ("torch",)),
    "onnx": ("model.onnx", ("torch", "onnx", "onnxscript")),
}


def check_runtime(name: str) -> None:
    if name not in RUNTIMES:
        raise ValueError(f"unknown mask runtime {name!r}; known: {', '.join(RUNTIMES)}")


def unavailable(name: str) -> str | None:
    """Why a runtime can't run on this machine, or None if it can."""
    check_runtime(name)
    if name == "onnx-cpu":
        try:
            _require("onnxruntime")
        except RuntimeError as exc:
            return str(exc)
    return None


def model_sha256(model: torch.nn.Module) -> str:
    """SHA-256 over every state-dict entry: name, dtype, shape and bytes, in order."""
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        tensor = tensor.detach().cpu().contiguous()
        header = f"{name}\0{tensor.dtype}\0{tuple(tensor.shape)}\0".encode()
        digest.update(header)
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _export_onnx(model: VehicleModel, target: Path) -> None:
    """The ``torch.export``-based exporter, weights inside the one file (~45 MB).

    Batch-1 inputs fix the exported shapes: the timed path calls one image at a time.
    """
    torch.onnx.export(
        model.eval(),
        (torch.zeros(1, 3, INPUT, INPUT), torch.tensor([[INPUT, INPUT]], dtype=torch.int64)),
        str(target),
        input_names=list(INPUTS),
        output_names=list(OUTPUTS),
        dynamo=True,
        external_data=False,
        verbose=False,
    )


def folded(model: VehicleModel) -> VehicleModel:
    """A copy in eval mode with every batch norm folded into the convolution before it, which
    gets a bias. The answers stay the same up to rounding, and no batch norm is left."""
    model = copy.deepcopy(model).eval()
    for parent in list(model.modules()):
        previous = None
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.BatchNorm2d):
                setattr(parent, previous, fuse_conv_bn_eval(getattr(parent, previous), child))
                setattr(parent, name, nn.Identity())
            previous = name
    return model


def write_safetensors(tensors: dict[str, torch.Tensor], path: Path) -> None:
    """The safetensors format: the header's length as u64, a JSON header padded to 8 bytes,
    then every tensor's raw data in the header's order, all little-endian. Only float32."""
    header, end = {}, 0
    for name, tensor in tensors.items():
        if tensor.dtype != torch.float32:
            raise ValueError(f"{name}: only float32 can be written, not {tensor.dtype}")
        start, end = end, end + 4 * tensor.numel()
        header[name] = {"dtype": "F32", "shape": list(tensor.shape), "data_offsets": [start, end]}
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    with path.open("wb") as stream:
        stream.write(struct.pack("<Q", len(encoded)) + encoded)
        for tensor in tensors.values():
            stream.write(tensor.numpy().astype("<f4").tobytes())


def export(model: VehicleModel, kind: str, *, cache_root: str | Path = EXPORT_ROOT) -> Path:
    """The export file of ``model`` as ``kind``, converted once and then reused.

    ``<cache_root>/<key>/`` holds the file and ``export.json`` (kind, model SHA-256,
    exporter versions); it is staged and published atomically.
    """
    if kind not in EXPORTS:
        raise ValueError(f"unknown export {kind!r}; known: {', '.join(EXPORTS)}")
    filename, packages = EXPORTS[kind]
    for package in packages:
        _require(package)  # a clear message without the optional group
    record = {
        "format_version": EXPORT_VERSION,
        "kind": kind,
        "model_sha256": model_sha256(model),
        "versions": {package: version(package) for package in packages},
    }
    key = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    root = _safe_absolute(cache_root)
    destination = root / key
    if not (destination / filename).exists():
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".export-", dir=root) as temporary:
            staged = Path(temporary) / "export"
            staged.mkdir()
            if kind == "onnx":
                _export_onnx(model, staged / filename)
            else:
                write_safetensors(folded(model).state_dict(), staged / filename)
            (staged / "export.json").write_text(json.dumps(record, indent=2) + "\n")
            _publish(staged, destination)
    return destination / filename


def onnx_forward(path: str | Path, *, threads: int) -> Forward:
    """ONNX Runtime on the CPU with explicit thread limits."""
    ort = _require("onnxruntime")
    session = ort.InferenceSession(
        str(path), session_options(threads), providers=["CPUExecutionProvider"]
    )

    def forward(x: np.ndarray, size: np.ndarray):
        return tuple(session.run(list(OUTPUTS), {"x": x, "size": size}))

    return forward


def safetensors_forward(model: VehicleModel, path: str | Path) -> Forward:
    """PyTorch with the file's weights, read by the official reader; ``model`` gives only the
    architecture. The package comes with ``transformers``."""
    from safetensors.torch import load_file

    loaded = folded(model)
    loaded.load_state_dict(load_file(path))  # strict: every tensor, and no other
    return torch_forward(loaded)


def session(
    model: VehicleModel, name: str, *, threads: int, cache_root: str | Path = EXPORT_ROOT
) -> Forward:
    """A ``Forward`` for ``model`` on runtime ``name``, exporting it first if needed.

    PyTorch's thread count is process-wide, so ``threads`` applies to ONNX Runtime only;
    the budget sets torch's limits in each measuring process (``limit_threads``).
    """
    if reason := unavailable(name):
        raise RuntimeError(f"runtime {name} is unavailable: {reason}")
    if name == "torch-cpu":
        return torch_forward(model)
    return onnx_forward(export(model, "onnx", cache_root=cache_root), threads=threads)


def tolerance(expected: np.ndarray) -> float:
    """A share of ``expected``'s largest magnitude, which counts as at least the floor."""
    return TOLERANCE * max(float(np.abs(expected).max()), FLOOR)


def within_tolerance(actual: np.ndarray, expected: np.ndarray) -> bool:
    return float(np.abs(actual - expected).max()) <= tolerance(expected)


# --- exports of a trained run -----------------------------------------------------------

BUNDLE_ROOT = "data/vehicles/mask/models"
BUNDLE_THREADS = 4  # ONNX Runtime's, as on the target


def _logit(score: float) -> float:
    return math.log(score / (1 - score))


def _margins(outputs, usability_threshold: float) -> dict[str, float]:
    """Per head, how far the logits are from the nearest point where the decision changes.

    Orientation decides on the softmax of two logits, so on their difference.
    """
    orientation, usability, _ = outputs
    left, right = map(float, orientation[0])
    unusable = float(usability[0, USABILITY_OUTPUTS.index("unusable")])
    return {
        "orientation": abs(abs(left - right) - _logit(CONFIG["threshold"])),
        "usability": abs(unusable - _logit(usability_threshold)),
    }


def _decisions(outputs, usability_threshold: float) -> dict[str, dict]:
    """Per head the decision and its score: P(first class) and P(unusable)."""
    orientation, usability = _answers(outputs[0][0], outputs[1][0], usability_threshold)
    return {
        "orientation": {
            "decision": orientation["label"],
            "score": orientation["scores"][CLASS_ORDER[0]],
        },
        "usability": {"decision": usability["decision"], "score": usability["unusable_score"]},
    }


def compare(
    items: Iterable[tuple[str, np.ndarray, np.ndarray]],
    reference: Forward,
    forwards: dict[str, Forward],
    *,
    usability_threshold: float,
) -> list[dict]:
    """Every ``Forward`` next to ``reference`` on each (name, x, size).

    Per runtime: the largest absolute difference per output, the largest difference of the
    mask's alpha (0–1), whether every image is within tolerance, and each changed decision
    with its scores. A changed decision is allowed if the reference was within the tolerance
    of the threshold; for orientation that is twice the logits' one, as both may move.
    """
    checks = {
        name: {
            "runtime": name,
            "images": 0,
            "max_abs": dict.fromkeys(OUTPUTS, 0.0),
            "largest_logit": dict.fromkeys(OUTPUTS, 0.0),
            "max_alpha": 0.0,
            "within_tolerance": True,
            "disagreements": [],
        }
        for name in forwards
    }
    for item, x, size in items:
        expected = reference(x, size)
        wanted, margins = (f(expected, usability_threshold) for f in (_decisions, _margins))
        alpha = torch.from_numpy(expected[2]).sigmoid()
        for name, forward in forwards.items():
            actual, check = forward(x, size), checks[name]
            if not all(np.isfinite(output).all() for output in actual):
                raise ValueError(f"{name}: nonfinite logits for {item}")
            check["images"] += 1
            for output, got, want in zip(OUTPUTS, actual, expected, strict=True):
                for key, value in (("max_abs", got - want), ("largest_logit", want)):
                    check[key][output] = max(check[key][output], float(np.abs(value).max()))
                check["within_tolerance"] &= within_tolerance(got, want)
            difference = (torch.from_numpy(actual[2]).sigmoid() - alpha).abs().max().item()
            check["max_alpha"] = max(check["max_alpha"], difference)
            found = _decisions(actual, usability_threshold)
            for index, head in enumerate(wanted):
                if found[head]["decision"] == wanted[head]["decision"]:
                    continue
                allowance = tolerance(expected[index]) * (2 - index)
                check["disagreements"].append(
                    {
                        "name": item,
                        "head": head,
                        "expected": wanted[head],
                        "actual": found[head],
                        "margin": margins[head],
                        "tolerance": allowance,
                        "allowed": margins[head] <= allowance,
                    }
                )
    for check in checks.values():
        allowed = all(change["allowed"] for change in check["disagreements"])
        check["passed"] = check["within_tolerance"] and allowed
    return list(checks.values())


def _run_dataset(trained: dict) -> MaskDataset:
    """The dataset of a run's manifest, which must not have changed since the training."""
    path = _safe_absolute(trained["dataset"])
    _checked(path, "manifest.json", trained["dataset_manifest_sha256"])
    return load_mask_dataset(path)


def export_run(
    run: str | Path,
    *,
    output_root: str | Path = BUNDLE_ROOT,
    cache_root: str | Path = EXPORT_ROOT,
    log: Callable[[str], None] = lambda _: None,
) -> Path:
    """Publish a trained run as safetensors and ONNX under a new id.

    Each file is compared with PyTorch on all validation images of the run's dataset
    (``compare``). ``manifest.json`` names the run, the thresholds, the
    files with their checksums and the comparison; ``summary.md`` shows it. A failed comparison
    is published too, with ``parity.passed`` false. Smoke runs are refused.
    """
    provenance = _code_provenance()
    run, root = _safe_absolute(run), _safe_absolute(output_root)
    trained, model, threshold = load_mask_run(run)
    data = _run_dataset(trained)
    paths = {kind: export(model, kind, cache_root=cache_root) for kind in EXPORTS}
    files = {"safetensors": paths["safetensors"].name, "onnx-cpu": paths["onnx"].name}
    forwards = {
        "safetensors": safetensors_forward(model, paths["safetensors"]),
        "onnx-cpu": onnx_forward(paths["onnx"], threads=BUNDLE_THREADS),
    }
    rows = [row for row in data.examples if row["split"] == "validation"]
    log(f"comparing {len(forwards)} files with PyTorch on {len(rows)} validation images")
    items = ((row["name"], *model_input(decode_full(data.image(row)))) for row in rows)
    checks = compare(items, torch_forward(model), forwards, usability_threshold=threshold)
    for check in checks:
        log(f"{check['runtime']}: {_verdict(check)}")
    checks = [{"file": files[check["runtime"]], **check} for check in checks]

    created, export_id = _new_id()
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mask-export-", dir=root) as temporary:
        staged = Path(temporary) / "export"
        staged.mkdir()
        for path in paths.values():
            shutil.copyfile(path, staged / path.name)
        records = {
            kind: json.loads((path.parent / "export.json").read_text())
            for kind, path in paths.items()
        }
        manifest = {
            "format_version": 1,
            "kind": "mask-export",
            "export_id": export_id,
            "created_at": created.isoformat(),
            "run": str(run),
            "run_id": trained["run_id"],
            "run_manifest_sha256": _sha256(run / "manifest.json"),
            "design": trained["design"],
            "dataset_id": trained["dataset_id"],
            "model_sha256": model_sha256(model),
            "inputs": list(INPUTS),
            "outputs": list(OUTPUTS),
            "preprocessing": CONFIG["preprocessing"],
            "class_order": list(CLASS_ORDER),
            "usability_outputs": list(USABILITY_OUTPUTS),
            "thresholds": {"orientation": CONFIG["threshold"], "usability": threshold},
            "files": {
                path.name: {"export": kind, "versions": records[kind]["versions"]}
                for kind, path in paths.items()
            },
            "file_sha256": {path.name: _sha256(staged / path.name) for path in paths.values()},
            "parity": {
                "reference": PARITY_REFERENCE,
                "split": "validation",
                "threads": BUNDLE_THREADS,
                "rule": PARITY_RULE,
                "checks": checks,
                "passed": all(check["passed"] for check in checks),
            },
            "environment": _budget_environment(),
            **provenance,
        }
        _json(staged / "manifest.json", manifest)
        (staged / "summary.md").write_text(_export_summary(manifest), encoding="utf-8")
        _publish(staged, root / export_id)
    return root / export_id


def _verdict(check: dict) -> str:
    changed = check["disagreements"]
    outside = sum(not change["allowed"] for change in changed)
    return (
        f"{'within' if check['within_tolerance'] else 'NOT within'} tolerance, max "
        + ", ".join(f"{output} {value:.1e}" for output, value in check["max_abs"].items())
        + f"; {len(changed)} changed decisions, {outside} not allowed"
    )


def _export_summary(manifest: dict) -> str:
    parity = manifest["parity"]
    lines = [
        f"# Mask export {manifest['export_id']}",
        "",
        f"Run `{manifest['run_id']}` ({manifest['design']}), created {manifest['created_at']}.",
        "",
        f"**{'Passed' if parity['passed'] else 'Failed'}.** Rule: {parity['rule']}.",
        "",
        f"## Compared with {parity['reference']} on the validation images",
        "",
        "Largest absolute difference of the logits over the images; for the alpha, of the 224 "
        "mask after the sigmoid.",
        "",
        "| runtime | file | images | "
        + " | ".join(OUTPUTS)
        + " | alpha | within tolerance | changed decisions | not allowed |",
        "|---|---|---:|" + "---:|" * (len(OUTPUTS) + 1) + "---|---:|---:|",
    ]
    for check in parity["checks"]:
        cells = " | ".join(f"{check['max_abs'][output]:.1e}" for output in OUTPUTS)
        changed = check["disagreements"]
        lines.append(
            f"| {check['runtime']} | `{check['file']}` | {check['images']} | {cells} | "
            f"{check['max_alpha']:.1e} | "
            f"{'yes' if check['within_tolerance'] else '**no**'} | {len(changed)} | "
            f"{sum(not change['allowed'] for change in changed)} |"
        )
    largest = ", ".join(f"{k} {v:.1f}" for k, v in parity["checks"][0]["largest_logit"].items())
    lines += ["", f"Largest logits of the reference: {largest}."]
    changes = [
        (check["runtime"], change)
        for check in parity["checks"]
        for change in check["disagreements"]
    ]
    if changes:
        lines += [
            "",
            "## Changed decisions",
            "",
            f"Scores: P({CLASS_ORDER[0]}) for orientation, P(unusable) for usability. The margin "
            "is the reference's distance to the threshold, in logits.",
            "",
            "| runtime | image | head | PyTorch | runtime's | margin | tolerance | allowed |",
            "|---|---|---|---|---|---:|---:|---|",
        ]
        for name, change in changes:
            before, after = (
                f"{side['decision']} {side['score']:.5f}"
                for side in (change["expected"], change["actual"])
            )
            lines.append(
                f"| {name} | {change['name']} | {change['head']} | {before} | {after} | "
                f"{change['margin']:.1e} | {change['tolerance']:.1e} | "
                f"{'yes' if change['allowed'] else '**no**'} |"
            )
    return "\n".join(lines) + "\n"


# --- evaluation of a trained run --------------------------------------------------------

REPORTS_ROOT = "data/vehicles/mask/reports"
EVALUATION_TIMEOUT_S = 3600.0


def score_run(
    run: Path, name: str, threads: int, cache_root: Path
) -> tuple[Evaluation, Evaluation, dict | None]:
    """A trained run on runtime ``name``: its dataset's validation images, its held-out
    composites, and the runtime next to PyTorch on the validation images (``compare``).

    There is no comparison for PyTorch on the CPU, which is the reference.
    """
    trained, model, threshold = load_mask_run(run)
    data = _run_dataset(trained)
    synthetic = _safe_absolute(trained["synthetic"])
    _checked(synthetic, "manifest.json", trained["synthetic_manifest_sha256"])
    pasted = load_composites(synthetic, data)
    held_out = [item for item in pasted.items if item["split"] == "validation"]
    real = [
        Item(row["name"], data.image(row), data.label(row))
        for row in data.examples
        if row["split"] == "validation"
    ]
    forward = session(model, name, threads=threads, cache_root=cache_root)
    evaluation = evaluate_items(real, forward, usability_threshold=threshold)
    composites = evaluate_items(
        [Item(item["id"], pasted.image(item), pasted.label(item)) for item in held_out],
        forward,
        usability_threshold=threshold,
    )
    for row, item in zip(composites.images, held_out, strict=True):
        row["background"] = item["background"]
        row["shadow"] = item["params"]["shadow"] is not None
    if name == PARITY_REFERENCE:
        return evaluation, composites, None
    (check,) = compare(
        ((item.name, *model_input(decode_full(item.raw))) for item in real),
        torch_forward(model),
        {name: forward},
        usability_threshold=threshold,
    )
    agreement = {"reference": PARITY_REFERENCE, "rule": PARITY_RULE, "verdict": _verdict(check)}
    return evaluation, composites, {**agreement, **check}


def evaluate_run(
    run: str | Path,
    *,
    runtime_name: str,
    threads: int = BUNDLE_THREADS,
    output_root: str | Path = REPORTS_ROOT,
    cache_root: str | Path = EXPORT_ROOT,
    isolate: bool = True,
    timeout: float = EVALUATION_TIMEOUT_S,
) -> Path:
    """Score a trained run on validation through the timed path, and publish the report.

    The bars apply to the dataset's real validation images only. The held-out composites and
    the decisions that differ from PyTorch's are reported next to them. The frozen test set
    is never opened. Smoke runs are refused.

    Everything runs in a fresh process limited to ``threads``, unless ``isolate`` is false;
    then no limits are set but ONNX Runtime's.
    """
    run, root, cache = map(_safe_absolute, (run, output_root, cache_root))
    if threads < 1:
        raise ValueError(f"threads must be at least 1: {threads}")
    if reason := unavailable(runtime_name):
        raise RuntimeError(f"runtime {runtime_name} is unavailable: {reason}")
    trained, model, threshold = load_mask_run(run)  # refuse a bad run here, early
    task = {"run": run, "name": runtime_name, "threads": threads, "cache_root": cache}
    evaluation, composites, agreement = (
        _isolated(task, timeout, "score") if isolate else score_run(**task)
    )
    cpu = cpu_info()
    context = {
        "run": str(run),
        "run_id": trained["run_id"],
        "run_manifest_sha256": _sha256(run / "manifest.json"),
        "model_sha256": model_sha256(model),
        "design": trained["design"],
        "split": "validation",
        "dataset_id": trained["dataset_id"],
        "synthetic_id": trained["synthetic_id"],
        "usability_threshold": threshold,
        "runtime": runtime_name,
        "threads": threads,
        "thread_limits": thread_limits(runtime_name, threads) if isolate else None,
    }
    return publish_report(
        evaluation,
        output_root=root,
        context=context,
        composites=composites,
        agreement=agreement,
        warnings=[cpu["warning"]] if cpu["warning"] else [],
    )


# --- the final test, once ---------------------------------------------------------------

# The background remover the mask head replaces, on the same frozen set (SPEC.md, "Known
# inputs"). Its reports are gone, so these rounded numbers are all there is.
REPLACED = {
    "name": "u2net-aspect",
    "iou": 0.982,
    "min_group_iou": 0.975,
    "edge_leakage": 0.0043,
    "p95_ms": 295.0,
    "measured": "Apple M3 Pro, ONNX Runtime CPU, 4 threads, PNG output",
}


def target_latency(
    reports: Iterable[str | Path],
    *,
    run_sha256: str,
    frozen_sha256: str,
    design: str,
    runtime: str,
    threads: int,
    onnx_sha256: str | None,
) -> dict:
    """The times budget reports from the target give for exactly this run, file and set.

    The slowest report at ``MEASURED_SIZE`` px decides; other sizes are only listed.
    """
    measured = []
    for path in map(_safe_absolute, reports):
        report = json.loads((path / "report.json").read_text(encoding="utf-8"))
        if report["kind"] != "mask-budget":
            raise ValueError(f"not a mask budget report: {path}")
        if report["warnings"]:
            raise ValueError(f"not measured on the target: {path}: {report['warnings'][0]}")
        if report["context"].get("run_manifest_sha256") != run_sha256:
            raise ValueError(f"latency of another run: {path}")
        if report["frozen_set"]["manifest_sha256"] != frozen_sha256:
            raise ValueError(f"latency on another frozen set: {path}")
        if runtime == "onnx-cpu" and report["context"].get("onnx_sha256") != onnx_sha256:
            raise ValueError(f"latency of another ONNX file: {path}")
        pair = (design, runtime, threads, "ok")
        rows = [
            row
            for row in report["runs"]
            if (row["design"], row["runtime"], row["threads"], row["status"]) == pair
        ]
        if not rows:
            raise ValueError(f"no latency for {design} on {runtime} at {threads} threads: {path}")
        measured.append(
            {
                "report_id": report["report_id"],
                "max_side_px": report["output"]["max_side_px"],
                "cpu": report["cpu"]["model"],
                "latency_ms": rows[0]["latency_ms"],
            }
        )
    deciding = [entry for entry in measured if entry["max_side_px"] == MEASURED_SIZE]
    if not deciding:
        raise ValueError(f"the final test needs a latency report at {MEASURED_SIZE} px")
    slowest = max(deciding, key=lambda entry: entry["latency_ms"]["total"]["p95"])
    return {"threads": threads, "latency_ms": slowest["latency_ms"], "reports": measured}


def score_frozen(run: Path, frozen: Path, name: str, threads: int, cache_root: Path) -> Evaluation:
    """A trained run on runtime ``name``, on the frozen set's images and references."""
    _, model, threshold = load_mask_run(run)
    items = []
    for item in load_frozen_set(frozen)[1]:
        with Image.open(frozen / "references" / item["reference"]) as reference:
            raw = (frozen / "images" / item["name"]).read_bytes()
            items.append(Item(item["name"], raw, reference.convert("L")))
    forward = session(model, name, threads=threads, cache_root=cache_root)
    return evaluate_items(items, forward, usability_threshold=threshold)


def final_test(
    run: str | Path,
    *,
    runtime_name: str,
    latency: Iterable[str | Path],
    approve_checkpoint_c: bool = False,
    approve_final_test: bool = False,
    threads: int = BUNDLE_THREADS,
    output_root: str | Path = REPORTS_ROOT,
    cache_root: str | Path = EXPORT_ROOT,
    isolate: bool = True,
    timeout: float = EVALUATION_TIMEOUT_S,
) -> Path:
    """Score a trained run on the frozen set it was kept away from. This works once per set.

    Everything that can be checked is checked first. Then the set's entry in the ledger next
    to it is reserved, and only then does the model see an image. A failed or interrupted
    test stays used. Quality is scored here; the latency verdict comes from ``latency``, the
    budget reports from the target (``target_latency``).
    """
    if not approve_checkpoint_c:
        raise ValueError("checkpoint C approval required; use --approve-checkpoint-c")
    if not approve_final_test:
        raise ValueError("separate final-test approval required; use --approve-final-test")
    run, root, cache = map(_safe_absolute, (run, output_root, cache_root))
    if threads < 1:
        raise ValueError(f"threads must be at least 1: {threads}")
    if reason := unavailable(runtime_name):
        raise RuntimeError(f"runtime {runtime_name} is unavailable: {reason}")
    trained, model, threshold = load_mask_run(run)
    dataset = _safe_absolute(trained["dataset"])
    _checked(dataset, "manifest.json", trained["dataset_manifest_sha256"])
    kept_out = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    frozen = _safe_absolute(kept_out["frozen_set"])
    frozen_sha256 = kept_out["frozen_manifest_sha256"]
    _checked(frozen, "manifest.json", frozen_sha256)
    load_frozen_set(frozen)  # every image and reference, by its checksum
    run_sha256 = _sha256(run / "manifest.json")
    onnx_sha256 = None
    if runtime_name == "onnx-cpu":
        onnx_sha256 = _sha256(export(model, "onnx", cache_root=cache))
    target = target_latency(
        latency,
        run_sha256=run_sha256,
        frozen_sha256=frozen_sha256,
        design=trained["design"],
        runtime=runtime_name,
        threads=threads,
        onnx_sha256=onnx_sha256,
    )
    context = {
        "run": str(run),
        "run_id": trained["run_id"],
        "run_manifest_sha256": run_sha256,
        "design": trained["design"],
        "split": "test",
        "frozen_set": str(frozen),
        "frozen_manifest_sha256": frozen_sha256,
        "usability_threshold": threshold,
        "runtime": runtime_name,
        "onnx_sha256": onnx_sha256,
        "threads": threads,
        "thread_limits": thread_limits(runtime_name, threads) if isolate else None,
    }
    root.mkdir(parents=True, exist_ok=True)
    record = {"reserved_at": datetime.now(UTC).isoformat(), "output_root": str(root), **context}
    _reserve(frozen.parent / ".final-test-evaluations", frozen_sha256, record)

    task = {
        "run": run,
        "frozen": frozen,
        "name": runtime_name,
        "threads": threads,
        "cache_root": cache,
    }
    evaluation = _isolated(task, timeout, "test") if isolate else score_frozen(**task)
    return publish_report(
        evaluation, output_root=root, context=context, target=target, replaced=REPLACED
    )


# --- latency budget --------------------------------------------------------------------

BUDGET_ROOT = "data/vehicles/mask/budget"
DECODER_SEED = 0  # untrained decoders: the same weights, so exports are reused across runs
UNTRAINED = (
    "Untrained decoders: the mask is ~0.5 everywhere, so encoding is at its largest. The output "
    "is the whole image"
)
PAIR_TIMEOUT_S = 900.0  # a hung conversion or compiler fails its pair, not the budget


class MeasureError(RuntimeError):
    """A measuring process failed, hung or died; the message is reported as is."""


@dataclass(frozen=True)
class BudgetModel:
    """Builds the measured model inside the measuring process: the usability run's frozen
    encoder and head with an untrained decoder of the design, seeded with DECODER_SEED."""

    usability_run: str
    cache_root: str

    def unavailable(self, name: str) -> str | None:
        return unavailable(name)

    def __call__(self, design: str, name: str, threads: int) -> Forward:
        _, _, head, encoder = load_usability_run(self.usability_run)
        torch.manual_seed(DECODER_SEED)
        vehicle = VehicleModel(encoder, head, decoder(design))
        return session(vehicle, name, threads=threads, cache_root=self.cache_root)


def budget_model(
    usability_run: str | Path, *, cache_root: str | Path = EXPORT_ROOT
) -> tuple[BudgetModel, float, dict]:
    """The budget's model factory, the run's usability threshold and the report context."""
    run, cache = _safe_absolute(usability_run), _safe_absolute(cache_root)
    manifest, config, _, _ = load_usability_run(run)  # verified once here, early
    context = {
        "usability_run": str(run),
        "usability_run_id": manifest["run_id"],
        "usability_manifest_sha256": _sha256(run / "manifest.json"),
        "decoder_seed": DECODER_SEED,
        "export_cache": str(cache),
    }
    return BudgetModel(str(run), str(cache)), config["threshold"], context


@dataclass(frozen=True)
class TrainedModel:
    """Builds a trained run's model inside the measuring process. ONNX Runtime opens ``onnx``
    if it's given, for example an int8 copy, and the run's own export otherwise."""

    run: str
    onnx: str | None
    cache_root: str

    def unavailable(self, name: str) -> str | None:
        return unavailable(name)

    def __call__(self, design: str, name: str, threads: int) -> Forward:
        if name == "onnx-cpu" and self.onnx:
            return onnx_forward(self.onnx, threads=threads)
        _, vehicle, _ = load_mask_run(self.run)
        return session(vehicle, name, threads=threads, cache_root=self.cache_root)


def trained_model(
    run: str | Path, *, onnx: str | Path | None = None, cache_root: str | Path = EXPORT_ROOT
) -> tuple[TrainedModel, float, dict]:
    """The budget's model factory for a trained run, its usability threshold and the report
    context, whose ``design`` is the only one to measure. Smoke runs are refused."""
    run, cache = _safe_absolute(run), _safe_absolute(cache_root)
    manifest, _, threshold = load_mask_run(run)  # verified once here, early
    file = None if onnx is None else _safe_absolute(onnx)
    context = {
        "run": str(run),
        "run_id": manifest["run_id"],
        "run_manifest_sha256": _sha256(run / "manifest.json"),
        "design": manifest["design"],
        "onnx": file and str(file),
        "onnx_sha256": file and _sha256(file),
        "export_cache": str(cache),
    }
    return TrainedModel(str(run), context["onnx"], str(cache)), threshold, context


def thread_limits(name: str, threads: int) -> dict:
    """What a measuring process limits: torch always (it also runs preprocessing and the
    mask), and ONNX Runtime's intra- and inter-op threads."""
    return {"torch": threads, "onnxruntime": threads if name == "onnx-cpu" else None}


def limit_threads(threads: int) -> None:
    """Process-wide torch limits; only before any parallel work, so only in a fresh process."""
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(threads)


def within_budget(p95: float) -> dict:
    return {"within_60_ms": p95 <= MAX_P95_MS, "within_30_ms": p95 <= GOAL_P95_MS}


def frozen_images(frozen: str | Path) -> tuple[dict, list[str]]:
    """A frozen set's manifest and image names, every image verified. References are
    never opened: the budget times images only."""
    frozen = _safe_absolute(frozen)
    manifest = json.loads((frozen / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("kind") != "background-eval-frozen":
        raise ValueError(f"not a frozen background evaluation set: {frozen}")
    names = []
    for item in manifest["items"]:
        name = item["name"]
        if PurePosixPath(name).name != name:
            raise ValueError(f"unsafe name in frozen set: {name!r}")
        if _sha256(frozen / "images" / name) != item["sha256"]:
            raise ValueError(f"image checksum mismatch: {name}")
        names.append(name)
    if not names:
        raise ValueError("frozen set has no images")
    return manifest, names


def measure(
    frozen: Path,
    names: list[str],
    factory,
    design: str,
    name: str,
    threads: int,
    usability_threshold: float,
    warmup: int,
    size: int,
    clock=perf_counter,
) -> dict:
    """One (design, runtime, threads) pair: build, ``warmup`` untimed images, then one timed
    call per image through ``predict``, with outputs of at most ``size`` px on the longer
    side. Nothing is scored."""
    options = {
        "usability_threshold": usability_threshold,
        "width": size,
        "height": size,
        "clock": clock,
    }
    raws = [(frozen / "images" / image).read_bytes() for image in names]
    started = clock()
    forward = factory(design, name, threads)
    for raw in raws[:warmup]:
        predict(raw, forward, **options)
    setup_s = clock() - started
    rows = []
    for image, raw in zip(names, raws, strict=True):
        result = predict(raw, forward, **options)
        rows.append(
            {
                "name": image,
                "width": result.alpha.width,
                "height": result.alpha.height,
                "empty": result.empty,
                "times_ms": result.times_ms,
                "total_ms": result.total_ms,
            }
        )
    return {"setup_s": setup_s, "images": rows, "peak_rss_bytes": _peak_rss()}


def parity(
    frozen: Path,
    names: list[str],
    factory,
    design: str,
    name: str,
    threads: int,
    usability_threshold: float,
) -> dict:
    """Runtime ``name`` next to PyTorch CPU on every image's model input (``compare``)."""
    items = (
        (image, *model_input(decode_full((frozen / "images" / image).read_bytes())))
        for image in names
    )
    (check,) = compare(
        items,
        factory(design, PARITY_REFERENCE, threads),
        {name: factory(design, name, threads)},
        usability_threshold=usability_threshold,
    )
    return check


_JOBS = {"measure": measure, "parity": parity, "score": score_run, "test": score_frozen}


def _child(connection, job: str, task: dict) -> None:
    try:
        limit_threads(task["threads"])
        message = ("ok", _JOBS[job](**task))
    except Exception as exc:  # reported by the parent; the other pairs still run
        message = ("error", f"{type(exc).__name__}: {exc}")
    connection.send(message)
    connection.close()


def _isolated(task: dict, timeout: float, job: str = "measure") -> dict:
    """One of ``_JOBS`` in a fresh spawned process with its own thread limits and RSS."""
    context = get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_child, args=(sender, job, task), daemon=True)
    process.start()
    sender.close()
    try:
        if not receiver.poll(timeout):
            process.kill()
            raise MeasureError(f"no result after {timeout:g} s")
        try:
            status, value = receiver.recv()
        except EOFError:
            process.join()
            raise MeasureError(f"measuring process exited with code {process.exitcode}") from None
    finally:
        receiver.close()
        process.join(60)
        if process.is_alive():
            process.kill()
            process.join()
    if status != "ok":
        raise MeasureError(value)
    return value


ZEN4 = "Zen 4 (AuthenticAMD, CPU family 25, AVX-512)"


def _sysctl(*names: str) -> str:
    try:
        return subprocess.check_output(["sysctl", *names], text=True)
    except (OSError, subprocess.CalledProcessError):
        return ""


def _macos_cpu() -> dict:
    values = dict(
        line.split(": ", 1)
        for line in _sysctl(
            "machdep.cpu.brand_string", "hw.physicalcpu", "hw.logicalcpu"
        ).splitlines()
        if ": " in line
    )
    flags = [
        line.split(": ")[0].removeprefix("hw.optional.")
        for line in _sysctl("hw.optional").splitlines()
        if line.endswith(": 1")
    ]
    return {
        "model": values.get("machdep.cpu.brand_string"),
        "vendor": "Apple" if sys.platform == "darwin" else None,
        "family": None,
        "model_number": None,
        "logical_cpus": int(values.get("hw.logicalcpu", 0)) or None,
        "cores": int(values.get("hw.physicalcpu", 0)) or None,
        "flags": flags,
    }


def _linux_cpu(cpuinfo: str) -> dict:
    processors = [
        dict(
            (key.strip(), value.strip())
            for key, value in (line.split(":", 1) for line in block.splitlines() if ":" in line)
        )
        for block in cpuinfo.strip().split("\n\n")
        if block.strip()
    ]
    first = processors[0] if processors else {}

    def number(key):
        return int(first[key]) if first.get(key, "").isdigit() else None

    cores = {(p.get("physical id"), p.get("core id")) for p in processors if "core id" in p}
    return {
        "model": first.get("model name"),
        "vendor": first.get("vendor_id"),
        "family": number("cpu family"),
        "model_number": number("model"),
        "logical_cpus": len(processors) or None,
        "cores": len(cores) or None,
        "flags": first.get("flags", "").split(),
    }


def cpu_info(cpuinfo: str | None = None) -> dict:
    """Model, vendor, family, logical CPUs, cores, usable CPUs and flags of this host,
    from ``cpuinfo`` (``/proc/cpuinfo``'s text; read here on Linux) or macOS's sysctl.

    The x86 target is Zen 4: AuthenticAMD, family 25 (Zen 3 too) with AVX-512 (Zen 4
    only). Any other host gets a ``warning``: its timings don't decide the budget.
    """
    if cpuinfo is None and Path("/proc/cpuinfo").exists():
        cpuinfo = Path("/proc/cpuinfo").read_text(errors="replace")
    record = _linux_cpu(cpuinfo) if cpuinfo is not None else _macos_cpu()
    record["flags"] = sorted(set(record["flags"]))
    record["usable_cpus"] = (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    )
    zen4 = (
        record["vendor"] == "AuthenticAMD"
        and record["family"] == 25
        and "avx512f" in record["flags"]
    )
    record["zen4"] = zen4
    record["warning"] = (
        None
        if zen4
        else f"not Zen 4: {record['model'] or 'unknown CPU'} is not the x86 target "
        f"({ZEN4}); these timings don't decide the budget"
    )
    return record


def _budget_environment() -> dict:
    from importlib.metadata import PackageNotFoundError

    def package(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    return {
        **environment(),
        "torch": torch.__version__,
        "onnxscript": package("onnxscript"),
    }


def _error(exc: Exception) -> str:
    return str(exc) if isinstance(exc, MeasureError) else f"{type(exc).__name__}: {exc}"


def _parity_checks(
    frozen: Path,
    names: list[str],
    factory,
    runs: list[dict],
    *,
    usability_threshold,
    isolate,
    timeout,
    log,
) -> list[dict]:
    """``parity`` for every measured design × runtime but the reference, at the first
    thread count it was measured with; runtimes that weren't measured are skipped."""
    checks, seen = [], set()
    for run in runs:
        pair = (run["design"], run["runtime"])
        if run["status"] != "ok" or run["runtime"] == PARITY_REFERENCE or pair in seen:
            continue
        seen.add(pair)
        task = {
            "frozen": frozen,
            "names": names,
            "factory": factory,
            "design": run["design"],
            "name": run["runtime"],
            "threads": run["threads"],
            "usability_threshold": usability_threshold,
        }
        check = {key: run[key] for key in ("design", "runtime", "threads")}
        try:
            result = _isolated(task, timeout, "parity") if isolate else parity(**task)
            check |= {"status": "ok", **result}
            outcome = (
                f"{'within' if result['within_tolerance'] else 'NOT within'} tolerance, max "
                + ", ".join(f"{k} {v:.1e}" for k, v in result["max_abs"].items())
                + f"; {len(result['disagreements'])} changed decisions"
            )
        except Exception as exc:  # recorded; the other checks still run
            check |= {"status": "failed", "error": _error(exc)}
            outcome = f"failed: {check['error']}"
        checks.append(check)
        if log is not None:
            log(f"[parity] {pair[0]} × {pair[1]} vs {PARITY_REFERENCE}: {outcome}")
    return checks


def budget(
    frozen: str | Path,
    factory,
    *,
    usability_threshold: float,
    designs=tuple(DESIGNS),
    runtimes=RUNTIMES,
    threads=(1, 4, 8),
    size: int = MEASURED_SIZE,
    output_root: str | Path = BUDGET_ROOT,
    isolate: bool = True,
    clock=perf_counter,
    timeout: float = PAIR_TIMEOUT_S,
    warmup: int = WARMUP,
    context: dict | None = None,
    trained: bool = False,
    log=None,
) -> Path:
    """Every design × runtime × thread count through the timed path on a frozen set's
    images, with outputs of at most ``size`` px on the longer side; ``report.json`` and
    ``summary.md`` published under a new id.

    ``factory(design, runtime, threads)`` returns a ``Forward``; ``factory.unavailable``
    says why a runtime can't run here. Each pair runs in a fresh spawned process unless
    ``isolate`` is false (then ``clock`` times it and no limits are set). A failed, hung
    or crashed pair is recorded and the others still run. Every measured runtime but
    PyTorch CPU is then checked against it (``parity``), isolated the same way. The
    report records the CPU (``cpu_info``) and warns off Zen 4. Without ``trained`` it says
    that the decoders are untrained. ``log`` gets one line per pair and per parity check.
    """
    designs, runtimes, threads = list(designs), list(runtimes), list(threads)
    for name in runtimes:
        check_runtime(name)
    for design in designs:
        if design not in DESIGNS:
            raise ValueError(f"unknown mask design {design!r}; known: {', '.join(DESIGNS)}")
    if not (designs and runtimes and threads) or min(threads) < 1:
        raise ValueError("need at least one design, one runtime and thread counts >= 1")
    if size < 1:
        raise ValueError(f"the output size must be at least 1 px: {size}")
    frozen = _safe_absolute(frozen)
    manifest, names = frozen_images(frozen)
    parameters = parameter_counts()
    runs = []
    total = len(designs) * len(runtimes) * len(threads)

    def done(run: dict) -> None:
        runs.append(run)
        if log is not None:
            outcome = (
                f"p95 {run['latency_ms']['total']['p95']:.1f} ms"
                if run["status"] == "ok"
                else f"{run['status']}: {run['error']}"
            )
            log(
                f"[{len(runs)}/{total}] {run['design']} × {run['runtime']} × "
                f"{run['threads']} threads: {outcome}"
            )

    for design in designs:
        for name in runtimes:
            for count in threads:
                run = {
                    "design": design,
                    "runtime": name,
                    "threads": count,
                    "isolated": isolate,
                    "thread_limits": thread_limits(name, count) if isolate else None,
                }
                if reason := factory.unavailable(name):
                    done({**run, "status": "unavailable", "error": reason})
                    continue
                task = {
                    "frozen": frozen,
                    "names": names,
                    "factory": factory,
                    "design": design,
                    "name": name,
                    "threads": count,
                    "usability_threshold": usability_threshold,
                    "warmup": warmup,
                    "size": size,
                }
                try:
                    result = _isolated(task, timeout) if isolate else measure(**task, clock=clock)
                except Exception as exc:  # recorded per pair; the others still run
                    done({**run, "status": "failed", "error": _error(exc)})
                    continue
                latency = stage_latency(result["images"])
                done(
                    {
                        **run,
                        "status": "ok",
                        "setup_s": result["setup_s"],
                        "peak_rss_bytes": result["peak_rss_bytes"],
                        "latency_ms": latency,
                        **within_budget(latency["total"]["p95"]),
                        "images": result["images"],
                    }
                )
    checks = _parity_checks(
        frozen,
        names,
        factory,
        runs,
        usability_threshold=usability_threshold,
        isolate=isolate,
        timeout=timeout,
        log=log,
    )
    ok = [run for run in runs if run["status"] == "ok"]
    cpu = cpu_info()
    created, report_id = _new_id()
    results = {
        "format_version": 1,
        "kind": "mask-budget",
        "report_id": report_id,
        "created_at": created.isoformat(),
        "context": dict(context or {}),
        "frozen_set": {
            "path": str(frozen),
            "frozen_id": manifest.get("frozen_id"),
            "manifest_sha256": _sha256(frozen / "manifest.json"),
            "count": len(names),
        },
        "designs": {design: parameters[design] for design in designs},
        "runtimes": runtimes,
        "threads": threads,
        "warmup": warmup,
        "timeout_s": timeout,
        "output": {"format": "WebP", **WEBP, "max_side_px": size},
        "rule": (
            f"p95 end to end (decode, preprocess, forward, mask, WebP encode) <= "
            f"{MAX_P95_MS:.0f} ms; the goal is <= {GOAL_P95_MS:.0f} ms"
        ),
        "within": {
            f"{limit:.0f}_ms": [
                [run["design"], run["runtime"], run["threads"]]
                for run in ok
                if run[f"within_{limit:.0f}_ms"]
            ]
            for limit in (MAX_P95_MS, GOAL_P95_MS)
        },
        "runs": runs,
        "parity": {
            "reference": PARITY_REFERENCE,
            "rule": LOGITS_RULE,
            "checks": checks,
            "within_tolerance": all(
                check["status"] == "ok" and check["within_tolerance"] for check in checks
            ),
        },
        "cpu": cpu,
        "warnings": [cpu["warning"]] if cpu["warning"] else [],
        "environment": _budget_environment(),
        "caveat": (
            ("The output is the vehicle" if trained else UNTRAINED)
            + f" as a WebP (quality {WEBP['quality']}, method {WEBP['method']}), at most "
            f"{size} px on the longer side. Vehicles labelled left are mirrored. Thread limits "
            "apply to torch (preprocessing and the mask included) and ONNX Runtime."
        ),
        **_code_provenance(),
    }
    root = _safe_absolute(output_root)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mask-budget-", dir=root) as temporary:
        staged = Path(temporary) / "budget"
        staged.mkdir()
        _json(staged / "report.json", results)
        (staged / "summary.md").write_text(_budget_summary(results), encoding="utf-8")
        destination = root / report_id
        _publish(staged, destination)
    return destination


def _cell(run: dict, key: str) -> str:
    value = run["latency_ms"][key]
    return f"{value['p50']:.1f} / {value['p95']:.1f}"


def _budget_summary(results: dict) -> str:
    threads, runs = results["threads"], results["runs"]
    lines = [
        f"# Mask latency budget {results['report_id']}",
        "",
        f"Frozen set `{results['frozen_set']['frozen_id']}`, {results['frozen_set']['count']} "
        f"images, {results['warmup']} warm-up images per pair, created "
        f"{results['created_at']}. Context: "
        + (", ".join(f"{k} `{v}`" for k, v in results["context"].items()) or "none")
        + ".",
        "",
        f"Rule: {results['rule']}.",
        "",
        f"Caveat: {results['caveat']}",
        "",
        *(f"**Warning: {warning}.**\n" for warning in results["warnings"]),
        "## p95 end to end (ms); ✓ within 60 ms, ✓✓ within 30 ms",
        "",
        "| design | params | runtime | " + " | ".join(f"{t} threads" for t in threads) + " |",
        "|---|---:|---|" + "---:|" * len(threads),
    ]
    by_pair = {(run["design"], run["runtime"], run["threads"]): run for run in runs}
    for design, parameters in results["designs"].items():
        for name in results["runtimes"]:
            cells = []
            for count in threads:
                run = by_pair[(design, name, count)]
                if run["status"] != "ok":
                    cells.append(run["status"])
                    continue
                mark = " ✓✓" if run["within_30_ms"] else " ✓" if run["within_60_ms"] else ""
                cells.append(f"{run['latency_ms']['total']['p95']:.1f}{mark}")
            lines.append(f"| {design} | {parameters:,} | {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Per stage, p50 / p95 (ms)",
        "",
        "| design | runtime | threads | "
        + " | ".join(STAGES)
        + " | total | setup s | peak RSS MiB |",
        "|---|---|---:|" + "---:|" * (len(STAGES) + 3),
    ]
    for run in runs:
        if run["status"] != "ok":
            continue
        cells = [_cell(run, key) for key in (*STAGES, "total")]
        lines.append(
            f"| {run['design']} | {run['runtime']} | {run['threads']} | "
            + " | ".join(cells)
            + f" | {run['setup_s']:.1f} | {run['peak_rss_bytes'] / 2**20:.0f} |"
        )
    problems = [run for run in runs if run["status"] != "ok"]
    if problems:
        lines += ["", "## Not measured", ""]
        for run in problems:
            lines.append(
                f"- {run['design']} × {run['runtime']} × {run['threads']} threads: "
                f"{run['status']}: {run['error']}"
            )
    parity = results["parity"]
    if parity["checks"]:
        lines += [
            "",
            f"## Parity with {parity['reference']}",
            "",
            f"Rule: {parity['rule']}. Largest absolute difference over the images; alpha is the "
            "mask's, 0 to 1. Decisions are orientation and usability; which ones changed is in "
            "`report.json`.",
            "",
            "| design | runtime | threads | images | "
            + " | ".join(OUTPUTS)
            + " | alpha | within tolerance | changed decisions |",
            "|---|---|---:|---:|" + "---:|" * len(OUTPUTS) + "---:|---|---:|",
        ]
        for check in parity["checks"]:
            head = f"| {check['design']} | {check['runtime']} | {check['threads']} | "
            if check["status"] != "ok":
                blank = " | ".join("" for _ in OUTPUTS)
                lines.append(f"{head}– | {blank} | | failed: {check['error']} | |")
                continue
            cells = " | ".join(f"{check['max_abs'][output]:.1e}" for output in OUTPUTS)
            verdict = "yes" if check["within_tolerance"] else "**no**"
            lines.append(
                f"{head}{check['images']} | {cells} | {check['max_alpha']:.1e} | {verdict} | "
                f"{len(check['disagreements'])} |"
            )
    env, cpu = results["environment"], results["cpu"]
    lines += [
        "",
        "## Environment",
        "",
        f"CPU: {cpu['model'] or 'unknown'}; vendor {cpu['vendor']}, family {cpu['family']}, "
        f"model {cpu['model_number']}; {cpu['cores']} cores, {cpu['logical_cpus']} logical, "
        f"{cpu['usable_cpus']} usable; AVX-512 "
        f"{'yes' if 'avx512f' in cpu['flags'] else 'no'}; Zen 4: "
        f"{'yes' if cpu['zen4'] else 'no'}. Flags in `report.json`.",
        "",
        f"{env['cpu']} ({env['cpu_count']} logical CPUs, {env['machine']}), {env['os']}; "
        f"Python {env['python']}, torch {env['torch']}, onnxruntime {env['onnxruntime']}, "
        f"onnxscript {env['onnxscript']}, numpy {env['numpy']}, Pillow {env['pillow']}.",
    ]
    return "\n".join(lines) + "\n"
