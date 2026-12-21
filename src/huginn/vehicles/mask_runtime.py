"""Exports of the combined vehicle model and the runtimes that run them.

A ``VehicleModel`` is exported to ONNX (``torch.onnx.export`` on ``torch.export``) and to
CoreML as an ML program in f32 and f16 (``coremltools``). Each runtime wraps one export
as a ``Forward`` callable for the timed path (``mask_model.predict``): numpy in,
(orientation, usability, mask) logits out, with PyTorch's shapes.

Exports are cached by content: the key hashes the model's state dict, the export kind and
the exporter versions, so the same weights are never converted twice and a changed
weight or exporter always gives a new export. ``onnx``, ``onnxscript``, ``onnxruntime``
and ``coremltools`` come from the optional ``background`` group and are imported lazily.
"""

import hashlib
import json
import sys
import tempfile
import warnings
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from .background import _require, session_options
from .mask_model import INPUT, Forward, VehicleModel
from .source import _publish, _safe_absolute

EXPORT_ROOT = "data/vehicles/mask/exports"
EXPORT_VERSION = 2  # bump when the export code changes what a file contains; 2: torch.export
INPUTS = ("x", "size")
OUTPUTS = ("orientation", "usability", "mask")
# Parity with PyTorch on the logits. f32: absolute. f16: relative to the output's largest
# magnitude (at least 1); on random weights the worst was 2.5% (CoreML f16, CPU only,
# mask logits), against 0.4% on all units and 0.25% on CPU + GPU.
TOLERANCE = {"f32": 1e-4, "f16": 5e-2}

# export kind -> (file name, exporter packages whose versions join the cache key)
EXPORTS = {
    "onnx": ("model.onnx", ("torch", "onnx", "onnxscript")),
    "coreml-f32": ("model.mlpackage", ("torch", "coremltools")),
    "coreml-f16": ("model.mlpackage", ("torch", "coremltools")),
}


@dataclass(frozen=True)
class Runtime:
    """One way to run an export: ONNX Runtime with providers, or CoreML on compute units."""

    name: str
    export: str  # a key of EXPORTS
    precision: str  # a key of TOLERANCE
    units: str | None = None  # CoreML compute units; None for the ONNX Runtime CPU EP


RUNTIMES = {
    runtime.name: runtime
    for runtime in [
        Runtime("onnx-cpu", "onnx", "f32"),
        # MLProgram keeps f32; the EP's default NeuralNetwork format computes in f16.
        Runtime("onnx-coreml", "onnx", "f32", "ALL"),
        *(
            Runtime(f"coreml-{label}-{precision}", f"coreml-{precision}", precision, units)
            for label, units in (("all", "ALL"), ("cpu-gpu", "CPU_AND_GPU"), ("cpu", "CPU_ONLY"))
            for precision in ("f32", "f16")
        ),
    ]
}


def runtime(name: str) -> Runtime:
    if name not in RUNTIMES:
        raise ValueError(f"unknown mask runtime {name!r}; known: {', '.join(RUNTIMES)}")
    return RUNTIMES[name]


def unavailable(name: str) -> str | None:
    """Why a runtime can't run on this machine, or None if it can."""
    spec = runtime(name)
    if spec.units is not None and sys.platform != "darwin":
        return "CoreML runs only on macOS"
    packages = ("onnxruntime",) if spec.export == "onnx" else ("coremltools",)
    for package in packages:
        try:
            _require(package)
        except RuntimeError as exc:
            return str(exc)
    if spec.export == "onnx" and spec.units is not None:
        if "CoreMLExecutionProvider" not in _require("onnxruntime").get_available_providers():
            return "this onnxruntime has no CoreML execution provider"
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


def _example(model: VehicleModel) -> tuple[torch.Tensor, torch.Tensor]:
    """Batch-1 inputs fixing the exported shapes (the timed path calls one image at a time)."""
    model.eval()
    return torch.zeros(1, 3, INPUT, INPUT), torch.tensor([[INPUT, INPUT]], dtype=torch.int64)


def _export_onnx(model: VehicleModel, target: Path) -> None:
    """The ``torch.export``-based exporter, weights inside the one file (~45 MB)."""
    torch.onnx.export(
        model,
        _example(model),
        str(target),
        input_names=list(INPUTS),
        output_names=list(OUTPUTS),
        dynamo=True,
        external_data=False,
        verbose=False,
    )


def _export_coreml(model: VehicleModel, target: Path, precision: str) -> None:
    ct = _require("coremltools")
    program = torch.export.export(model, _example(model)).run_decompositions({})
    with warnings.catch_warnings():
        # coremltools calls its own deprecated internals; ours would still show
        warnings.filterwarnings("ignore", category=DeprecationWarning, module="coremltools")
        converted = ct.convert(
            program,
            inputs=[
                ct.TensorType(name="x", shape=(1, 3, INPUT, INPUT), dtype=np.float32),
                ct.TensorType(name="size", shape=(1, 2), dtype=np.int32),  # no int64 in CoreML
            ],
            outputs=[ct.TensorType(name=name) for name in OUTPUTS],
            convert_to="mlprogram",
            compute_precision=(
                ct.precision.FLOAT32 if precision == "f32" else ct.precision.FLOAT16
            ),
            minimum_deployment_target=ct.target.macOS13,
        )
    converted.save(str(target))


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
                _export_coreml(model, staged / filename, kind.removeprefix("coreml-"))
            (staged / "export.json").write_text(json.dumps(record, indent=2) + "\n")
            _publish(staged, destination)
    return destination / filename


def onnx_forward(path: str | Path, *, threads: int, units: str | None = None) -> Forward:
    """ONNX Runtime with explicit thread limits; ``units`` adds the CoreML EP (MLProgram)."""
    ort = _require("onnxruntime")
    providers = ["CPUExecutionProvider"]
    if units is not None:
        options = {"ModelFormat": "MLProgram", "MLComputeUnits": units}
        providers.insert(0, ("CoreMLExecutionProvider", options))
    session = ort.InferenceSession(str(path), session_options(threads), providers=providers)

    def forward(x: np.ndarray, size: np.ndarray):
        return tuple(session.run(list(OUTPUTS), {"x": x, "size": size}))

    return forward


def coreml_forward(path: str | Path, *, units: str) -> Forward:
    """CoreML on ``units`` (ALL, CPU_AND_GPU, CPU_ONLY). CoreML has no thread setting."""
    ct = _require("coremltools")
    model = ct.models.MLModel(str(path), compute_units=getattr(ct.ComputeUnit, units))

    def forward(x: np.ndarray, size: np.ndarray):
        outputs = model.predict({"x": x, "size": size.astype(np.int32)})
        return tuple(np.asarray(outputs[name], dtype=np.float32) for name in OUTPUTS)

    return forward


def session(
    model: VehicleModel, name: str, *, threads: int, cache_root: str | Path = EXPORT_ROOT
) -> Forward:
    """A ``Forward`` for ``model`` on runtime ``name``, exporting it first if needed."""
    spec = runtime(name)
    if reason := unavailable(name):
        raise RuntimeError(f"runtime {name} is unavailable: {reason}")
    path = export(model, spec.export, cache_root=cache_root)
    if spec.export == "onnx":
        return onnx_forward(path, threads=threads, units=spec.units)
    return coreml_forward(path, units=spec.units)


def within_tolerance(actual: np.ndarray, expected: np.ndarray, precision: str) -> bool:
    """f32: absolute; f16: relative to ``expected``'s largest magnitude."""
    difference = float(np.abs(actual - expected).max())
    if precision == "f32":
        return difference <= TOLERANCE["f32"]
    return difference <= TOLERANCE["f16"] * max(float(np.abs(expected).max()), 1.0)
