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
from multiprocessing import get_context
from pathlib import Path, PurePosixPath
from time import perf_counter

import numpy as np
import torch

from .background import _require, session_options
from .background_eval import WARMUP, _json, _new_id, _peak_rss, environment
from .mask_model import (
    DESIGNS,
    INPUT,
    MAX_P95_MS,
    STAGES,
    Forward,
    VehicleModel,
    decoder,
    parameter_counts,
    predict,
    stage_latency,
    torch_forward,
)
from .source import _code_provenance, _publish, _safe_absolute, _sha256
from .usability_model import load_usability_run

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
    """One way to run the model: PyTorch on a device, ONNX Runtime with providers, or
    CoreML on compute units."""

    name: str
    export: str | None  # a key of EXPORTS; None for PyTorch, which runs the model itself
    precision: str  # a key of TOLERANCE
    units: str | None = None  # CoreML compute units; None for the ONNX Runtime CPU EP
    device: str | None = None  # PyTorch device


RUNTIMES = {
    runtime.name: runtime
    for runtime in [
        Runtime("torch-cpu", None, "f32", device="cpu"),
        Runtime("torch-mps", None, "f32", device="mps"),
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
    if spec.export is None:
        if spec.device == "mps" and not torch.backends.mps.is_available():
            return "MPS is not available on this machine"
        return None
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
    """A ``Forward`` for ``model`` on runtime ``name``, exporting it first if needed.

    PyTorch's thread count is process-wide, so ``threads`` applies to ONNX Runtime only;
    the budget sets torch's limits in each measuring process (``limit_threads``).
    """
    spec = runtime(name)
    if reason := unavailable(name):
        raise RuntimeError(f"runtime {name} is unavailable: {reason}")
    if spec.export is None:
        return torch_forward(model, spec.device)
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


# --- latency budget --------------------------------------------------------------------

BUDGET_ROOT = "data/vehicles/mask/budget"
TARGET_P95_MS = 15.0  # vision's direction; the bar is MAX_P95_MS
DECODER_SEED = 0  # untrained decoders: the same weights, so exports are reused across runs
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


def thread_limits(name: str, threads: int) -> dict:
    """What a measuring process limits: torch always (it also runs preprocessing and the
    mask), ONNX Runtime's intra- and inter-op threads, CoreML only its compute units."""
    spec = runtime(name)
    return {
        "torch": threads,
        "onnxruntime": threads if spec.export == "onnx" else None,
        "coreml_units": spec.units,
    }


def limit_threads(threads: int) -> None:
    """Process-wide torch limits; only before any parallel work, so only in a fresh process."""
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(threads)


def within_budget(p95: float) -> dict:
    return {"within_30_ms": p95 <= MAX_P95_MS, "within_15_ms": p95 <= TARGET_P95_MS}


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
    clock=perf_counter,
) -> dict:
    """One (design, runtime, threads) pair: build, ``warmup`` untimed images, then one timed
    call per image through ``predict``. Nothing is scored."""
    raws = [(frozen / "images" / image).read_bytes() for image in names]
    started = clock()
    forward = factory(design, name, threads)
    for raw in raws[:warmup]:
        predict(raw, forward, usability_threshold=usability_threshold, clock=clock)
    setup_s = clock() - started
    rows = []
    for image, raw in zip(names, raws, strict=True):
        result = predict(raw, forward, usability_threshold=usability_threshold, clock=clock)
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


def _child(connection, task: dict) -> None:
    try:
        limit_threads(task["threads"])
        message = ("ok", measure(**task))
    except Exception as exc:  # reported by the parent; the other pairs still run
        message = ("error", f"{type(exc).__name__}: {exc}")
    connection.send(message)
    connection.close()


def _isolated(task: dict, timeout: float) -> dict:
    """``measure`` in a fresh spawned process with its own thread limits and RSS."""
    context = get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_child, args=(sender, task), daemon=True)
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
        "coremltools": package("coremltools"),
        "mps": torch.backends.mps.is_available(),
    }


def budget(
    frozen: str | Path,
    factory,
    *,
    usability_threshold: float,
    designs=tuple(DESIGNS),
    runtimes=tuple(RUNTIMES),
    threads=(1, 4, 8),
    output_root: str | Path = BUDGET_ROOT,
    isolate: bool = True,
    clock=perf_counter,
    timeout: float = PAIR_TIMEOUT_S,
    warmup: int = WARMUP,
    context: dict | None = None,
    log=None,
) -> Path:
    """Every design × runtime × thread count through the timed path on a frozen set's
    images; ``report.json`` and ``summary.md`` published under a new id.

    ``factory(design, runtime, threads)`` returns a ``Forward``; ``factory.unavailable``
    says why a runtime can't run here. Each pair runs in a fresh spawned process unless
    ``isolate`` is false (then ``clock`` times it and no limits are set). A failed, hung
    or crashed pair is recorded and the others still run. ``log`` gets one line per pair.
    """
    designs, runtimes, threads = list(designs), list(runtimes), list(threads)
    for name in runtimes:
        runtime(name)
    for design in designs:
        if design not in DESIGNS:
            raise ValueError(f"unknown mask design {design!r}; known: {', '.join(DESIGNS)}")
    if not (designs and runtimes and threads) or min(threads) < 1:
        raise ValueError("need at least one design, one runtime and thread counts >= 1")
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
                }
                try:
                    result = _isolated(task, timeout) if isolate else measure(**task, clock=clock)
                except Exception as exc:  # recorded per pair; the others still run
                    error = (
                        str(exc)
                        if isinstance(exc, MeasureError)
                        else f"{type(exc).__name__}: {exc}"
                    )
                    done({**run, "status": "failed", "error": error})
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
    ok = [run for run in runs if run["status"] == "ok"]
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
        "rule": (
            f"p95 end to end (decode, preprocess, forward, mask, PNG encode) <= "
            f"{MAX_P95_MS:.0f} ms; <= {TARGET_P95_MS:.0f} ms marked for vision"
        ),
        "within": {
            f"{limit:.0f}_ms": [
                [run["design"], run["runtime"], run["threads"]]
                for run in ok
                if run[f"within_{limit:.0f}_ms"]
            ]
            for limit in (MAX_P95_MS, TARGET_P95_MS)
        },
        "runs": runs,
        "environment": _budget_environment(),
        "caveat": (
            "Untrained decoders: the mask is ~0.5 everywhere, so the cutout is the whole "
            "image and PNG encoding is at its largest. Thread limits apply to torch "
            "(preprocessing and the mask included) and ONNX Runtime; CoreML has none."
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
        "## p95 end to end (ms); ✓ within 30 ms, ✓✓ within 15 ms",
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
                mark = " ✓✓" if run["within_15_ms"] else " ✓" if run["within_30_ms"] else ""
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
    env = results["environment"]
    lines += [
        "",
        "## Environment",
        "",
        f"{env['cpu']} ({env['cpu_count']} logical CPUs, {env['machine']}), {env['os']}; "
        f"Python {env['python']}, torch {env['torch']}, onnxruntime {env['onnxruntime']}, "
        f"onnxscript {env['onnxscript']}, coremltools {env['coremltools']}, numpy "
        f"{env['numpy']}, Pillow {env['pillow']}; MPS {'yes' if env['mps'] else 'no'}.",
    ]
    return "\n".join(lines) + "\n"
