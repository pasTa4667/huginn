"""Mask head on the frozen orientation encoder: decoder designs, combined model, timed path.

One forward pass of the orientation ResNet18 yields its unchanged orientation logits, the
usability head's unchanged logits and 224×224 mask logits of the vehicle body. The
decoder reads ``layer1``–``layer4`` (56×56 down to 7×7) top-down, FPN-style; designs with
an edge path also read the 224 input. Only the decoder is ever trained: the encoder and
both existing heads stay in eval mode without gradients, even in ``train()``.

``predict`` is the one timed path from encoded bytes to the answers and the finished WebP,
shared by the latency budget, validation and the test. Its forward step is a pluggable
callable on numpy arrays, so PyTorch, ONNX Runtime and CoreML time the same work.

``evaluate_items`` scores that path against reference alphas with the background
benchmark's metrics, groups and bars; ``publish_report`` writes ``report.json``,
``summary.md`` and worst-image sheets under a new id, atomically.
"""

import copy
import io
import math
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional
from torchvision.transforms.functional import normalize, to_tensor

from .background import (
    EmptyMaskError,
    combine_alpha,
    cutout,
    decode_full,
    flatten_on_white,
)
from .background_eval import (
    EDGE_BAND,
    MAX_LEAKAGE,
    MIN_GROUP_IOU,
    MIN_IOU,
    WARMUP,
    _json,
    _new_id,
    aggregate,
    alpha_mae,
    background_leakage,
    categorize,
    environment,
    iou,
    latency_stats,
    tags_for,
    worst,
    write_sheets,
)
from .source import _code_provenance, _publish, _safe_absolute
from .training import CLASS_ORDER, CONFIG, decide
from .usability_data import OUTPUTS, REASONS
from .usability_model import UsabilityHead, freeze

ENCODER_CHANNELS = (64, 128, 256, 512)  # layer1..layer4 of ResNet18
EDGE_WIDTH = 8  # channels of the full-resolution edge path
# name -> (width, edge path); a starting set for the latency budget (Checkpoint A)
DESIGNS = {f"w{w}{'e' * edge}": (w, edge) for w in (16, 32, 64) for edge in (False, True)}


def encode_maps(encoder: nn.Module, x: torch.Tensor) -> list[torch.Tensor]:
    """``layer1``..``layer4`` maps from one pass, op for op as ResNet.forward."""
    h = encoder.maxpool(encoder.relu(encoder.bn1(encoder.conv1(x))))
    maps = []
    for layer in (encoder.layer1, encoder.layer2, encoder.layer3, encoder.layer4):
        h = layer(h)
        maps.append(h)
    return maps


def _conv_bn_relu(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
    )


class MaskDecoder(nn.Module):
    """FPN-lite: 1×1 laterals to ``width``, top-down nearest ×2 and add, 3×3 conv at 56,
    bilinear ×4 to 224, [‖ edge path: two 3×3 convs on the input], 3×3 conv → 1 logit.
    """

    def __init__(self, width: int, edge_path: bool):
        super().__init__()
        self.laterals = nn.ModuleList(nn.Conv2d(c, width, kernel_size=1) for c in ENCODER_CHANNELS)
        self.smooth = _conv_bn_relu(width, width)
        self.edge = (
            nn.Sequential(_conv_bn_relu(3, EDGE_WIDTH), _conv_bn_relu(EDGE_WIDTH, EDGE_WIDTH))
            if edge_path
            else None
        )
        joined = width + (EDGE_WIDTH if edge_path else 0)
        self.out = nn.Conv2d(joined, 1, kernel_size=3, padding=1)

    def forward(self, maps: list[torch.Tensor], x: torch.Tensor) -> torch.Tensor:
        h = self.laterals[-1](maps[-1])
        for lateral, skip in zip(self.laterals[-2::-1], maps[-2::-1], strict=True):
            h = functional.interpolate(h, scale_factor=2, mode="nearest") + lateral(skip)
        h = functional.interpolate(
            self.smooth(h), scale_factor=4, mode="bilinear", align_corners=False
        )
        if self.edge is not None:
            h = torch.cat([h, self.edge(x)], dim=1)
        return self.out(h)


def decoder(name: str) -> MaskDecoder:
    """A fresh, untrained decoder of a registered design."""
    if name not in DESIGNS:
        raise ValueError(f"unknown mask design {name!r}; known: {', '.join(DESIGNS)}")
    return MaskDecoder(*DESIGNS[name])


def parameter_counts() -> dict[str, int]:
    """Decoder parameters per design (the encoder's 11.2M are shared and frozen)."""
    return {name: sum(p.numel() for p in decoder(name).parameters()) for name in DESIGNS}


class VehicleModel(nn.Module):
    """Frozen encoder and three heads: one forward pass, three answers."""

    def __init__(self, encoder: nn.Module, usability: UsabilityHead, mask: MaskDecoder):
        super().__init__()
        self.encoder, self.usability, self.mask = freeze(encoder), freeze(usability), mask

    def train(self, mode: bool = True) -> "VehicleModel":
        """Only the decoder changes mode; frozen parts keep eval batch norm and dropout."""
        super().train(mode)
        self.encoder.eval()
        self.usability.eval()
        return self

    def forward(
        self, x: torch.Tensor, size: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Orientation logits, usability logits and (N, 1, 224, 224) mask logits."""
        maps = encode_maps(self.encoder, x)
        orientation = self.encoder.fc(torch.flatten(self.encoder.avgpool(maps[-1]), 1))
        return orientation, self.usability(maps[-1], size), self.mask(maps, x)


# --- timed path ------------------------------------------------------------------------

INPUT = 224  # the classifier's v1 square input; the mask comes out at the same size
# Quality as in PHP's renderer. Method 0 is 3–5× faster than libwebp's default (4) for files
# 7–9% larger. The alpha channel is lossless.
WEBP = {"quality": 90, "method": 0}
WEBP_MAX_SIDE = 16383  # px, the format's limit
# Longer side the latency bar is measured at, in px. The image is displayed at up to
# 200×200 px; twice that stays sharp on high-resolution screens.
MEASURED_SIZE = 400
STAGES = ("decode", "preprocess", "forward", "mask", "encode")
# (1, 3, 224, 224) float32 input, (1, 2) int64 source size → orientation logits (1, 2),
# usability logits (1, 6) and mask logits (1, 1, 224, 224), all numpy
Forward = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]


def classifier_input(image: Image.Image) -> torch.Tensor:
    """The v1 input from a full RGBA decode: flatten on white, pad to 224, normalise."""
    spec = CONFIG["preprocessing"]
    padded = ImageOps.pad(
        flatten_on_white(image), (INPUT, INPUT), method=Image.Resampling.LANCZOS, color="white"
    )
    return normalize(to_tensor(padded), spec["mean"], spec["std"])


def model_input(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """A ``Forward``'s inputs from a full decode: the (1, 3, 224, 224) v1 input and the
    (1, 2) int64 source size."""
    return classifier_input(image).unsqueeze(0).numpy(), np.array([image.size], dtype=np.int64)


def padding_box(size: tuple[int, int]) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) of a ``size`` source inside the square, as ImageOps.pad."""
    width, height = size
    if width > height:
        inner = round(height / width * INPUT)
        top = round((INPUT - inner) * 0.5)
        return 0, top, INPUT, top + inner
    if width < height:
        inner = round(width / height * INPUT)
        left = round((INPUT - inner) * 0.5)
        return left, 0, left + inner, INPUT
    return 0, 0, INPUT, INPUT


def mask_alpha(logits: np.ndarray, size: tuple[int, int]) -> Image.Image:
    """224×224 mask logits → sigmoid → padding cropped → bilinear to ``size`` → L alpha."""
    left, top, right, bottom = padding_box(size)
    crop = np.ascontiguousarray(logits[top:bottom, left:right], dtype=np.float32)
    probability = Image.fromarray(torch.sigmoid(torch.from_numpy(crop)).numpy())
    resized = np.asarray(probability.resize(size, Image.Resampling.BILINEAR))
    return Image.fromarray(np.rint(resized * 255).clip(0, 255).astype(np.uint8))


def fit(image: Image.Image, width: int | None = None, height: int | None = None) -> Image.Image:
    """An RGBA cutout shrunk to fit ``width`` × ``height`` (None: no limit but WebP's own);
    never enlarged. Colours under alpha 0 come out black.

    WebP's lossy colours would carry hidden ones into the visible edge. Pillow resizes RGBA
    with premultiplied alpha, so only an image that isn't resized needs them cleared.
    Hamming takes as long as bilinear and is sharper, without ringing.
    """
    limits = (min(limit or WEBP_MAX_SIDE, WEBP_MAX_SIDE) for limit in (width, height))
    limit, side = min(zip(limits, image.size, strict=True), key=lambda pair: pair[0] / pair[1])
    if limit < side:
        size = tuple(max(1, round(length * limit / side)) for length in image.size)
        return image.resize(size, Image.Resampling.HAMMING)
    hidden = image.getchannel("A").point([255] + [0] * 255)
    image = image.copy()
    image.paste((0, 0, 0, 0), mask=hidden)
    return image


def encode_webp(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="WEBP", **WEBP)
    return buffer.getvalue()


@dataclass(frozen=True)
class Prediction:
    """Answers, output and per-stage times of one image; ``webp`` is None for empty masks."""

    orientation: dict  # label, reason, scores: as `vehicles predict`
    usability: dict  # decision, unusable_score, threshold, reason_scores
    webp: bytes | None  # the cropped vehicle in the requested size, facing right if known
    # L, at the source size and never mirrored, after min with the original alpha; scored
    alpha: Image.Image
    times_ms: dict[str, float]  # per STAGES; they sum to total_ms
    total_ms: float

    @property
    def empty(self) -> bool:
        return self.webp is None


def _answers(orientation: np.ndarray, usability: np.ndarray, threshold: float) -> tuple:
    scores = torch.from_numpy(orientation).softmax(dim=0).tolist()
    values = torch.sigmoid(torch.from_numpy(usability)).tolist()
    if not all(math.isfinite(v) for v in values):
        raise ValueError("nonfinite usability scores")
    label, reason = decide(scores)
    unusable = values[OUTPUTS.index("unusable")]
    return (
        {"label": label, "reason": reason, "scores": dict(zip(CLASS_ORDER, scores, strict=True))},
        {
            "decision": "unusable" if unusable >= threshold else "usable",
            "unusable_score": unusable,
            "threshold": threshold,
            "reason_scores": dict(zip(REASONS, values[: len(REASONS)], strict=True)),
        },
    )


def predict(
    raw: bytes,
    forward: Forward,
    *,
    usability_threshold: float,
    width: int | None = None,
    height: int | None = None,
    clock=perf_counter,
) -> Prediction:
    """Encoded bytes → answers with the existing thresholds, finished WebP and stage times.

    The WebP shows the vehicle on transparency, shrunk to fit ``width`` × ``height`` (either
    or both optional) and never enlarged. Unusable images are rendered too; the caller
    decides what to do with them.

    decode: one full decode (EXIF applied, RGBA); preprocess: the classifier's v1 input
    from that decode; forward: the runtime call only; mask: decisions, alpha cropped from
    the padding, resized to the source and ``min``-ed with the original alpha; encode:
    crop to the visible alpha, shrink, mirror a vehicle labelled ``left``, and WebP.
    """
    if any(side is not None and side < 1 for side in (width, height)):
        raise ValueError(f"the requested size must be at least 1 px: {width} × {height}")
    marks = [clock()]
    image = decode_full(raw)
    marks.append(clock())
    x, size = model_input(image)
    marks.append(clock())
    orientation, usability, mask = forward(x, size)
    marks.append(clock())
    answers = _answers(orientation[0], usability[0], usability_threshold)
    alpha = combine_alpha(mask_alpha(mask[0, 0], image.size), image)
    marks.append(clock())
    try:
        output = fit(cutout(image, alpha), width, height)
        if answers[0]["label"] == "left":
            output = ImageOps.mirror(output)
        webp = encode_webp(output)
    except EmptyMaskError:
        webp = None
    marks.append(clock())
    steps = zip(STAGES, zip(marks, marks[1:], strict=False), strict=True)
    times = {stage: (end - start) * 1000 for stage, (start, end) in steps}
    return Prediction(*answers, webp, alpha, times, (marks[-1] - marks[0]) * 1000)


def torch_forward(model: VehicleModel, device: str = "cpu") -> Forward:
    """The PyTorch runtime: eval mode, inference mode, numpy in and out.

    On another device (``mps``) a copy of ``model`` runs there; inputs go to it and the
    outputs come back to the CPU, which waits for the device.
    """
    model.eval()
    if device != "cpu":
        model = copy.deepcopy(model).to(device)

    @torch.inference_mode()
    def forward(x: np.ndarray, size: np.ndarray):
        outputs = model(torch.from_numpy(x).to(device), torch.from_numpy(size).to(device))
        return tuple(output.cpu().numpy() for output in outputs)

    return forward


# --- scored report ---------------------------------------------------------------------

MAX_P95_MS = 30.0  # end to end, WebP encoding at MEASURED_SIZE included
SHEET_IMAGES = 20  # worst images on dark/light sheets
LATENCY_KEYS = (*STAGES, "total")


class Item(NamedTuple):
    """One scored image: encoded source bytes and its L reference alpha at the source size."""

    name: str
    raw: bytes
    reference: Image.Image


@dataclass(frozen=True)
class Evaluation:
    """Per-image rows in item order, and the worst images' (row, RGBA source, alpha)."""

    images: list[dict]
    worst: list[tuple[dict, Image.Image, Image.Image]]


def _rank(row: dict) -> tuple:
    return row["iou"], -row["leakage"], row["name"]  # as background_eval.worst


def evaluate_items(
    items: Iterable[Item],
    forward: Forward,
    *,
    usability_threshold: float,
    clock=perf_counter,
    warmup: int = WARMUP,
) -> Evaluation:
    """Timed path over every item after ``warmup`` untimed calls; scored like a candidate.
    The output is at most ``MEASURED_SIZE`` px on the longer side, as in the budget.

    Each row has the background metrics (IoU, MAE, leakage, leakage beyond the 3 px band),
    the group (``categorize``, ``tags_for``), the decisions and the per-stage times.
    """
    items = list(items)
    if not items:
        raise ValueError("no items to evaluate")
    options = {
        "usability_threshold": usability_threshold,
        "width": MEASURED_SIZE,
        "height": MEASURED_SIZE,
        "clock": clock,
    }
    for item in items[:warmup]:
        predict(item.raw, forward, **options)
    images, kept = [], []
    for item in items:
        result = predict(item.raw, forward, **options)
        image = decode_full(item.raw)  # outside the timed path
        alpha, reference = np.asarray(result.alpha), np.asarray(item.reference.convert("L"))
        row = {
            "name": item.name,
            "category": categorize(image),
            "tags": tags_for(image, item.reference.convert("L")),
            "width": image.width,
            "height": image.height,
            "iou": iou(alpha, reference),
            "mae": alpha_mae(alpha, reference),
            "leakage": background_leakage(alpha, reference),
            "edge_leakage": background_leakage(alpha, reference, band=EDGE_BAND),
            "empty": result.empty,
            "orientation": result.orientation["label"],
            "usability": result.usability["decision"],
            "unusable_score": result.usability["unusable_score"],
            "times_ms": result.times_ms,
            "total_ms": result.total_ms,
        }
        images.append(row)
        kept = sorted([*kept, (row, image, result.alpha)], key=lambda entry: _rank(entry[0]))
        del kept[SHEET_IMAGES:]
    return Evaluation(images, kept)


def stage_latency(rows: list[dict]) -> dict:
    """Mean, p50, p95 and max per stage and end to end."""
    stats = {stage: latency_stats([row["times_ms"][stage] for row in rows]) for stage in STAGES}
    return {**stats, "total": latency_stats([row["total_ms"] for row in rows])}


def decide_mask(quality: dict, latency: dict) -> dict:
    """The background bars for the mask head: quality as u2net-aspect, p95 ≤ 30 ms."""
    failures = []
    overall = quality["overall"]
    if overall["iou"] is None or overall["iou"] < MIN_IOU:
        failures.append(f"overall IoU {_number(overall['iou'], '.4f')} < {MIN_IOU}")
    for kind in ("category", "tag"):
        for name, group in quality[kind].items():
            if group["count"] and group["iou"] < MIN_GROUP_IOU:
                failures.append(f"{kind} {name} IoU {group['iou']:.4f} < {MIN_GROUP_IOU}")
    edge = overall["edge_leakage"]
    if edge is None or edge > MAX_LEAKAGE:
        failures.append(f"leakage beyond {EDGE_BAND} px {_number(edge, '.2%')} > {MAX_LEAKAGE:.1%}")
    p95 = latency["total"]["p95"]
    if p95 > MAX_P95_MS:
        failures.append(f"p95 {p95:.1f} ms > {MAX_P95_MS:.0f} ms end to end")
    return {
        "rule": (
            f"IoU >= {MIN_IOU} overall and >= {MIN_GROUP_IOU} per category/tag, leakage "
            f"beyond {EDGE_BAND} px of the vehicle <= {MAX_LEAKAGE:.1%}, end-to-end p95 <= "
            f"{MAX_P95_MS:.0f} ms"
        ),
        "passed": not failures,
        "failures": failures,
    }


def _number(value, pattern: str) -> str:
    return "–" if value is None else format(value, pattern)


def report(evaluation: Evaluation) -> dict:
    """Aggregates, per-stage latency, the decision and the 10 worst images."""
    quality = aggregate(evaluation.images)
    latency = stage_latency(evaluation.images)
    return {
        "count": len(evaluation.images),
        "quality": quality,
        "latency_ms": latency,
        "decision": decide_mask(quality, latency),
        "worst": worst(evaluation.images),
    }


def _summary(results: dict) -> str:
    decision = results["decision"]
    lines = [
        f"# Mask report {results['report_id']}",
        "",
        f"{results['count']} images, created {results['created_at']}. Context: "
        + (", ".join(f"{k} `{v}`" for k, v in results["context"].items()) or "none")
        + ".",
        "",
        "## Decision",
        "",
        f"Rule: {decision['rule']}.",
        "",
        "**passes**" if decision["passed"] else "**fails:** " + "; ".join(decision["failures"]),
        "",
        f"## Quality (IoU / leakage / leakage beyond {EDGE_BAND} px / MAE)",
        "",
        "| group | count | IoU | leakage | edge leakage | MAE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    quality = results["quality"]
    groups = [("overall", quality["overall"])] + [
        (f"{kind} {name}", value)
        for kind in ("category", "tag")
        for name, value in quality[kind].items()
    ]
    for name, value in groups:
        lines.append(
            f"| {name} | {value['count']} | {_number(value['iou'], '.4f')} "
            f"| {_number(value['leakage'], '.2%')} | {_number(value['edge_leakage'], '.2%')} "
            f"| {_number(value['mae'], '.4f')} |"
        )
    lines += [
        "",
        "## Latency (ms)",
        "",
        "| stage | mean | p50 | p95 | max |",
        "|---|---:|---:|---:|---:|",
    ]
    for stage, value in results["latency_ms"].items():
        lines.append(
            f"| {stage} | {value['mean']:.1f} | {value['p50']:.1f} | {value['p95']:.1f} "
            f"| {value['max']:.1f} |"
        )
    lines += ["", f"## Worst images (sheets in `{results['sheets']['path']}/`)", ""]
    for rank, row in enumerate(results["worst"], start=1):
        lines.append(
            f"{rank}. `{row['name']}` {' '.join([row['category'], *row['tags']])}: IoU "
            f"{row['iou']:.3f}, leakage {row['leakage']:.2%}, edge {row['edge_leakage']:.2%}"
        )
    env = results["environment"]
    lines += [
        "",
        "## Environment",
        "",
        f"{env['cpu']} ({env['cpu_count']} logical CPUs), {env['os']}; Python {env['python']}, "
        f"torch {env['torch']}, onnxruntime {env['onnxruntime']}, numpy {env['numpy']}, "
        f"Pillow {env['pillow']}.",
    ]
    return "\n".join(lines) + "\n"


def publish_report(
    evaluation: Evaluation,
    *,
    output_root: str | Path = "data/vehicles/mask/reports",
    context: dict | None = None,
) -> Path:
    """Publish ``report.json``, ``summary.md`` and worst-image sheets under a new id."""
    root = _safe_absolute(output_root)
    created, report_id = _new_id()
    results = {
        "format_version": 1,
        "kind": "mask-report",
        "report_id": report_id,
        "created_at": created.isoformat(),
        "context": dict(context or {}),
        **report(evaluation),
        "sheets": {"path": "sheets", "images": len(evaluation.worst)},
        "images": evaluation.images,
        "environment": {**environment(), "torch": torch.__version__},
        **_code_provenance(),
    }
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mask-report-", dir=root) as temporary:
        staged = Path(temporary) / "report"
        staged.mkdir()
        sheet_items = [
            (
                f"{rank}  {row['name']}  {row['category']}  IoU {row['iou']:.3f}  "
                f"leak {row['leakage']:.2%}  edge-band leak {row['edge_leakage']:.2%}",
                image,
                alpha,
            )
            for rank, (row, image, alpha) in enumerate(evaluation.worst, start=1)
        ]
        write_sheets(sheet_items, staged / "sheets")
        _json(staged / "report.json", results)
        (staged / "summary.md").write_text(_summary(results), encoding="utf-8")
        destination = root / report_id
        _publish(staged, destination)
    return destination
