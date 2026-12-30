"""Mask head on the frozen orientation encoder: decoder designs, combined model, timed path.

One forward pass of the orientation ResNet18 yields its unchanged orientation logits, the
usability head's unchanged logits and 224×224 mask logits of the vehicle body. The
decoder reads ``layer1``–``layer4`` (56×56 down to 7×7) top-down, FPN-style; designs with
an edge path also read the 224 input. Only the decoder is ever trained: the encoder and
both existing heads stay in eval mode without gradients, even in ``train()``.

``predict`` is the one timed path from encoded bytes to the answers and the finished WebP,
shared by the latency budget, validation and the test. Its forward step is a pluggable
callable on numpy arrays, so PyTorch and ONNX Runtime time the same work.

``evaluate_items`` scores that path against reference alphas with the background
benchmark's metrics, groups and bars; ``publish_report`` writes ``report.json``,
``summary.md`` and worst-image sheets under a new id, atomically. A trained run is evaluated
by ``mask_runtime.evaluate_run``, on any runtime. ``missing_body`` measures holes in the
vehicle that ``fill_holes`` left, which no bar covers: they are reported next to the bars.

``train_mask`` trains one design's decoder on a frozen mask dataset and its composites, and
publishes the epoch with the lowest loss on real validation images. ``load_mask_run`` is the
only way back to a trained model, and refuses smoke runs.
"""

import copy
import hashlib
import io
import json
import math
import os
import random
import shutil
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage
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
    WORST_COUNT,
    _json,
    _mean,
    _new_id,
    _pair,
    aggregate,
    alpha_mae,
    background_leakage,
    categorize,
    environment,
    iou,
    latency_stats,
    summarize,
    tags_for,
    worst,
    write_sheets,
)
from .mask_data import SOLID_ALPHA, SPLITS, UNFINISHED, _checked, _read, load_mask_dataset
from .mask_synthetic import load_composites
from .source import _code_provenance, _publish, _safe_absolute, _sha256
from .training import CLASS_ORDER, CONFIG, decide
from .usability_data import OUTPUTS, REASONS
from .usability_model import UsabilityHead, _check_outputs, freeze, load_usability_run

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


def padded_input(image: Image.Image) -> Image.Image:
    """The v1 input's pixels from a full RGBA decode: flatten on white, pad to 224."""
    return ImageOps.pad(
        flatten_on_white(image), (INPUT, INPUT), method=Image.Resampling.LANCZOS, color="white"
    )


def classifier_input(image: Image.Image) -> torch.Tensor:
    """The v1 input from a full RGBA decode: ``padded_input``, normalised."""
    spec = CONFIG["preprocessing"]
    return normalize(to_tensor(padded_input(image)), spec["mean"], spec["std"])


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


GAP_COLOUR = 32  # of 255 in the worst channel: closer to the background is a gap, not a hole
HOLE_RIM = 2  # px in the 224 frame: how far a filled hole reaches over its soft edge
_AROUND = np.ones((3, 3), dtype=bool)  # a pixel and its eight neighbours


def fill_holes(logits: np.ndarray, x: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """The 224×224 mask logits with holes in the vehicle made solid; ``logits`` itself if
    there are none.

    A hole is a see-through area (alpha < 0.5) that the vehicle encloses and that mostly
    differs from the background's median colour. An area that doesn't is a gap that shows the
    background, such as a see-through window or the space between spokes, and stays open. The
    colours come from ``x``, the (3, 224, 224) classifier input of a ``size`` source.
    """
    areas, count = ndimage.label(logits < 0, _AROUND)
    border = np.concatenate([areas[0], areas[-1], areas[:, 0], areas[:, -1]])
    enclosed = np.setdiff1d(np.arange(1, count + 1), border)
    left, top, right, bottom = padding_box(size)
    background = np.zeros_like(areas, dtype=bool)  # without the padding, which is always white
    background[top:bottom, left:right] = np.isin(areas[top:bottom, left:right], border[border > 0])
    if not enclosed.size or not background.any():
        return logits
    spec = CONFIG["preprocessing"]
    mean, std = (np.float32(spec[key])[:, None, None] for key in ("mean", "std"))
    rgb = x * std + mean
    colour = np.median(rgb[:, background], axis=1)[:, None, None]
    differs = np.abs(rgb - colour).max(axis=0) > GAP_COLOUR / 255
    holes = np.isin(areas, enclosed[ndimage.mean(differs, areas, enclosed) > 0.5])
    if not holes.any():
        return logits
    inside = ndimage.binary_erosion((logits >= 0) | holes, _AROUND, iterations=HOLE_RIM)
    rim = ndimage.binary_dilation(holes, _AROUND, iterations=HOLE_RIM) & inside
    return np.where(holes | rim, np.float32(20), logits)  # alpha 255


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
    filled: bool  # whether ``fill_holes`` changed the mask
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
    from that decode; forward: the runtime call only; mask: decisions, holes filled, alpha
    cropped from the padding, resized to the source and ``min``-ed with the original alpha;
    encode: crop to the visible alpha, shrink, mirror a vehicle labelled ``left``, and WebP.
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
    logits = mask[0, 0]
    solid = fill_holes(logits, x[0], image.size)
    alpha = combine_alpha(mask_alpha(solid, image.size), image)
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
    filled = solid is not logits
    return Prediction(*answers, webp, alpha, filled, times, (marks[-1] - marks[0]) * 1000)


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

# End to end, WebP encoding at MEASURED_SIZE included. Slower than the first fails; the second
# is the goal, and below it faster is still better.
MAX_P95_MS = 60.0
GOAL_P95_MS = 30.0
SHEET_IMAGES = 20  # worst images on dark/light sheets
LIGHT_PIXEL = 180  # darkest channel of a white or silver pixel; yellow is far below
MISSING_LIMIT = 0.01  # an image that loses more of its body than this has a hole


class Item(NamedTuple):
    """One scored image: encoded source bytes and its L reference alpha at the source size."""

    name: str
    raw: bytes
    reference: Image.Image


@dataclass(frozen=True)
class Evaluation:
    """Per-image rows in item order, and (row, RGBA source, alpha) of the worst images and of
    those that lose the largest part of the body."""

    images: list[dict]
    worst: list[tuple[dict, Image.Image, Image.Image]]
    missing: list[tuple[dict, Image.Image, Image.Image]]


def _rank(row: dict) -> tuple:
    return row["iou"], -row["leakage"], row["name"]  # as background_eval.worst


def _missing_rank(row: dict) -> tuple:
    return -row["missing"], row["name"]


def missing_body(alpha, reference, image: Image.Image) -> tuple[float, float]:
    """Share of the vehicle's solid body that the mask makes see-through (alpha < 0.5), and the
    part of that share where ``image``, seen on white, is white or silver.

    The solid body is the reference at ``SOLID_ALPHA`` or more, without its outer
    ``EDGE_BAND`` px. The second share separates see-through panels and white windows from lost
    sills, shadowed underbodies and yellow areas.
    """
    alpha, reference = _pair(alpha, reference)
    solid = Image.fromarray((reference >= SOLID_ALPHA).astype(np.uint8) * 255)
    body = np.asarray(solid.filter(ImageFilter.MinFilter(2 * EDGE_BAND + 1))) > 0
    if not body.any():
        return 0.0, 0.0
    lost = body & (alpha < 128)
    light = np.asarray(flatten_on_white(image)).min(axis=2) >= LIGHT_PIXEL
    return float(lost.sum() / body.sum()), float((lost & light).sum() / body.sum())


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
    the missing part of the body (``missing_body``), the group (``categorize``,
    ``tags_for``), the decisions and the per-stage times.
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
    images, kept, holed = [], [], []
    for item in items:
        result = predict(item.raw, forward, **options)
        image = decode_full(item.raw)  # outside the timed path
        alpha, reference = np.asarray(result.alpha), np.asarray(item.reference.convert("L"))
        missing, missing_light = missing_body(alpha, reference, image)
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
            "missing": missing,
            "missing_light": missing_light,
            "filled": result.filled,
            "empty": result.empty,
            "orientation": result.orientation["label"],
            "usability": result.usability["decision"],
            "unusable_score": result.usability["unusable_score"],
            "times_ms": result.times_ms,
            "total_ms": result.total_ms,
        }
        images.append(row)
        entry = (row, image, result.alpha)
        kept = sorted([*kept, entry], key=lambda entry: _rank(entry[0]))[:SHEET_IMAGES]
        if missing:
            holed = sorted([*holed, entry], key=lambda entry: _missing_rank(entry[0]))
            del holed[SHEET_IMAGES:]
    return Evaluation(images, kept, holed)


def mask_summary(rows: list[dict]) -> dict:
    """``summarize``, the mean missing shares, and how many images have a hole: more than
    ``MISSING_LIMIT`` of the body missing, on any pixels and on light ones alone. ``filled``
    counts the images that ``fill_holes`` changed."""
    return {
        **summarize(rows),
        "missing": _mean([row["missing"] for row in rows]),
        "missing_light": _mean([row["missing_light"] for row in rows]),
        "holes": sum(row["missing"] > MISSING_LIMIT for row in rows),
        "light_holes": sum(row["missing_light"] > MISSING_LIMIT for row in rows),
        "filled": sum(row["filled"] for row in rows),
    }


def stage_latency(rows: list[dict]) -> dict:
    """Mean, p50, p95 and max per stage and end to end."""
    stats = {stage: latency_stats([row["times_ms"][stage] for row in rows]) for stage in STAGES}
    return {**stats, "total": latency_stats([row["total_ms"] for row in rows])}


def decide_mask(quality: dict, latency: dict) -> dict:
    """The mask head's bars: quality as u2net-aspect, and ``MAX_P95_MS``. Missing
    ``GOAL_P95_MS`` is reported, but fails nothing."""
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
        "goal": {"p95_ms": GOAL_P95_MS, "reached": p95 <= GOAL_P95_MS},
    }


def _number(value, pattern: str) -> str:
    return "–" if value is None else format(value, pattern)


def report(evaluation: Evaluation, target: dict | None = None) -> dict:
    """Aggregates, per-stage latency, the decision, the 10 worst images and the 10 that lose
    the largest part of the body. The missing body never counts for the decision. With
    ``target``, its ``latency_ms`` counts instead of the times measured here."""
    quality = aggregate(evaluation.images, mask_summary)
    latency = stage_latency(evaluation.images)
    return {
        "count": len(evaluation.images),
        "quality": quality,
        "latency_ms": latency,
        "decision": decide_mask(quality, target["latency_ms"] if target else latency),
        "worst": worst(evaluation.images),
        "missing": {
            "limit": MISSING_LIMIT,
            "light_pixel": LIGHT_PIXEL,
            "worst": [
                {key: row[key] for key in ("name", "category", "tags", "missing", "missing_light")}
                for row, _, _ in evaluation.missing[:WORST_COUNT]
            ],
            "sheets": {"path": "sheets-missing", "images": len(evaluation.missing)},
        },
    }


def composite_quality(rows: list[dict]) -> dict:
    """Mean metrics of scored composites: overall, per background, with and without a shadow.
    Each row also has its composite's ``background`` and ``shadow``."""
    return {
        "overall": mask_summary(rows),
        "background": {
            name: mask_summary([row for row in rows if row["background"] == name])
            for name in dict.fromkeys(row["background"] for row in rows)
        },
        "shadow": {
            name: mask_summary([row for row in rows if row["shadow"] == shadow])
            for name, shadow in (("with", True), ("without", False))
        },
    }


def _quality_table(quality: dict) -> list[str]:
    """The overall row, then one per group of every other kind in ``quality``."""
    groups = [("overall", quality["overall"])] + [
        (f"{kind} {name}", value)
        for kind, values in quality.items()
        if kind != "overall"
        for name, value in values.items()
    ]
    return [
        "| group | count | IoU | leakage | edge leakage | MAE | missing | light | holes "
        "| light holes | filled |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *(
            f"| {name} | {value['count']} | {_number(value['iou'], '.4f')} "
            f"| {_number(value['leakage'], '.2%')} | {_number(value['edge_leakage'], '.2%')} "
            f"| {_number(value['mae'], '.4f')} | {_number(value['missing'], '.3%')} "
            f"| {_number(value['missing_light'], '.3%')} | {value['holes']} "
            f"| {value['light_holes']} | {value['filled']} |"
            for name, value in groups
        ),
    ]


def _next_to(results: dict, replaced: dict) -> list[str]:
    """The background remover's recorded results next to ours."""
    quality = results["quality"]
    groups = [
        group["iou"]
        for kind in ("category", "tag")
        for group in quality[kind].values()
        if group["count"]
    ]
    overall, p95 = quality["overall"], results["latency_ms"]["total"]["p95"]
    return [
        "",
        f"## Next to {replaced['name']}",
        "",
        f"| | this run | {replaced['name']} |",
        "|---|---:|---:|",
        f"| IoU | {overall['iou']:.4f} | {replaced['iou']} |",
        f"| lowest IoU of a category or tag | {min(groups):.4f} | {replaced['min_group_iou']} |",
        f"| leakage beyond {EDGE_BAND} px | {overall['edge_leakage']:.2%} | "
        f"{replaced['edge_leakage']:.2%} |",
        f"| p95 ms, this machine | {p95:.1f} | {replaced['p95_ms']:.0f} |",
        "",
        f"{replaced['name']} was measured on: {replaced['measured']}.",
    ]


def _summary(results: dict) -> str:
    decision = results["decision"]
    lines = [
        f"# Mask report {results['report_id']}",
        "",
        f"{results['count']} images, created {results['created_at']}. Context: "
        + (", ".join(f"{k} `{v}`" for k, v in results["context"].items()) or "none")
        + ".",
        "",
        *(f"**Warning: {warning}.**\n" for warning in results["warnings"]),
        "## Decision",
        "",
        f"Rule: {decision['rule']}.",
        "",
        "**passes**" if decision["passed"] else "**fails:** " + "; ".join(decision["failures"]),
        "",
        f"Goal: p95 <= {decision['goal']['p95_ms']:.0f} ms, "
        f"{'reached' if decision['goal']['reached'] else 'missed'}.",
        "",
        f"## Quality (IoU / leakage / leakage beyond {EDGE_BAND} px / MAE)",
        "",
        *_quality_table(results["quality"]),
        "",
        "Missing: share of the vehicle's solid body that is see-through; light: the part of it on "
        f"white or silver pixels. Holes: images above {results['missing']['limit']:.0%}. Reported, "
        "not a bar. Filled: images in which an enclosed hole was made solid.",
    ]
    if composites := results["composites"]:
        lines += [
            "",
            "## Composites, which never count for the decision",
            "",
            *_quality_table(composites["quality"]),
            "",
            f"Worst ones in `{composites['sheets']['path']}/`.",
        ]
    if agreement := results["agreement"]:
        lines += ["", f"## Compared with {agreement['reference']}", "", agreement["verdict"] + "."]
    if replaced := results["replaced"]:
        lines += _next_to(results, replaced)
    if target := results["target_latency"]:
        lines += [
            "",
            "## Latency on the target (ms), p50 / p95",
            "",
            f"{target['threads']} threads. The slowest report at {MEASURED_SIZE} px decides.",
            "",
            "| report | px | CPU | " + " | ".join((*STAGES, "total")) + " |",
            "|---|---:|---|" + "---:|" * (len(STAGES) + 1),
        ]
        for entry in target["reports"]:
            times = [entry["latency_ms"][stage] for stage in (*STAGES, "total")]
            lines.append(
                f"| {entry['report_id']} | {entry['max_side_px']} | {entry['cpu']} | "
                + " | ".join(f"{value['p50']:.1f} / {value['p95']:.1f}" for value in times)
                + " |"
            )
    lines += [
        "",
        "## Latency on this machine (ms), which doesn't decide" if target else "## Latency (ms)",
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
    missing = results["missing"]
    lines += ["", "## Largest missing parts of the body", ""]
    if missing["worst"]:
        lines += [f"Sheets in `{missing['sheets']['path']}/`.", ""]
    else:
        lines.append("Nothing is missing.")
    for rank, row in enumerate(missing["worst"], start=1):
        lines.append(
            f"{rank}. `{row['name']}` {' '.join([row['category'], *row['tags']])}: missing "
            f"{row['missing']:.2%}, light {row['missing_light']:.2%}"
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
    composites: Evaluation | None = None,
    agreement: dict | None = None,
    target: dict | None = None,
    replaced: dict | None = None,
    warnings: Iterable[str] = (),
) -> Path:
    """Publish ``report.json``, ``summary.md`` and worst-image sheets under a new id.

    Only ``evaluation`` counts for the decision. ``composites`` (rows as for
    ``composite_quality``) and ``agreement`` (the runtime next to PyTorch) are reported next
    to it. For the final test, ``target`` holds the latency that decides, measured on the
    production CPU, and ``replaced`` the results of the background remover before.
    """
    root = _safe_absolute(output_root)
    pasted = composites and {
        "count": len(composites.images),
        "quality": composite_quality(composites.images),
        "worst": worst(composites.images),
        "sheets": {"path": "sheets-composites", "images": len(composites.worst)},
        "images": composites.images,
    }
    created, report_id = _new_id()
    results = {
        "format_version": 1,
        "kind": "mask-report",
        "report_id": report_id,
        "created_at": created.isoformat(),
        "context": dict(context or {}),
        "warnings": list(warnings),
        **report(evaluation, target),
        "target_latency": target,
        "replaced": replaced,
        "sheets": {"path": "sheets", "images": len(evaluation.worst)},
        "images": evaluation.images,
        "composites": pasted,
        "agreement": agreement,
        "environment": {**environment(), "torch": torch.__version__},
        **_code_provenance(),
    }
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mask-report-", dir=root) as temporary:
        staged = Path(temporary) / "report"
        staged.mkdir()
        for part, scored in ((results, evaluation), (pasted, composites)):
            if scored is None:
                continue
            sheet_items = [
                (
                    f"{rank}  {row['name']}  {row['category']}  IoU {row['iou']:.3f}  "
                    f"leak {row['leakage']:.2%}  edge-band leak {row['edge_leakage']:.2%}",
                    image,
                    alpha,
                )
                for rank, (row, image, alpha) in enumerate(scored.worst, start=1)
            ]
            write_sheets(sheet_items, staged / part["sheets"]["path"])
        if evaluation.missing:
            holed = [
                (
                    f"{rank}  {row['name']}  {row['category']}  missing {row['missing']:.2%}  "
                    f"light {row['missing_light']:.2%}",
                    image,
                    alpha,
                )
                for rank, (row, image, alpha) in enumerate(evaluation.missing, start=1)
            ]
            write_sheets(holed, staged / results["missing"]["sheets"]["path"])
        _json(staged / "report.json", results)
        (staged / "summary.md").write_text(_summary(results), encoding="utf-8")
        destination = root / report_id
        _publish(staged, destination)
    return destination


# --- training --------------------------------------------------------------------------

RUNS_ROOT = "data/vehicles/mask/runs"
EPOCHS = 20
SMOKE_STEPS = 2
PREVIEW = {"real": 5, "composites": 3}  # validation images on every epoch's sheet
SETTINGS = {
    "seed": 42,
    "batch_size": 32,
    "optimizer": "AdamW",
    "learning_rate": 2e-3,
    "schedule": "cosine to 0 over all steps",
    "weight_decay": 0.01,
    "flip": 0.5,
    "loss": "BCE on the soft alpha + 1 - soft IoU, per image in the padded 224 frame",
}


@dataclass(frozen=True)
class Frames:
    """Inputs and targets in the padded 224 frame, as uint8 so that all of them fit in memory."""

    images: torch.Tensor  # (N, 3, 224, 224)
    targets: torch.Tensor  # (N, 1, 224, 224)
    device: str = "cpu"  # where the batches go

    def __len__(self) -> int:
        return len(self.images)

    def batch(
        self, index: torch.Tensor, flip: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Classifier inputs and 0–1 targets of the images in ``index``; the ones marked in
        ``flip`` are mirrored, both input and target."""
        spec = CONFIG["preprocessing"]
        x, y = self.images[index], self.targets[index]  # copies
        if flip is not None:
            x[flip], y[flip] = x[flip].flip(-1), y[flip].flip(-1)
        x = normalize(x.float().div(255), spec["mean"], spec["std"])
        return x.to(self.device), y.float().div(255).to(self.device)


def load_frames(
    pairs: Iterable[tuple[bytes, Image.Image]], count: int, device: str = "cpu"
) -> Frames:
    """``count`` pairs of encoded image and L label alpha, prepared for training.

    The label gets the input's geometry and filter; its padding is background.
    """
    images = np.empty((count, INPUT, INPUT, 3), np.uint8)
    targets = np.empty((count, 1, INPUT, INPUT), np.uint8)
    for i, (raw, label) in enumerate(pairs):
        images[i] = padded_input(decode_full(raw))
        targets[i, 0] = ImageOps.pad(
            label, (INPUT, INPUT), method=Image.Resampling.LANCZOS, color=0
        )
    return Frames(torch.from_numpy(images).permute(0, 3, 1, 2), torch.from_numpy(targets), device)


def mask_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """BCE on the soft alpha plus 1 − soft IoU, one value per image.

    The soft IoU is the sum of the pixels' minima over the sum of their maxima, plus one
    pixel each, so an empty mask is right for an empty target.
    """
    axes = (1, 2, 3)
    bce = functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = logits.sigmoid()
    shared = torch.minimum(p, target).sum(axes) + 1
    return bce.mean(axes) + 1 - shared / (torch.maximum(p, target).sum(axes) + 1)


def _mask_logits(model: VehicleModel, x: torch.Tensor) -> torch.Tensor:
    """The decoder's logits alone. The frozen encoder needs no gradients, so none are kept."""
    return model.mask(encode_maps(model.encoder, x), x)


@torch.inference_mode()
def validation_scores(model: VehicleModel, frames: Frames) -> tuple[float, float]:
    """Mean ``mask_loss`` and mean IoU at alpha 0.5 over all images, in the 224 frame."""
    model.eval()
    loss = overlap = 0.0
    for index in torch.arange(len(frames)).split(SETTINGS["batch_size"]):
        x, target = frames.batch(index)
        logits = _mask_logits(model, x)
        loss += mask_loss(logits, target).sum().item()
        found, wanted = logits >= 0, target >= 0.5
        shared = (found & wanted).sum((1, 2, 3))
        overlap += (shared / (found | wanted).sum((1, 2, 3)).clamp(min=1)).sum().item()
    return loss / len(frames), overlap / len(frames)


def best_epoch(history: list[dict]) -> dict | None:
    """The earliest epoch with the lowest loss on real validation images; the bars are on
    real images, so composites don't choose. None for a smoke run, which has no validation."""
    if history[0]["validation_loss"] is None:
        return None
    return min(history, key=lambda entry: entry["validation_loss"])


def fit_decoder(
    model: VehicleModel,
    train: Frames,
    validation: tuple[Frames, Frames] | None,
    steps: int,
    *,
    after_epoch: Callable[[list[dict]], None],
    should_stop: Callable[[], str | None] = lambda: None,
) -> tuple[list[dict], str | None]:
    """Train ``model.mask`` in place for ``steps`` updates; the history and why it stopped.

    ``validation`` holds real images and composites, both scored after every epoch.
    ``after_epoch`` then gets the history so far, and must keep the decoder if it wants it:
    the model just trains on. ``should_stop`` is asked before every batch. A stop drops the
    unfinished epoch.
    """
    generator = torch.Generator().manual_seed(SETTINGS["seed"])
    optimizer = torch.optim.AdamW(
        model.mask.parameters(),
        lr=SETTINGS["learning_rate"],
        weight_decay=SETTINGS["weight_decay"],
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    history, step = [], 0
    while step < steps:
        model.train()
        order = torch.randperm(len(train), generator=generator)
        flips = torch.rand(len(train), generator=generator) < SETTINGS["flip"]
        batches = order.split(SETTINGS["batch_size"])[: steps - step]
        total = 0.0
        for index in batches:
            if reason := should_stop():
                return history, reason
            x, target = train.batch(index, flips[index])
            loss = mask_loss(_mask_logits(model, x), target).mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item() * len(index)
        step += len(batches)
        real, composites = (
            (validation_scores(model, frames) for frames in validation)
            if validation
            else ((None, None), (None, None))
        )
        history.append(
            {
                "epoch": len(history) + 1,
                "steps": len(batches),
                "learning_rate": schedule.get_last_lr()[0],  # after the epoch
                "train_loss": total / sum(map(len, batches)),
                "validation_loss": real[0],
                "iou": real[1],
                "composite_loss": composites[0],
                "composite_iou": composites[1],
            }
        )
        after_epoch(history)
    return history, None


def _replace(target: Path, write: Callable[[Path], None]) -> None:
    """Write next to ``target``, then rename: a crash never leaves half a file."""
    staged = target.with_name(f".{target.name}.partial")
    write(staged)
    os.replace(staged, target)


def _write_preview(
    model: VehicleModel, preview: list[Item], directory: Path, device: str = "cpu"
) -> None:
    """A sheet of the current masks through the timed path, each with its IoU."""
    forward = torch_forward(model, device)
    shown = []
    for number, item in enumerate(preview, start=1):
        alpha = predict(item.raw, forward, usability_threshold=0.5).alpha  # answers unused
        text = f"{number}  {item.name}  IoU {iou(alpha, item.reference):.3f}"
        shown.append((text, decode_full(item.raw), alpha))
    write_sheets(shown, directory)


def _frozen_fingerprint(model: VehicleModel, x: torch.Tensor) -> str:
    """The frozen weights and buffers, byte for byte, and both heads' answers for ``x``.

    In eval mode, or the pass would update the decoder's batch norm.
    """
    model.eval()
    digest = hashlib.sha256()
    with torch.inference_mode():
        orientation, usability, _ = model(x, torch.full((len(x), 2), INPUT))
    states = (*model.encoder.state_dict().values(), *model.usability.state_dict().values())
    for value in (*states, orientation, usability):
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def train_mask(
    dataset: str | Path,
    synthetic: str | Path,
    usability_run: str | Path,
    *,
    design: str,
    approve_checkpoint_b: bool = False,
    epochs: int = EPOCHS,
    smoke_steps: int | None = None,
    device: str = "cpu",
    output_root: str | Path = RUNS_ROOT,
    should_stop: Callable[[], str | None] = lambda: None,
    log: Callable[[str], None] = print,
) -> Path:
    """Train ``design``'s decoder and publish it; every input is only read. ``device`` is
    ``cpu`` or ``mps``, the Apple GPU: faster, but rounded differently.

    Trains on the train split's images and composites, with random mirroring. The run holds
    ``decoder.pt``, ``history.json``, a manifest that names every input by checksum, and
    ``sheets/epoch-NN/``: the same few validation images after every epoch. The frozen encoder
    and heads stay in their own runs. The run fails if any of their weights or answers changed.

    Until it's published, a run lives in ``<output_root>/.unfinished/<id>/``, which has the best
    decoder so far after every epoch. Once ``should_stop`` returns a reason, that decoder is
    published right away. A crash leaves the directory behind, without a manifest.

    ``smoke_steps`` makes two updates without validation, to check the machinery: nothing is
    selected, and ``load_mask_run`` refuses the result.
    """
    if not approve_checkpoint_b:
        raise ValueError("training needs --approve-checkpoint-b after the dataset's review")
    if smoke_steps not in (None, SMOKE_STEPS):
        raise ValueError(f"a smoke run makes exactly {SMOKE_STEPS} steps")
    if epochs < 1:
        raise ValueError("epochs must be positive")
    started, provenance = perf_counter(), _code_provenance()
    torch.manual_seed(SETTINGS["seed"])
    untrained = decoder(design)
    data, root = load_mask_dataset(dataset), _safe_absolute(output_root)
    composites, run = load_composites(synthetic, data), _safe_absolute(usability_run)
    _check_outputs((root,), (data.path, data.snapshot, composites.path, run))
    if _sha256(run / "manifest.json") != data.manifest["usability_manifest_sha256"]:
        raise ValueError(f"the dataset's splits belong to another usability run than {run}")
    usability_manifest, config, head, encoder = load_usability_run(run)
    model = VehicleModel(encoder, head, untrained)

    parts = {
        split: {
            "real": [(data, row) for row in data.examples if row["split"] == split],
            "composites": [(composites, i) for i in composites.items if i["split"] == split],
        }
        for split in SPLITS
    }
    if smoke_steps:  # one batch of each kind
        parts["train"] = {k: p[: SETTINGS["batch_size"]] for k, p in parts["train"].items()}
        parts["validation"] = {"real": [], "composites": []}
    counts = {split: {kind: len(p) for kind, p in part.items()} for split, part in parts.items()}

    def frames(chosen) -> Frames:
        pairs = ((source.image(row), source.label(row)) for source, row in chosen)
        return load_frames(pairs, len(chosen), device)

    train = frames([*parts["train"]["real"], *parts["train"]["composites"]])
    validation = None if smoke_steps else tuple(map(frames, parts["validation"].values()))
    log(f"{design}: {json.dumps(counts)}, loaded in {perf_counter() - started:.0f} s")
    probe = train.batch(torch.arange(min(8, len(train))))[0].cpu()
    before = _frozen_fingerprint(model, probe)  # both times on the CPU, to compare every bit
    model.to(device)
    chooser, preview = random.Random(SETTINGS["seed"]), []
    for kind, chosen in parts["validation"].items():
        # An image that is already cut out looks right with any mask: its own alpha bounds it.
        telling = [pair for pair in chosen if pair[1].get("label_source") != "real_alpha"]
        for source, row in chooser.sample(telling, min(PREVIEW[kind], len(telling))):
            name = row["name"] if kind == "real" else row["id"]
            preview.append(Item(name, source.image(row), source.label(row)))

    created, run_id = _new_id()
    work = root / UNFINISHED / run_id
    work.mkdir(parents=True)
    epoch_started = perf_counter()

    def after_epoch(history: list[dict]) -> None:
        nonlocal epoch_started
        entry, best = history[-1], best_epoch(history)
        if best is None or best is entry:
            _replace(work / "decoder.pt", lambda path: torch.save(model.mask.state_dict(), path))
        _replace(work / "history.json", lambda path: _json(path, history))
        if preview:
            _write_preview(model, preview, work / "sheets" / f"epoch-{entry['epoch']:02}", device)
        now = perf_counter()
        line = {"best_epoch": best and best["epoch"], "seconds": round(now - epoch_started, 1)}
        epoch_started = now
        log(json.dumps({**entry, **line}, allow_nan=False))

    steps = smoke_steps or epochs * math.ceil(len(train) / SETTINGS["batch_size"])
    history, stopped = fit_decoder(
        model, train, validation, steps, after_epoch=after_epoch, should_stop=should_stop
    )
    if not history or _frozen_fingerprint(model.cpu(), probe) != before:
        shutil.rmtree(work)
        if not history:
            raise ValueError("stopped before the first epoch was finished; nothing to keep")
        raise ValueError("a frozen part changed during training")

    best = best_epoch(history)
    manifest = {
        "format_version": 1,
        "kind": "mask-run",
        "run_id": run_id,
        "created_at": created.isoformat(),
        "status": "smoke" if smoke_steps else "selected",
        "checkpoint_b_approved": True,
        "design": design,
        "dataset": str(data.path),
        "dataset_id": data.manifest["dataset_id"],
        "dataset_manifest_sha256": _sha256(data.path / "manifest.json"),
        "synthetic": str(composites.path),
        "synthetic_id": composites.manifest["synthetic_id"],
        "synthetic_manifest_sha256": _sha256(composites.path / "manifest.json"),
        "usability_run": str(run),
        "usability_run_id": usability_manifest["run_id"],
        "usability_manifest_sha256": data.manifest["usability_manifest_sha256"],
        "orientation_run": config["orientation_run_path"],
        "orientation_run_id": config["orientation_run_id"],
        "orientation_manifest_sha256": usability_manifest["orientation_manifest_sha256"],
        "orientation_model_sha256": config["orientation_model_sha256"],
        "selection": "earliest epoch with the lowest loss on real validation images",
        "selected_epoch": best and best["epoch"],
        "selected_validation_loss": best and best["validation_loss"],
        "epochs": {"planned": None if smoke_steps else epochs, "done": len(history)},
        "stopped": stopped,
        "steps": sum(entry["steps"] for entry in history),
        "settings": SETTINGS | {"device": device},
        "counts": counts,
        "seconds": round(perf_counter() - started, 1),
        "environment": {
            **environment(),
            "torch": torch.__version__,
            "threads": torch.get_num_threads(),
        },
        "file_sha256": {name: _sha256(work / name) for name in ("decoder.pt", "history.json")},
        **provenance,
    }
    _json(work / "manifest.json", manifest)
    _publish(work, root / run_id)
    return root / run_id


def load_mask_run(run: str | Path) -> tuple[dict, VehicleModel, float]:
    """A trained run's verified manifest, its combined model and the usability threshold.

    Refuses smoke runs, so they can never be evaluated or exported.
    """
    run = _safe_absolute(run)
    manifest = _read(run / "manifest.json")
    if manifest.get("kind") != "mask-run":
        raise ValueError(f"not a mask run: {run}")
    if manifest["status"] != "selected":
        raise ValueError(f"smoke run, only good for checking the training: {run}")
    for name, checksum in manifest["file_sha256"].items():
        _checked(run, name, checksum)
    usability_run = _safe_absolute(manifest["usability_run"])
    _checked(usability_run, "manifest.json", manifest["usability_manifest_sha256"])
    _, config, head, encoder = load_usability_run(usability_run)
    model = VehicleModel(encoder, head, decoder(manifest["design"]))
    state = torch.load(run / "decoder.pt", map_location="cpu", weights_only=True)
    model.mask.load_state_dict(state)
    return manifest, model.eval(), config["threshold"]
