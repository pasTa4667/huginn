"""Mask head on the frozen orientation encoder: decoder designs, combined model, timed path.

One forward pass of the orientation ResNet18 yields its unchanged orientation logits, the
usability head's unchanged logits and 224×224 mask logits of the vehicle body. The
decoder reads ``layer1``–``layer4`` (56×56 down to 7×7) top-down, FPN-style; designs with
an edge path also read the 224 input. Only the decoder is ever trained: the encoder and
both existing heads stay in eval mode without gradients, even in ``train()``.

``predict`` is the one timed path from encoded bytes to the answers and the cutout PNG,
shared by the latency budget, validation and the test. Its forward step is a pluggable
callable on numpy arrays, so PyTorch, ONNX Runtime and CoreML time the same work.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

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
    encode_png,
    flatten_on_white,
)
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


@dataclass(frozen=True)
class Prediction:
    """Answers, cutout and per-stage times of one image; ``png`` is None for empty masks."""

    orientation: dict  # label, reason, scores: as `vehicles predict`
    usability: dict  # decision, unusable_score, threshold, reason_scores
    png: bytes | None
    alpha: Image.Image  # L, at the source size, after min with the original alpha
    times_ms: dict[str, float]  # per STAGES; they sum to total_ms
    total_ms: float

    @property
    def empty(self) -> bool:
        return self.png is None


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
    raw: bytes, forward: Forward, *, usability_threshold: float, clock=perf_counter
) -> Prediction:
    """Encoded bytes → answers with the existing thresholds, cutout PNG and stage times.

    decode: one full decode (EXIF applied, RGBA); preprocess: the classifier's v1 input
    from that decode; forward: the runtime call only; mask: decisions, alpha cropped from
    the padding, resized to the source and ``min``-ed with the original alpha; encode:
    crop to the visible alpha and PNG.
    """
    marks = [clock()]
    image = decode_full(raw)
    marks.append(clock())
    x = classifier_input(image).unsqueeze(0).numpy()
    size = np.array([image.size], dtype=np.int64)
    marks.append(clock())
    orientation, usability, mask = forward(x, size)
    marks.append(clock())
    answers = _answers(orientation[0], usability[0], usability_threshold)
    alpha = combine_alpha(mask_alpha(mask[0, 0], image.size), image)
    marks.append(clock())
    try:
        png = encode_png(cutout(image, alpha))
    except EmptyMaskError:
        png = None
    marks.append(clock())
    steps = zip(STAGES, zip(marks, marks[1:], strict=False), strict=True)
    times = {stage: (end - start) * 1000 for stage, (start, end) in steps}
    return Prediction(*answers, png, alpha, times, (marks[-1] - marks[0]) * 1000)


def torch_forward(model: VehicleModel) -> Forward:
    """The PyTorch runtime: eval mode, inference mode, numpy in and out."""
    model.eval()

    @torch.inference_mode()
    def forward(x: np.ndarray, size: np.ndarray):
        outputs = model(torch.from_numpy(x), torch.from_numpy(size))
        return tuple(output.numpy() for output in outputs)

    return forward
