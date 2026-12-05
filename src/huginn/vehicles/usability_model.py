"""Usability head on the frozen orientation encoder: features, cache, training, threshold.

One forward pass of the orientation ResNet18 yields its unchanged orientation logits and
the ``layer4`` map (512×7×7) that the usability head reads, together with the source
image size that the 224×224 fit hides.
"""

import io
import math
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

from .training import CONFIG, image_tensor
from .usability_data import OUTPUTS

PREPROCESSING_VERSION = CONFIG["preprocessing"]["version"]
LAYER4 = (512, 7, 7)
SIZE_CENTER = 8.0  # log2 source size is centred here (256 px) before entering the head


def source_size(raw: bytes) -> tuple[int, int]:
    """Width and height after EXIF orientation, read from the header only."""
    with Image.open(io.BytesIO(raw)) as image:
        orientation = image.getexif().get(0x0112, 1)
        width, height = image.size
    return (height, width) if orientation in (5, 6, 7, 8) else (width, height)


def image_input(raw: bytes) -> tuple[torch.Tensor, tuple[int, int]]:
    """The orientation model's v1 input tensor and the source size of one encoded image."""
    return image_tensor(raw), source_size(raw)


def encode_png(image: Image.Image) -> bytes:
    """In-memory images (synthetic) take the same decode path as files: PNG bytes."""
    buffer = io.BytesIO()
    ImageOps.exif_transpose(image).save(buffer, format="PNG")
    return buffer.getvalue()


def freeze(encoder: nn.Module) -> nn.Module:
    """Eval mode and no gradients: the orientation encoder is never trained here."""
    encoder.eval()
    encoder.requires_grad_(False)
    return encoder


def encode(encoder: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``layer4`` map and orientation logits from one pass, op for op as ResNet.forward."""
    h = encoder.maxpool(encoder.relu(encoder.bn1(encoder.conv1(x))))
    h = encoder.layer4(encoder.layer3(encoder.layer2(encoder.layer1(h))))
    logits = encoder.fc(torch.flatten(encoder.avgpool(h), 1))
    return h, logits


class UsabilityHead(nn.Module):
    """layer4 → 1×1 conv → ReLU → [avg ‖ max] ‖ log2 size → dropout → linear → 6 logits."""

    def __init__(self, channels: int = 512, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.reduce = nn.Conv2d(channels, hidden, kernel_size=1)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden + 2, len(OUTPUTS))

    def forward(self, layer4: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.reduce(layer4))
        pooled = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)
        sizes = torch.log2(size.float()) - SIZE_CENTER
        return self.out(self.dropout(torch.cat([pooled, sizes], dim=1)))


class UsabilityModel(nn.Module):
    """Frozen orientation encoder plus usability head: one forward, two answers."""

    def __init__(self, encoder: nn.Module, head: UsabilityHead):
        super().__init__()
        self.encoder, self.head = freeze(encoder), head

    def forward(self, x: torch.Tensor, size: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        layer4, orientation = encode(self.encoder, x)
        return orientation, self.head(layer4, size)


class FeatureCache:
    """layer4 maps (float16) and source sizes per image hash, encoder and preprocessing.

    ``root/<encoder sha256[:16]>-p<preprocessing version>/<image sha256>.npz``.
    """

    def __init__(self, root: str | Path, encoder: nn.Module, encoder_sha256: str):
        self.encoder = freeze(encoder)
        self.directory = Path(root) / f"{encoder_sha256[:16]}-p{PREPROCESSING_VERSION}"

    def path(self, sha256: str) -> Path:
        return self.directory / f"{sha256}.npz"

    @torch.inference_mode()
    def features(self, items, batch_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
        """Features and sizes for ``items`` of ``(sha256, raw bytes or None if cached)``."""
        missing = [(sha, raw) for sha, raw in items if not self.path(sha).exists()]
        self.directory.mkdir(parents=True, exist_ok=True)
        for start in range(0, len(missing), batch_size):
            chunk = missing[start : start + batch_size]
            inputs = [image_input(raw) for _, raw in chunk]
            layer4, _ = encode(self.encoder, torch.stack([x for x, _ in inputs]))
            for (sha, _), (_, size), value in zip(chunk, inputs, layer4, strict=True):
                staged = self.path(sha).with_suffix(f".{os.getpid()}.tmp.npz")
                np.savez(staged, layer4=value.half().numpy(), size=np.array(size, np.int64))
                staged.replace(self.path(sha))
        maps, sizes = [], []
        for sha, _ in items:
            with np.load(self.path(sha)) as stored:
                maps.append(torch.from_numpy(stored["layer4"]))
                sizes.append(torch.from_numpy(stored["size"]))
        return torch.stack(maps), torch.stack(sizes)


def targets(label: str, reasons: list[str]) -> list[float]:
    """Multi-label target over OUTPUTS; ``other`` only sets the overall ``unusable``."""
    unusable = label == "unusable"
    return [float(reason in reasons) for reason in OUTPUTS[:-1]] + [float(unusable)]


def fit_head(
    features: torch.Tensor,
    sizes: torch.Tensor,
    labels: torch.Tensor,
    *,
    epochs: int = 30,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-2,
    seed: int = 42,
    validation=None,
    head: UsabilityHead | None = None,
) -> tuple[UsabilityHead, list[dict]]:
    """Seeded AdamW/BCE training on cached features; returns the head and loss history.

    With ``validation=(features, sizes, labels)`` the head of the epoch with the lowest
    validation loss is returned.
    """
    torch.manual_seed(seed)
    head = head or UsabilityHead(channels=features.shape[1])
    optimizer = torch.optim.AdamW(head.parameters(), lr=learning_rate, weight_decay=weight_decay)
    generator = torch.Generator().manual_seed(seed)
    history, best = [], None
    for epoch in range(1, epochs + 1):
        head.train()
        order = torch.randperm(len(labels), generator=generator)
        total = 0.0
        for start in range(0, len(order), batch_size):
            index = order[start : start + batch_size]
            loss = nn.functional.binary_cross_entropy_with_logits(
                head(features[index].float(), sizes[index]), labels[index]
            )
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(index)
        entry = {"epoch": epoch, "train_loss": total / len(labels)}
        if validation is not None:
            entry["validation_loss"] = loss_of(head, *validation)
            if best is None or entry["validation_loss"] < best[0]:
                best = (entry["validation_loss"], epoch, _copy_state(head))
        history.append(entry)
    if best is not None:
        head.load_state_dict(best[2])
    return head.eval(), history


def _copy_state(module: nn.Module) -> dict:
    return {key: value.detach().clone() for key, value in module.state_dict().items()}


@torch.inference_mode()
def scores(head: UsabilityHead, features, sizes, batch_size: int = 256) -> torch.Tensor:
    """Sigmoid scores over OUTPUTS for cached features."""
    head.eval()
    parts = [
        torch.sigmoid(head(features[i : i + batch_size].float(), sizes[i : i + batch_size]))
        for i in range(0, len(features), batch_size)
    ]
    return torch.cat(parts) if parts else torch.empty(0, len(OUTPUTS))


@torch.inference_mode()
def loss_of(head: UsabilityHead, features, sizes, labels) -> float:
    head.eval()
    logits = head(features.float(), sizes)
    return nn.functional.binary_cross_entropy_with_logits(logits, labels).item()


def choose_threshold(scores: list[float], usable: list[bool], max_rejection: float) -> float:
    """Lowest threshold whose false-rejection rate on usable images stays within bound.

    A score at or above the threshold rejects. Ties at the boundary stay accepted.
    """
    usable_scores = sorted(s for s, ok in zip(scores, usable, strict=True) if ok)
    if not usable_scores:
        return 0.5
    allowed = math.floor(max_rejection * len(usable_scores) + 1e-9)
    if allowed >= len(usable_scores):
        return 0.0
    return usable_scores[len(usable_scores) - allowed - 1] + 1e-6
