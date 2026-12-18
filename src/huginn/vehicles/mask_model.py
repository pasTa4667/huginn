"""Mask head on the frozen orientation encoder: decoder designs and the combined model.

One forward pass of the orientation ResNet18 yields its unchanged orientation logits, the
usability head's unchanged logits and 224×224 mask logits of the vehicle body. The
decoder reads ``layer1``–``layer4`` (56×56 down to 7×7) top-down, FPN-style; designs with
an edge path also read the 224 input. Only the decoder is ever trained: the encoder and
both existing heads stay in eval mode without gradients, even in ``train()``.
"""

import torch
from torch import nn
from torch.nn import functional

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
