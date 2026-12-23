"""PiDi-Edge: a pixel-difference edge detector specialised for Neural Edge.

The backbone follows the PiDiNet idea (Su et al., ICCV 2021): convolutions that
operate on pixel *differences* (central, angular, radial), so gradient-like
operators are learned inside the network instead of being computed as fixed
Sobel/Scharr/Laplacian guidance. Every pixel-difference convolution is linear
in its weights, so after training it is re-parameterised into a plain
``nn.Conv2d`` and costs nothing extra at inference.

Neural Edge specifics on top of PiDiNet:

* ``color_stem``: a fixed RGB→opponent-colour transform followed by a grouped
  pixel-difference convolution, so each opponent channel gets its own
  gradient detectors before they are mixed. Hypothesis to be tested by
  ablation: it helps on isoluminant (colour-only) edges.
* ``crisp_head``: a small full-resolution head that refines the fused map with
  stage-1 features, aimed at thinner edges before ``thin-v2`` NMS.
* ``input_channels`` may be 3 (RGB) or 6 (RGB + classic guidance) so the
  guidance question can be ablated rather than assumed.

Like the ResU-Net, the network outputs only a one-channel edge probability;
colour is never generated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as functional

PDC_TYPES = ("cv", "cd", "ad", "rd")
STAGE_PATTERN = ("cd", "ad", "rd", "cv")

# Clockwise neighbour shift used by angular difference (3×3, row-major).
_AD_SHIFT = (3, 0, 1, 6, 4, 2, 7, 8, 5)
# Radial difference: outer ring of a 5×5 minus inner ring, for the 8 neighbours.
_RD_OUTER = (0, 2, 4, 10, 14, 20, 22, 24)
_RD_INNER = (6, 7, 8, 11, 13, 16, 17, 18)
_NEIGHBOURS = (0, 1, 2, 3, 5, 6, 7, 8)


def pdc_kernel(weight: torch.Tensor, pdc: str) -> tuple[torch.Tensor, int]:
    """Return the equivalent plain-convolution kernel and its padding."""
    if pdc == "cv":
        return weight, weight.shape[-1] // 2
    if weight.shape[-2:] != (3, 3):
        raise ValueError("pixel-difference convolutions use 3×3 weights")
    if pdc == "cd":
        kernel = weight.clone()
        kernel[:, :, 1, 1] = kernel[:, :, 1, 1] - weight.sum(dim=(2, 3))
        return kernel, 1
    flat = weight.flatten(2)
    if pdc == "ad":
        kernel = flat - flat[:, :, list(_AD_SHIFT)]
        return kernel.view_as(weight), 1
    if pdc == "rd":
        kernel = flat.new_zeros(flat.shape[0], flat.shape[1], 25)
        neighbours = flat[:, :, list(_NEIGHBOURS)]
        kernel[:, :, list(_RD_OUTER)] = neighbours
        kernel[:, :, list(_RD_INNER)] = -neighbours
        return kernel.view(flat.shape[0], flat.shape[1], 5, 5), 2
    raise ValueError(f"unknown pixel-difference type {pdc!r}")


class PixelDifferenceConv2d(nn.Module):
    """3×3 convolution over pixel differences; reparameterisable to Conv2d."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        pdc: str,
        *,
        groups: int = 1,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if pdc not in PDC_TYPES:
            raise ValueError(f"unknown pixel-difference type {pdc!r}")
        self.pdc = pdc
        self.groups = groups
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels // groups, 3, 3))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        nn.init.kaiming_normal_(self.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        kernel, padding = pdc_kernel(self.weight, self.pdc)
        return functional.conv2d(value, kernel, self.bias, padding=padding, groups=self.groups)

    def to_conv2d(self) -> nn.Conv2d:
        kernel, padding = pdc_kernel(self.weight.detach(), self.pdc)
        out_channels, in_per_group, size, _ = kernel.shape
        conv = nn.Conv2d(
            in_per_group * self.groups, out_channels, size,
            padding=padding, groups=self.groups, bias=self.bias is not None,
        )
        conv.weight.data.copy_(kernel)
        if self.bias is not None:
            conv.bias.data.copy_(self.bias.detach())
        return conv


class PDCBlock(nn.Module):
    """Depthwise pixel-difference conv → ReLU → pointwise, with residual."""

    def __init__(self, in_channels: int, out_channels: int, pdc: str, stride: int) -> None:
        super().__init__()
        self.stride = stride
        self.depthwise = PixelDifferenceConv2d(in_channels, in_channels, pdc, groups=in_channels)
        self.activation = nn.ReLU(inplace=True)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.shortcut = (
            nn.Conv2d(in_channels, out_channels, 1, bias=True)
            if in_channels != out_channels or stride > 1
            else nn.Identity()
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if self.stride > 1:
            value = functional.max_pool2d(value, kernel_size=2, stride=2)
        body = self.pointwise(self.activation(self.depthwise(value)))
        return body + self.shortcut(value)


class CompactDilation(nn.Module):
    """CDCM: 1×1 reduction then summed dilated 3×3 convolutions.

    ``pooled``: the dilated convolutions run on 2× average-pooled features and their sum
    is resized back, so dilation d covers about the same context as 2d at full size.
    """

    def __init__(self, in_channels: int, channels: int, dilations=(5, 7, 9, 11), pooled: bool = False) -> None:
        super().__init__()
        self.pooled = pooled
        self.reduce = nn.Sequential(nn.ReLU(), nn.Conv2d(in_channels, channels, 1))
        self.branches = nn.ModuleList(
            nn.Conv2d(channels, channels, 3, padding=d, dilation=d, bias=False)
            for d in dilations
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = self.reduce(value)
        if not self.pooled:
            return sum(branch(value) for branch in self.branches)
        size = value.shape[-2:]
        value = functional.avg_pool2d(value, 2)
        value = sum(branch(value) for branch in self.branches)
        return functional.interpolate(value, size=size, mode="bilinear", align_corners=False)


class SpatialAttention(nn.Module):
    """CSAM: compact spatial attention mask applied to the side features."""

    def __init__(self, channels: int, hidden: int = 4) -> None:
        super().__init__()
        self.mask = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(channels, hidden, 1),
            nn.Conv2d(hidden, 1, 3, padding=1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value * self.mask(value)


class OpponentColor(nn.Module):
    """Fixed orthonormal RGB → (R−G, R+G−2B, R+G+B) opponent transform."""

    def __init__(self) -> None:
        super().__init__()
        matrix = torch.tensor([
            [1 / math.sqrt(2), -1 / math.sqrt(2), 0.0],
            [1 / math.sqrt(6), 1 / math.sqrt(6), -2 / math.sqrt(6)],
            [1 / math.sqrt(3), 1 / math.sqrt(3), 1 / math.sqrt(3)],
        ])
        self.register_buffer("matrix", matrix.view(3, 3, 1, 1), persistent=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        rgb, extra = value[:, :3], value[:, 3:]
        opponent = functional.conv2d(rgb, self.matrix)
        return torch.cat((opponent, extra), dim=1) if extra.shape[1] else opponent


@dataclass(frozen=True)
class PiDiEdgeConfig:
    width: int
    input_channels: int = 3
    color_stem: bool = True
    dilation_module: bool = True
    crisp_head: bool = True
    side_channels: int = 24
    crisp_channels: int = 16
    # E7: stages before this index get a plain 1×1 side output instead of CDCM+CSAM.
    dilation_from: int = 0
    # Slim Small (wave 1): explicit stage widths instead of (C, 2C, 4C, 4C); the first is the stem's.
    widths: tuple[int, ...] | None = None
    # Slim Small (wave 1): run the stage-1 CDCM at half resolution, with POOLED_DILATIONS.
    pool_first_side: bool = False


POOLED_DILATIONS = (2, 3, 4, 5)  # reach 4, 6, 8 and 10 pixels at full size


VARIANTS: dict[str, PiDiEdgeConfig] = {
    "nano": PiDiEdgeConfig(width=20, side_channels=16, crisp_channels=8),
    "small": PiDiEdgeConfig(width=30, side_channels=20, crisp_channels=12),
    "base": PiDiEdgeConfig(width=60),
}


class PiDiEdge(nn.Module):
    """Four-stage pixel-difference network with side outputs and a crisp head."""

    def __init__(self, config: PiDiEdgeConfig) -> None:
        super().__init__()
        if config.input_channels not in (3, 6):
            raise ValueError("PiDiEdge expects RGB (3) or RGB+guidance (6) channels")
        self.config = config
        width = config.width
        widths = tuple(config.widths) if config.widths else (width, 2 * width, 4 * width, 4 * width)
        if len(widths) != 4 or widths[0] != width:
            raise ValueError("widths needs four stages and must start at the stem width")
        self.stride = 8
        self.color = OpponentColor() if config.color_stem else nn.Identity()
        if config.color_stem:
            per_channel = max(1, width // config.input_channels)
            stem_out = per_channel * config.input_channels
            self.stem = nn.Sequential(
                PixelDifferenceConv2d(
                    config.input_channels, stem_out, "cd", groups=config.input_channels
                ),
                nn.ReLU(inplace=True),
                nn.Conv2d(stem_out, width, 1, bias=False),
            )
        else:
            self.stem = PixelDifferenceConv2d(config.input_channels, width, "cd")
        stages: list[nn.Sequential] = []
        previous = width
        for index, stage_width in enumerate(widths):
            blocks = []
            patterns = STAGE_PATTERN[1:] if index == 0 else STAGE_PATTERN
            for block_index, pdc in enumerate(patterns):
                stride = 2 if index > 0 and block_index == 0 else 1
                blocks.append(PDCBlock(previous, stage_width, pdc, stride))
                previous = stage_width
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.ModuleList(stages)
        if config.dilation_module:
            self.sides = nn.ModuleList(
                nn.Sequential(
                    CompactDilation(w, config.side_channels, POOLED_DILATIONS, pooled=True)
                    if config.pool_first_side and index == 0 else CompactDilation(w, config.side_channels),
                    SpatialAttention(config.side_channels),
                    nn.Conv2d(config.side_channels, 1, 1),
                )
                if index >= config.dilation_from else nn.Conv2d(w, 1, 1)
                for index, w in enumerate(widths)
            )
        else:
            self.sides = nn.ModuleList(nn.Conv2d(w, 1, 1) for w in widths)
        self.fuse = nn.Conv2d(len(widths), 1, 1)
        nn.init.constant_(self.fuse.weight, 1.0 / len(widths))
        nn.init.zeros_(self.fuse.bias)
        if config.crisp_head:
            self.crisp = nn.Sequential(
                nn.Conv2d(width + len(widths) + 1, config.crisp_channels, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(config.crisp_channels, 1, 3, padding=1),
            )
        else:
            self.crisp = None

    def forward_logits(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """Return final logits and the side/fused logits for deep supervision."""
        if features.ndim != 4 or features.shape[1] != self.config.input_channels:
            raise ValueError(
                f"PiDiEdge expects N×{self.config.input_channels}×H×W input"
            )
        height, width = features.shape[-2:]
        pad_h, pad_w = (-height) % self.stride, (-width) % self.stride
        value = features
        if pad_h or pad_w:
            mode = "reflect" if height > 1 and width > 1 else "replicate"
            value = functional.pad(value, (0, pad_w, 0, pad_h), mode=mode)
        size = value.shape[-2:]
        value = self.stem(self.color(value))
        side_logits = []
        stage1 = value
        for index, (stage, side) in enumerate(zip(self.stages, self.sides)):
            value = stage(value)
            if index == 0:
                stage1 = value
            logit = side(value)
            if logit.shape[-2:] != size:
                logit = functional.interpolate(logit, size=size, mode="bilinear", align_corners=False)
            side_logits.append(logit)
        fused = self.fuse(torch.cat(side_logits, dim=1))
        final = fused
        if self.crisp is not None:
            final = fused + self.crisp(torch.cat((stage1, *side_logits, fused), dim=1))
        crop = (..., slice(0, height), slice(0, width))
        aux = tuple(logit[crop] for logit in (*side_logits, fused))
        return final[crop], aux

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        logits, _aux = self.forward_logits(features)
        return torch.sigmoid(logits)

    def forward_export(self, features: torch.Tensor) -> torch.Tensor:
        """ONNX path: input already padded to a multiple of 8 by the runtime."""
        size = features.shape[-2:]
        value = self.stem(self.color(features))
        side_logits = []
        stage1 = value
        for index, (stage, side) in enumerate(zip(self.stages, self.sides)):
            value = stage(value)
            if index == 0:
                stage1 = value
                side_logits.append(side(value))
            else:
                side_logits.append(functional.interpolate(
                    side(value), size=size, mode="bilinear", align_corners=False
                ))
        fused = self.fuse(torch.cat(side_logits, dim=1))
        if self.crisp is not None:
            fused = fused + self.crisp(torch.cat((stage1, *side_logits, fused), dim=1))
        return torch.sigmoid(fused)


def build_pidi_edge(variant: str = "small", **overrides) -> PiDiEdge:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choose from {sorted(VARIANTS)}")
    config = VARIANTS[variant]
    if overrides:
        config = PiDiEdgeConfig(**{**config.__dict__, **overrides})
    return PiDiEdge(config)


def reparameterize(model: nn.Module) -> nn.Module:
    """Replace every PixelDifferenceConv2d with an equivalent plain Conv2d, in place."""
    for name, child in list(model.named_children()):
        if isinstance(child, PixelDifferenceConv2d):
            setattr(model, name, child.to_conv2d())
        else:
            reparameterize(child)
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_conv_macs(model: nn.Module, height: int, width: int, channels: int) -> int:
    """Multiply-accumulates of Conv2d layers for one N=1 forward (call after reparam)."""
    total = 0

    def hook(module: nn.Conv2d, _inputs, output: torch.Tensor) -> None:
        nonlocal total
        kernel = module.kernel_size[0] * module.kernel_size[1]
        total += output.numel() * kernel * (module.in_channels // module.groups)

    handles = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, nn.Conv2d)]
    try:
        with torch.no_grad():
            model(torch.zeros(1, channels, height, width))
    finally:
        for handle in handles:
            handle.remove()
    return total
