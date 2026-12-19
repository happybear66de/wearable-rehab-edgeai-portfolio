"""STEdgeAI / CMSIS-NN friendly compact 1D-CNN & TCN architectures for wearable IMU HAR.

All architectures strictly use operators with native CMSIS-NN INT8 acceleration on
ARM Cortex-M7 (STM32H723):
- Conv1d (standard, pointwise 1x1, depthwise groups=C, dilated)
- BatchNorm1d (mathematically folded into Conv1d prior to ONNX export & quantization)
- ReLU (fused into INT8 output clamp in CMSIS-NN)
- AvgPool1d / AdaptiveAvgPool1d(1) -> ONNX GlobalAveragePool
- Residual Add (arm_elementwise_add_s8)
- Flatten + Linear (arm_fully_connected_s8)

Designed for general wearable IMU input shape (B, C_in, T) — default (B, 9, 128)
for UCI HAR, and directly reconfigurable to (B, 12, 128) for dual-IMU knee braces.
"""

from __future__ import annotations

import copy
from typing import Callable, Dict

import torch
import torch.nn as nn


class ResidualAdd(nn.Module):
    """Explicit residual addition module so hooks and QAT can track skip-branch SRAM."""

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return x + skip


def fuse_conv1d_bn1d(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> nn.Conv1d:
    """Mathematically fold eval-mode BatchNorm1d into Conv1d weights and bias."""
    if bn.training or conv.training:
        raise RuntimeError("Conv1d + BatchNorm1d fusion requires eval() mode.")

    fused = nn.Conv1d(
        in_channels=conv.in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
        padding_mode=conv.padding_mode,
    )

    with torch.no_grad():
        w = conv.weight.detach().clone()
        b = (
            conv.bias.detach().clone()
            if conv.bias is not None
            else torch.zeros(conv.out_channels, dtype=w.dtype, device=w.device)
        )
        mean = bn.running_mean.detach()
        var = bn.running_var.detach()
        gamma = (
            bn.weight.detach()
            if bn.affine and bn.weight is not None
            else torch.ones_like(mean)
        )
        beta = (
            bn.bias.detach()
            if bn.affine and bn.bias is not None
            else torch.zeros_like(mean)
        )

        scale = gamma / torch.sqrt(var + bn.eps)
        fused.weight.copy_(w * scale.view(-1, 1, 1))
        fused.bias.copy_(beta + (b - mean) * scale)

    return fused.to(device=conv.weight.device, dtype=conv.weight.dtype)


class ConvBNAct1d(nn.Module):
    """Conv1d -> BatchNorm1d -> optional ReLU block with exact BN folding support."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        use_relu: bool = True,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=False,
        )
        self.bn: nn.Module | None = nn.BatchNorm1d(out_channels)
        self.act: nn.Module | None = nn.ReLU(inplace=False) if use_relu else None

    def fuse_bn_(self) -> None:
        """Fold BatchNorm1d into Conv1d in-place and remove BN from the forward graph."""
        if isinstance(self.bn, nn.BatchNorm1d):
            self.conv = fuse_conv1d_bn1d(self.conv, self.bn)
            self.bn = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.act is not None:
            x = self.act(x)
        return x


class DepthwiseSepTCNBlock(nn.Module):
    """Dilated Depthwise-Separable 1D Conv block with residual skip connection."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        padding = ((kernel_size - 1) * dilation) // 2
        self.dw = ConvBNAct1d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            dilation=dilation,
            groups=in_channels,
            use_relu=True,
        )
        self.pw = ConvBNAct1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            use_relu=False,
        )
        self.skip: nn.Module = (
            ConvBNAct1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                use_relu=False,
            )
            if in_channels != out_channels
            else nn.Identity()
        )
        self.add = ResidualAdd()
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        out = self.pw(self.dw(x))
        return self.relu(self.add(out, residual))


class ResBlock1d(nn.Module):
    """Standard 2-layer 1D Residual Block with optional stride-2 projection skip."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        stride: int = 1,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = ConvBNAct1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            use_relu=True,
        )
        self.conv2 = ConvBNAct1d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            use_relu=False,
        )
        self.skip: nn.Module = (
            ConvBNAct1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1,
                stride=stride,
                padding=0,
                use_relu=False,
            )
            if (in_channels != out_channels or stride != 1)
            else nn.Identity()
        )
        self.add = ResidualAdd()
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        out = self.conv2(self.conv1(x))
        return self.relu(self.add(out, residual))


class UltraTiny1DCNN(nn.Module):
    """Ultra-compact 4-stage strided 1D CNN (~7.0k params, ~6.8 KB INT8 weights)."""

    def __init__(
        self,
        in_channels: int = 9,
        num_classes: int = 6,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBNAct1d(in_channels, 16, kernel_size=5, stride=2, padding=2, use_relu=True),
            ConvBNAct1d(16, 24, kernel_size=5, stride=2, padding=2, use_relu=True),
            ConvBNAct1d(24, 24, kernel_size=3, stride=2, padding=1, use_relu=True),
            ConvBNAct1d(24, 32, kernel_size=3, stride=2, padding=1, use_relu=True),
        )
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.gap(x).squeeze(-1)
        x = self.dropout(x)
        return self.classifier(x)


class DepthwiseSepTCN(nn.Module):
    """Dilated Depthwise-Separable TCN (~20.7k params, best accuracy/MACs Pareto point)."""

    def __init__(
        self,
        in_channels: int = 9,
        num_classes: int = 6,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.stem = ConvBNAct1d(
            in_channels, 32, kernel_size=5, stride=2, padding=2, use_relu=True
        )
        self.block1 = DepthwiseSepTCNBlock(32, 48, kernel_size=5, dilation=1)
        self.pool1 = nn.AvgPool1d(kernel_size=2, stride=2)
        self.block2 = DepthwiseSepTCNBlock(48, 64, kernel_size=5, dilation=2)
        self.block3 = DepthwiseSepTCNBlock(64, 64, kernel_size=5, dilation=4)
        self.pool2 = nn.AvgPool1d(kernel_size=2, stride=2)
        self.block4 = DepthwiseSepTCNBlock(64, 64, kernel_size=3, dilation=2)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.block1(x)
        x = self.pool1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.pool2(x)
        x = self.block4(x)
        x = self.gap(x).squeeze(-1)
        x = self.dropout(x)
        return self.classifier(x)


class CompactRes1DCNN(nn.Module):
    """Higher-capacity 1D ResNet baseline (~58.4k params) for accuracy ceiling vs footprint."""

    def __init__(
        self,
        in_channels: int = 9,
        num_classes: int = 6,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.stem = ConvBNAct1d(
            in_channels, 32, kernel_size=7, stride=2, padding=3, use_relu=True
        )
        self.stage1 = ResBlock1d(32, 32, kernel_size=5, stride=1)
        self.stage2 = ResBlock1d(32, 48, kernel_size=5, stride=2)
        self.stage3 = ResBlock1d(48, 64, kernel_size=3, stride=2)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.gap(x).squeeze(-1)
        x = self.dropout(x)
        return self.classifier(x)


def fuse_model_bn(model: nn.Module) -> nn.Module:
    """Return a deep copy of `model` in eval mode with all Conv1d+BN1d blocks folded."""
    fused = copy.deepcopy(model).cpu().eval()
    for module in fused.modules():
        if isinstance(module, ConvBNAct1d):
            module.fuse_bn_()
    return fused


MODEL_REGISTRY: Dict[str, Callable[..., nn.Module]] = {
    "UltraTiny1DCNN": UltraTiny1DCNN,
    "DepthwiseSepTCN": DepthwiseSepTCN,
    "CompactRes1DCNN": CompactRes1DCNN,
}

MODEL_SLUG: Dict[str, str] = {
    "UltraTiny1DCNN": "ultratiny_1dcnn",
    "DepthwiseSepTCN": "depthwisesep_tcn",
    "CompactRes1DCNN": "compact_res_1dcnn",
}


if __name__ == "__main__":
    x = torch.randn(2, 9, 128)
    for name, ctor in MODEL_REGISTRY.items():
        m = ctor().eval()
        fused = fuse_model_bn(m)
        with torch.no_grad():
            err = (m(x) - fused(x)).abs().max().item()
        n_params = sum(p.numel() for p in fused.parameters())
        print(f"{name:18s} | fused_params={n_params:6d} | bn_fuse_max_err={err:.2e}")
