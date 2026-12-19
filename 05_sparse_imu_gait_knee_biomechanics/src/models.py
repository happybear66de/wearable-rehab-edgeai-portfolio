"""PyTorch continuous knee-angle regression architectures for UCI #278:

1. CausalDepthwiseSepTCN:
   - Strictly causal left-only dilated depthwise-separable temporal convolutions
     (dilations d = 1, 2, 4, 8; receptive field spans full causal window).
   - Supports BOTH streaming sequence-to-sequence `forward_seq(x)` AND causal
     window-end prediction `forward(x) -> (B, 1)`.
   - Exact mathematical Conv1d + BatchNorm1d folding (`fuse_bn()`) for clean
     opset-17 FP32 / Static INT8 QDQ ONNX edge deployment (zero BN ops left!).
2. Simple1DCNN:
   - Compact non-causal 3-layer 1D CNN baseline with global average + last-step pooling.
3. BiGRUKneeRegressor:
   - Non-causal 2-layer bidirectional GRU sequence baseline (quantifies the
     offline non-causal accuracy vs strictly causal real-time latency tradeoff).
"""

from __future__ import annotations

import copy
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def fuse_conv1d_bn1d(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> nn.Conv1d:
    """Mathematically fold BatchNorm1d into preceding Conv1d (exact inference equivalence)."""
    fused = nn.Conv1d(
        in_channels=conv.in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    )
    w = conv.weight.detach().clone()
    b = conv.bias.detach().clone() if conv.bias is not None else torch.zeros(conv.out_channels, dtype=w.dtype)

    gamma = bn.weight.detach()
    beta = bn.bias.detach()
    mean = bn.running_mean.detach()
    var = bn.running_var.detach()
    eps = bn.eps

    inv_std = torch.rsqrt(var + eps)
    scale = gamma * inv_std
    fused.weight.data.copy_(w * scale.view(-1, 1, 1))
    fused.bias.data.copy_((b - mean) * scale + beta)
    return fused


class CausalConv1d(nn.Module):
    """Strictly causal 1D convolution using explicit left-only zero padding.

    Output y[:, :, t] depends ONLY on x[:, :, <= t].
    Using explicit `F.pad(x, (pad_left, 0))` exports cleanly to ONNX `Pad + Conv`
    and guarantees exact zero future leakage.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.pad_left = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            groups=groups,
            padding=0,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_left > 0:
            x = F.pad(x, (self.pad_left, 0))
        return self.conv(x)


class CausalDepthwiseSepBlock(nn.Module):
    """Residual strictly-causal dilated depthwise-separable TCN block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.dw = CausalConv1d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            groups=in_channels,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(in_channels)
        self.pw = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.skip = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=True)
            if in_channels != out_channels
            else nn.Identity()
        )
        self._fused = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        h = self.dw(x)
        if not self._fused:
            h = self.bn1(h)
        h = self.act(h)
        h = self.pw(h)
        if not self._fused:
            h = self.bn2(h)
        h = self.drop(h)
        return self.act(h + residual)

    def fuse_bn_inplace(self) -> None:
        if self._fused:
            return
        self.dw.conv = fuse_conv1d_bn1d(self.dw.conv, self.bn1)
        self.pw = fuse_conv1d_bn1d(self.pw, self.bn2)
        self.bn1 = nn.Identity()
        self.bn2 = nn.Identity()
        self._fused = True


class CausalDepthwiseSepTCN(nn.Module):
    """MCU-ready strictly causal dilated Depthwise-Separable TCN for continuous knee angle.

    Receptive field with kernel_size=5 and dilations=(1, 2, 4, 8):
      RF = 1 + 4*(1 + 2 + 4 + 8) = 61 frames (= 610 ms at 100 Hz).
    Clean 4-block residual architecture (~14k parameters, <16 KB INT8 weights)
    with zero future lookahead and exact Conv1d+BN1d folding for ONNX INT8 export.
    """

    def __init__(
        self,
        in_channels: int = 12,
        channels: Tuple[int, ...] = (32, 48, 48, 32),
        dilations: Tuple[int, ...] = (1, 2, 4, 8),
        kernel_size: int = 5,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.stem_conv = nn.Conv1d(in_channels, channels[0], kernel_size=1, bias=False)
        self.stem_bn = nn.BatchNorm1d(channels[0])
        self.stem_act = nn.ReLU(inplace=True)
        self._fused = False

        blocks = []
        c_prev = channels[0]
        for c_out, dil in zip(channels, dilations):
            blocks.append(
                CausalDepthwiseSepBlock(
                    in_channels=c_prev,
                    out_channels=c_out,
                    kernel_size=kernel_size,
                    dilation=dil,
                    dropout=dropout,
                )
            )
            c_prev = c_out
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Conv1d(c_prev, 1, kernel_size=1, bias=True)

    def forward_seq(self, x: torch.Tensor) -> torch.Tensor:
        """Strictly causal sequence output of shape (B, 1, L): y[:, :, t] uses ONLY x[:, :, <=t]."""
        h = self.stem_conv(x)
        if not self._fused:
            h = self.stem_bn(h)
        h = self.stem_act(h)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return causal prediction at the latest timestamp t = L - 1, shape (B, 1)."""
        y_seq = self.forward_seq(x)
        return y_seq[:, :, -1]

    def fuse_for_export(self) -> "CausalDepthwiseSepTCN":
        """Return a deep-copied eval model with all Conv1d+BatchNorm1d folded cleanly."""
        m = copy.deepcopy(self).cpu().eval()
        if not m._fused:
            m.stem_conv = fuse_conv1d_bn1d(m.stem_conv, m.stem_bn)
            m.stem_bn = nn.Identity()
            for blk in m.blocks:
                blk.fuse_bn_inplace()
            m._fused = True
        return m


class Simple1DCNNRegressor(nn.Module):
    """Non-causal 3-stage 1D CNN baseline for continuous knee angle regression."""

    def __init__(self, in_channels: int = 12, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.Linear(128, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x)
        # Combine global average context + latest temporal representation
        h_avg = h.mean(dim=-1)
        h_last = h[:, :, -1]
        return self.head(torch.cat([h_avg, h_last], dim=-1))


class BiGRUKneeRegressor(nn.Module):
    """Non-causal 2-layer Bidirectional GRU sequence regressor baseline."""

    def __init__(self, in_channels: int = 12, hidden_size: int = 48, dropout: float = 0.2) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
        )
        self.gru = nn.GRU(
            input_size=32,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 4, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x).transpose(1, 2)  # (B, L, 32)
        out, _ = self.gru(h)              # (B, L, 2*H)
        feat = torch.cat([out[:, -1, :], out.mean(dim=1)], dim=-1)
        return self.head(feat)


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
