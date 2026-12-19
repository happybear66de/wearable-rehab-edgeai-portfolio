"""PyTorch deep learning architectures for EEG motor imagery & sEMG gesture decoding.

Models included:
- ``EEGNet`` (Lawhern et al., 2018): Compact temporal + depthwise spatial + separable CNN.
- ``ShallowConvNet`` (Schirrmeister et al., 2017): FBCSP-inspired temporal/spatial conv with
  squaring, average pooling, and log nonlinearity.
- ``DilatedTCN``: Multi-scale dilated 1D residual Temporal Convolutional Network with
  BatchNorm, Dropout, and GlobalAvgPool.
- ``Simple1DCNN``: Lightweight 3-stage 1D convolutional baseline.
- ``CNNBiGRU``: Hybrid 1D-CNN local feature extractor + Bidirectional GRU sequence encoder.

All models accept input tensors of shape ``(batch_size, n_channels, n_samples)`` and return
raw class logits of shape ``(batch_size, n_classes)``.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class EEGNet(nn.Module):
    """EEGNet (Lawhern et al., J. Neural Eng., 2018).

    Architecture:
    1. Temporal Conv2d ``(1, kern_length)`` -> BatchNorm
    2. Depthwise Spatial Conv2d ``(n_channels, 1)`` (groups=F1) -> BatchNorm -> ELU
       -> AvgPool2d ``(1, 4)`` -> Dropout
    3. Depthwise-Separable Conv2d ``(1, sep_kern_length)`` + Pointwise ``(1, 1)``
       -> BatchNorm -> ELU -> AvgPool2d ``(1, 8)`` -> Dropout
    4. Flatten -> Linear classifier
    """

    def __init__(
        self,
        n_channels: int,
        n_samples: int,
        n_classes: int,
        F1: int = 8,
        D: int = 2,
        F2: int = 16,
        kern_length: int = 64,
        sep_kern_length: int = 16,
        pool1: int = 4,
        pool2: int = 8,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.n_samples = n_samples
        self.n_classes = n_classes

        # Block 1: Temporal + Depthwise Spatial convolution
        pad_t = kern_length // 2
        self.conv_temporal = nn.Conv2d(
            1,
            F1,
            kernel_size=(1, kern_length),
            padding=(0, pad_t),
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(F1)

        self.conv_spatial = nn.Conv2d(
            F1,
            F1 * D,
            kernel_size=(n_channels, 1),
            groups=F1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d(kernel_size=(1, pool1))
        self.drop1 = nn.Dropout(dropout)

        # Block 2: Separable convolution (depthwise temporal + pointwise mixing)
        pad_sep = sep_kern_length // 2
        self.conv_sep_depth = nn.Conv2d(
            F1 * D,
            F1 * D,
            kernel_size=(1, sep_kern_length),
            padding=(0, pad_sep),
            groups=F1 * D,
            bias=False,
        )
        self.conv_sep_point = nn.Conv2d(
            F1 * D,
            F2,
            kernel_size=(1, 1),
            bias=False,
        )
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d(kernel_size=(1, pool2))
        self.drop2 = nn.Dropout(dropout)

        # Dynamically infer flattened feature dimension
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_samples)
            feat_dim = self._forward_features(dummy).shape[1]

        self.classifier = nn.Linear(feat_dim, n_classes)

    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        t_len = x.shape[-1]
        x = self.conv_temporal(x)[..., :t_len]
        x = self.bn1(x)
        x = self.conv_spatial(x)
        x = self.bn2(x)
        x = F.elu(x)
        x = self.pool1(x)
        x = self.drop1(x)

        t_len2 = x.shape[-1]
        x = self.conv_sep_depth(x)[..., :t_len2]
        x = self.conv_sep_point(x)
        x = self.bn3(x)
        x = F.elu(x)
        x = self.pool2(x)
        x = self.drop2(x)
        return torch.flatten(x, start_dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(1)  # (B, 1, C, T)
        feats = self._forward_features(x)
        return self.classifier(feats)


class ShallowConvNet(nn.Module):
    """ShallowConvNet (Schirrmeister et al., Human Brain Mapping, 2017).

    Mimics Filter Bank CSP by chaining temporal convolution, spatial convolution,
    element-wise squaring, temporal average pooling, and logarithmic compression.
    """

    def __init__(
        self,
        n_channels: int,
        n_samples: int,
        n_classes: int,
        n_filters_time: int = 40,
        n_filters_spat: int = 40,
        filter_time_length: int = 25,
        pool_time_length: int = 75,
        pool_time_stride: int = 15,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.conv_time = nn.Conv2d(
            1,
            n_filters_time,
            kernel_size=(1, filter_time_length),
            bias=True,
        )
        self.conv_spat = nn.Conv2d(
            n_filters_time,
            n_filters_spat,
            kernel_size=(n_channels, 1),
            bias=False,
        )
        self.bn = nn.BatchNorm2d(n_filters_spat, eps=1e-5, momentum=0.1)
        eff_pool = min(pool_time_length, max(4, n_samples - filter_time_length + 1))
        eff_stride = min(pool_time_stride, eff_pool)
        self.pool = nn.AvgPool2d(kernel_size=(1, eff_pool), stride=(1, eff_stride))
        self.drop = nn.Dropout(dropout)

        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_samples)
            feat_dim = self._forward_features(dummy).shape[1]

        self.classifier = nn.Linear(feat_dim, n_classes)

    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_time(x)
        x = self.conv_spat(x)
        x = self.bn(x)
        x = x * x  # squaring nonlinearity (instantaneous power)
        x = self.pool(x)
        x = torch.log(torch.clamp(x, min=1e-6))  # log-power compression
        x = self.drop(x)
        return torch.flatten(x, start_dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(1)
        feats = self._forward_features(x)
        return self.classifier(feats)


class _DilatedResidualBlock(nn.Module):
    """Single multi-scale dilated 1D residual block with optional causal padding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.3,
        causal: bool = False,
    ) -> None:
        super().__init__()
        self.causal = causal
        self.kernel_size = kernel_size
        self.dilation = dilation

        if causal:
            self.pad_left = (kernel_size - 1) * dilation
            self.pad_right = 0
        else:
            total_pad = (kernel_size - 1) * dilation
            self.pad_left = total_pad // 2
            self.pad_right = total_pad - self.pad_left

        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size=kernel_size, dilation=dilation, bias=False
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size=kernel_size, dilation=dilation, bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.drop2 = nn.Dropout(dropout)

        self.shortcut = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
            if in_channels != out_channels
            else nn.Identity()
        )

    def _pad(self, x: torch.Tensor) -> torch.Tensor:
        return F.pad(x, (self.pad_left, self.pad_right))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(self._pad(x))
        out = self.drop1(F.gelu(self.bn1(out)))
        out = self.conv2(self._pad(out))
        out = self.drop2(F.gelu(self.bn2(out)))
        return F.gelu(out + self.shortcut(x))


class DilatedTCN(nn.Module):
    """Multi-scale Dilated Temporal Convolutional Network for EEG and sEMG decoding.

    Uses exponentially growing dilations to expand temporal receptive fields without
    losing temporal resolution, followed by Global Average Pooling and a linear head.
    """

    def __init__(
        self,
        n_channels: int,
        n_samples: int,
        n_classes: int,
        hidden_channels: int = 64,
        kernel_size: int = 5,
        dilations: Sequence[int] = (1, 2, 4, 8),
        dropout: float = 0.3,
        causal: bool = False,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.n_samples = n_samples
        self.n_classes = n_classes

        self.stem = nn.Sequential(
            nn.Conv1d(n_channels, hidden_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(hidden_channels),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            *[
                _DilatedResidualBlock(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    kernel_size=kernel_size,
                    dilation=d,
                    dropout=dropout,
                    causal=causal,
                )
                for d in dilations
            ]
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(start_dim=1),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            x = x.squeeze(1)
        h = self.stem(x)
        h = self.blocks(h)
        return self.head(h)


class Simple1DCNN(nn.Module):
    """Lightweight 3-stage 1D-CNN baseline for multi-channel biosignal windows."""

    def __init__(
        self,
        n_channels: int,
        n_samples: int,
        n_classes: int,
        base_channels: int = 32,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        self.encoder = nn.Sequential(
            nn.Conv1d(n_channels, c1, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(dropout * 0.5),
            nn.Conv1d(c1, c2, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(dropout * 0.75),
            nn.Conv1d(c2, c3, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(c3),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Dropout(dropout),
            nn.Linear(c3, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            x = x.squeeze(1)
        return self.classifier(self.encoder(x))


class CNNBiGRU(nn.Module):
    """Hybrid 1D-CNN feature extractor + Bidirectional GRU sequence decoder."""

    def __init__(
        self,
        n_channels: int,
        n_samples: int,
        n_classes: int,
        cnn_channels: int = 64,
        gru_hidden: int = 64,
        gru_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(n_channels, cnn_channels // 2, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(cnn_channels // 2),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(dropout * 0.5),
            nn.Conv1d(cnn_channels // 2, cnn_channels, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(cnn_channels),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(dropout * 0.5),
        )
        self.bigru = nn.GRU(
            input_size=cnn_channels,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(gru_hidden * 2)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(gru_hidden * 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            x = x.squeeze(1)
        feat = self.cnn(x)  # (B, F, T')
        seq = feat.transpose(1, 2)  # (B, T', F)
        out, _ = self.bigru(seq)  # (B, T', 2*H)
        pooled = self.norm(out.mean(dim=1))
        return self.head(pooled)
