"""Simulated INT8 Quantization-Aware Training (QAT) with Straight-Through Estimator (STE).

Implements deployment-aligned INT8 fake quantization on a BatchNorm-folded PyTorch model:
- Weights: symmetric per-channel INT8 fake-quant ([-127, 127]), matching CMSIS-NN
  `arm_convolve_s8` / `arm_fully_connected_s8` and ONNX Runtime QDQ `per_channel=True`.
- Activations: per-tensor asymmetric INT8 fake-quant ([-128, 127]) with EMA range
  tracking, matching ONNX Runtime QDQ `QuantType.QInt8` (`ActivationSymmetric=False`)
  and CMSIS-NN INT8 activation quantization.

After QAT fine-tuning, `strip_fake_quant` converts the wrapped model back to standard
`nn.Conv1d` / `nn.Linear` layers carrying the quantization-adapted weights so the exact
same ONNX export + static INT8 QDQ pipeline can be compared apples-to-apples against PTQ.
"""

from __future__ import annotations

import copy
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _ste_round(x: torch.Tensor) -> torch.Tensor:
    """Round with Straight-Through Estimator (identity gradient in backward pass)."""
    return x + (torch.round(x) - x).detach()


def fake_quant_weight_per_channel_sym(
    weight: torch.Tensor, qmax: int = 127, eps: float = 1e-8
) -> torch.Tensor:
    """Symmetric per-output-channel INT8 fake quantization for Conv1d/Linear weights."""
    # Dimension 0 is out_channels for Conv1d and out_features for Linear
    reduce_dims = tuple(range(1, weight.ndim))
    max_abs = weight.detach().abs().amax(dim=reduce_dims, keepdim=True)
    scale = torch.clamp(max_abs / float(qmax), min=eps)
    q = torch.clamp(_ste_round(weight / scale), -qmax, qmax)
    return q * scale


class ActivationFakeQuantINT8(nn.Module):
    """Per-tensor asymmetric INT8 activation fake-quantizer with EMA min/max observer."""

    def __init__(self, momentum: float = 0.05, qmin: int = -128, qmax: int = 127) -> None:
        super().__init__()
        self.momentum = momentum
        self.qmin = qmin
        self.qmax = qmax
        self.register_buffer("running_min", torch.tensor(0.0))
        self.register_buffer("running_max", torch.tensor(0.0))
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            with torch.no_grad():
                batch_min = x.detach().amin()
                batch_max = x.detach().amax()
                if not bool(self.initialized.item()):
                    self.running_min.copy_(batch_min)
                    self.running_max.copy_(batch_max)
                    self.initialized.fill_(True)
                else:
                    self.running_min.mul_(1.0 - self.momentum).add_(batch_min * self.momentum)
                    self.running_max.mul_(1.0 - self.momentum).add_(batch_max * self.momentum)

        rmin = torch.minimum(self.running_min, torch.zeros_like(self.running_min))
        rmax = torch.maximum(self.running_max, torch.zeros_like(self.running_max))
        scale = torch.clamp((rmax - rmin) / float(self.qmax - self.qmin), min=1e-8)
        zp = torch.round(self.qmin - rmin / scale).clamp(self.qmin, self.qmax)

        q = torch.clamp(_ste_round(x / scale + zp), self.qmin, self.qmax)
        return (q - zp) * scale


class QATConv1d(nn.Module):
    """Drop-in Conv1d wrapper applying STE INT8 fake-quant to inputs, weights, and outputs."""

    def __init__(self, conv: nn.Conv1d) -> None:
        super().__init__()
        self.conv = copy.deepcopy(conv)
        self.act_in = ActivationFakeQuantINT8()
        self.act_out = ActivationFakeQuantINT8()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xq = self.act_in(x)
        wq = fake_quant_weight_per_channel_sym(self.conv.weight)
        y = F.conv1d(
            xq,
            wq,
            self.conv.bias,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )
        return self.act_out(y)


class QATLinear(nn.Module):
    """Drop-in Linear wrapper applying STE INT8 fake-quant to inputs, weights, and outputs."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.linear = copy.deepcopy(linear)
        self.act_in = ActivationFakeQuantINT8()
        self.act_out = ActivationFakeQuantINT8()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xq = self.act_in(x)
        wq = fake_quant_weight_per_channel_sym(self.linear.weight)
        y = F.linear(xq, wq, self.linear.bias)
        return self.act_out(y)


def _replace_layers(
    module: nn.Module, predicate_and_factory: Tuple[type, type]
) -> None:
    for child_name, child in list(module.named_children()):
        if isinstance(child, nn.Conv1d):
            setattr(module, child_name, QATConv1d(child))
        elif isinstance(child, nn.Linear):
            setattr(module, child_name, QATLinear(child))
        else:
            _replace_layers(child, predicate_and_factory)


def wrap_model_for_qat(fused_model: nn.Module) -> nn.Module:
    """Wrap every Conv1d and Linear layer in a BN-folded model with STE INT8 fake-quant."""
    qat_model = copy.deepcopy(fused_model)
    _replace_layers(qat_model, (nn.Conv1d, QATConv1d))
    return qat_model


def strip_fake_quant(qat_model: nn.Module) -> nn.Module:
    """Convert QATConv1d/QATLinear wrappers back into standard Conv1d/Linear modules."""
    clean = copy.deepcopy(qat_model).cpu().eval()

    def _unwrap(module: nn.Module) -> None:
        for child_name, child in list(module.named_children()):
            if isinstance(child, QATConv1d):
                setattr(module, child_name, copy.deepcopy(child.conv))
            elif isinstance(child, QATLinear):
                setattr(module, child_name, copy.deepcopy(child.linear))
            else:
                _unwrap(child)

    _unwrap(clean)
    return clean
