"""Analytical ARM Cortex-M7 (STM32H723 / CMSIS-NN) MACs & SRAM Memory Profiler.

Uses PyTorch forward hooks on the BatchNorm-fused inference graph (batch size = 1)
to compute exact:
- Total trainable parameters (split into weights vs biases)
- Exact theoretical weight footprint in FP32 (4 B/param) and INT8 (1 B/param),
  plus CMSIS-NN weight(int8)+bias(int32) footprint
- Exact layer-by-layer MACs and FLOPs (2 * MACs)
- Analytical lower-bound peak activation buffer SRAM under ping-pong buffering:
      peak_elems = max_layer(sum(input_elems) + output_elems)
  which accounts for 2-input residual Add branches as well as sequential Conv/Pool/Linear.

NOTE: Analytical SRAM and Flash figures are theoretical lower-bound estimates prior
to STEdgeAI graph memory planning, CMSIS-NN im2col scratch buffers, and firmware overhead.
They MUST NOT be confused with physical STM32H723 board measurements.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

from src.edge_models import ResidualAdd


@dataclass
class LayerProfile:
    """Exact per-layer analytical compute and memory statistics."""

    name: str
    layer_type: str
    input_shapes: List[List[int]]
    output_shape: List[int]
    params: int
    macs: int
    flops: int
    live_activation_elems: int
    live_activation_fp32_kb: float
    live_activation_int8_kb: float


@dataclass
class ModelProfile:
    """Complete analytical Cortex-M7 profile for a BN-fused inference model."""

    model_name: str
    input_shape: List[int]
    total_params: int
    weight_params: int
    bias_params: int
    fp32_weights_kb: float
    int8_weights_kb: float
    cmsis_int8_weights_int32_bias_kb: float
    total_macs: int
    total_flops: int
    macs_millions: float
    peak_activation_elems: int
    peak_activation_layer: str
    analytical_peak_act_fp32_kb: float
    analytical_peak_act_int8_kb: float
    estimate_note: str
    layers: List[LayerProfile]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


def _tensor_elems(t: torch.Tensor) -> int:
    return int(t.numel())


def profile_model_m7(
    fused_model: nn.Module,
    model_name: str,
    input_shape: Tuple[int, int, int] = (1, 9, 128),
) -> ModelProfile:
    """Profile a BN-fused PyTorch model at batch size 1 using forward hooks."""
    model = fused_model.cpu().eval()
    layer_profiles: List[LayerProfile] = []
    hooks = []

    def _register(name: str, module: nn.Module) -> None:
        if isinstance(
            module,
            (nn.Conv1d, nn.Linear, nn.AvgPool1d, nn.AdaptiveAvgPool1d, ResidualAdd),
        ):
            def _hook(mod: nn.Module, inputs: Tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
                in_tensors = [inp for inp in inputs if isinstance(inp, torch.Tensor)]
                in_shapes = [list(t.shape) for t in in_tensors]
                out_shape = list(output.shape)

                in_elems = sum(_tensor_elems(t) for t in in_tensors)
                out_elems = _tensor_elems(output)
                live_elems = in_elems + out_elems

                params = sum(p.numel() for p in mod.parameters(recurse=False))
                macs = 0
                if isinstance(mod, nn.Conv1d):
                    # Output shape: (B, C_out, L_out)
                    b, c_out, l_out = output.shape
                    k = mod.kernel_size[0]
                    c_in_per_group = mod.in_channels // mod.groups
                    macs = int(b * c_out * l_out * c_in_per_group * k)
                elif isinstance(mod, nn.Linear):
                    b = output.shape[0]
                    macs = int(b * mod.in_features * mod.out_features)
                else:
                    # AvgPool1d / AdaptiveAvgPool1d / ResidualAdd: 0 multiply-accumulates
                    macs = 0

                layer_profiles.append(
                    LayerProfile(
                        name=name,
                        layer_type=mod.__class__.__name__,
                        input_shapes=in_shapes,
                        output_shape=out_shape,
                        params=int(params),
                        macs=int(macs),
                        flops=int(2 * macs),
                        live_activation_elems=int(live_elems),
                        live_activation_fp32_kb=round(live_elems * 4.0 / 1024.0, 4),
                        live_activation_int8_kb=round(live_elems * 1.0 / 1024.0, 4),
                    )
                )

            hooks.append(module.register_forward_hook(_hook))

    for name, module in model.named_modules():
        _register(name, module)

    dummy = torch.zeros(input_shape, dtype=torch.float32)
    try:
        with torch.no_grad():
            _ = model(dummy)
    finally:
        for h in hooks:
            h.remove()

    total_params = sum(int(p.numel()) for p in model.parameters())
    bias_params = sum(
        int(p.numel()) for n, p in model.named_parameters() if n.endswith(".bias")
    )
    weight_params = total_params - bias_params

    total_macs = sum(lp.macs for lp in layer_profiles)
    total_flops = 2 * total_macs

    peak_layer = max(layer_profiles, key=lambda lp: lp.live_activation_elems)
    peak_elems = peak_layer.live_activation_elems

    return ModelProfile(
        model_name=model_name,
        input_shape=list(input_shape),
        total_params=total_params,
        weight_params=weight_params,
        bias_params=bias_params,
        fp32_weights_kb=round(total_params * 4.0 / 1024.0, 4),
        int8_weights_kb=round(total_params * 1.0 / 1024.0, 4),
        cmsis_int8_weights_int32_bias_kb=round(
            (weight_params * 1.0 + bias_params * 4.0) / 1024.0, 4
        ),
        total_macs=total_macs,
        total_flops=total_flops,
        macs_millions=round(total_macs / 1e6, 6),
        peak_activation_elems=peak_elems,
        peak_activation_layer=peak_layer.name,
        analytical_peak_act_fp32_kb=round(peak_elems * 4.0 / 1024.0, 4),
        analytical_peak_act_int8_kb=round(peak_elems * 1.0 / 1024.0, 4),
        estimate_note=(
            "Analytical lower-bound peak activation tensor-pair estimate under ping-pong "
            "buffering BEFORE STEdgeAI graph memory planning, CMSIS-NN im2col scratch buffers, "
            "and firmware runtime overhead. Not a physical STM32H723 measurement."
        ),
        layers=layer_profiles,
    )


if __name__ == "__main__":
    from src.edge_models import MODEL_REGISTRY, fuse_model_bn

    for name, ctor in MODEL_REGISTRY.items():
        fused = fuse_model_bn(ctor().eval())
        prof = profile_model_m7(fused, name)
        print(
            f"{name:18s} | params={prof.total_params:6d} | "
            f"INT8_wt={prof.int8_weights_kb:6.2f} KB | "
            f"MACs={prof.total_macs:9,d} ({prof.macs_millions:.3f}M) | "
            f"peak_act_INT8={prof.analytical_peak_act_int8_kb:5.2f} KB ({prof.peak_activation_layer})"
        )
