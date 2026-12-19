#!/usr/bin/env python3
"""Export real quantized INT8 weights, INT32 biases, and Q31 fixed-point requantization
parameters from exported_models/depthwisesep_tcn_int8_qdq.onnx into a zero-heap C99 ROM
header (depthwise_sep_tcn_weights.h) for ARM Cortex-M7 bare-metal inference.

STRICT_REAL_SOLVE = True: every weight, bias, scale, and zero-point is extracted verbatim
from the trained ONNX QDQ model (DepthwiseSepTCN PTQ-INT8, 95.89% unseen UCI HAR accuracy).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnx
from onnx import numpy_helper


def quantize_multiplier_q31(real_multiplier: float) -> Tuple[int, int]:
    """Decompose real_multiplier > 0 into (mult_q31, rshift) such that:
        real_multiplier ~= (mult_q31 / 2^31) * 2^(-rshift)
    with mult_q31 in [2^30, 2^31 - 1] and rshift >= 0 (matching CMSIS-NN / TFLite).
    """
    if real_multiplier <= 0.0:
        return 0, 0
    # frexp returns m in [0.5, 1.0) and exp such that real_multiplier = m * 2^exp
    mantissa, exp = math.frexp(real_multiplier)
    q31 = int(round(mantissa * (1 << 31)))
    if q31 == (1 << 31):
        q31 //= 2
        exp += 1
    rshift = -exp
    if rshift < 0:
        # Handle multipliers >= 1.0 cleanly by shifting left (negative rshift)
        pass
    assert 0 < q31 < (1 << 31), f"Invalid q31={q31} for mult={real_multiplier}"
    assert -30 <= rshift <= 30, f"Unexpected rshift={rshift} for mult={real_multiplier}"
    return q31, rshift


def quantize_add_multipliers(
    s_a: float, s_b: float, s_out: float
) -> Tuple[int, int, int]:
    """Compute common shift and Q31-like int32 multipliers for:
        y = round(( (a - zp_a) * s_a + (b - zp_b) * s_b ) / s_out) + zp_out
    Uses int64 accumulation: ((a-zp_a)*ma + (b-zp_b)*mb) >> total_shift.
    Choose fixed Q24 representation (shift = 24) or dynamic max-scale Q30:
        ma = round((s_a / s_out) * 2^frac_bits)
        mb = round((s_b / s_out) * 2^frac_bits)
    With frac_bits chosen so max(ma, mb) fits cleanly in [2^29, 2^30 - 1] (no overflow in int32).
    """
    ra = s_a / s_out
    rb = s_b / s_out
    rmax = max(ra, rb)
    _, exp = math.frexp(rmax)
    # Place max ratio in [0.5, 1.0) * 2^30 -> frac_bits = 30 - exp
    frac_bits = 30 - exp
    ma = int(round(ra * (1 << frac_bits)))
    mb = int(round(rb * (1 << frac_bits)))
    assert 0 <= ma < (1 << 31) and 0 <= mb < (1 << 31)
    assert 1 <= frac_bits <= 40
    return ma, mb, frac_bits


def fmt_c_array(arr: np.ndarray, c_type: str, name: str, per_line: int = 16) -> str:
    flat = arr.reshape(-1).tolist()
    lines = [f"static const {c_type} {name}[{len(flat)}] = {{"]
    for i in range(0, len(flat), per_line):
        chunk = ", ".join(str(int(v)) for v in flat[i : i + per_line])
        comma = "," if (i + per_line) < len(flat) else ""
        lines.append(f"    {chunk}{comma}")
    lines.append("};")
    return "\n".join(lines)


def main() -> int:
    kernel_dir = Path(__file__).resolve().parent
    proj_dir = kernel_dir.parent.parent
    onnx_path = proj_dir / "exported_models" / "depthwisesep_tcn_int8_qdq.onnx"
    out_h = kernel_dir / "depthwise_sep_tcn_weights.h"

    if not onnx_path.is_file():
        raise FileNotFoundError(f"Missing ONNX QDQ model: {onnx_path}")

    model = onnx.load(str(onnx_path))
    inits: Dict[str, np.ndarray] = {
        i.name: numpy_helper.to_array(i) for i in model.graph.initializer
    }

    # Build DequantizeLinear lookup: dequant_output -> (q_name, scale_name, zp_name)
    dq_map: Dict[str, Tuple[str, str, str]] = {}
    q_map: Dict[str, Tuple[str, str, str]] = {}
    for n in model.graph.node:
        if n.op_type == "DequantizeLinear":
            dq_map[n.output[0]] = (n.input[0], n.input[1], n.input[2])
        elif n.op_type == "QuantizeLinear":
            q_map[n.input[0]] = (n.output[0], n.input[1], n.input[2])

    # Verify architecture matches expected DepthwiseSepTCN layers
    conv_specs = [
        ("stem", "stem.conv", "/stem/act/Relu_output_0", True),
        ("b1_skip", "block1.skip.conv", "/block1/skip/conv/Conv_output_0", False),
        ("b1_dw", "block1.dw.conv", "/block1/dw/act/Relu_output_0", True),
        ("b1_pw", "block1.pw.conv", "/block1/pw/conv/Conv_output_0", False),
        ("b2_skip", "block2.skip.conv", "/block2/skip/conv/Conv_output_0", False),
        ("b2_dw", "block2.dw.conv", "/block2/dw/act/Relu_output_0", True),
        ("b2_pw", "block2.pw.conv", "/block2/pw/conv/Conv_output_0", False),
        ("b3_dw", "block3.dw.conv", "/block3/dw/act/Relu_output_0", True),
        ("b3_pw", "block3.pw.conv", "/block3/pw/conv/Conv_output_0", False),
        ("b4_dw", "block4.dw.conv", "/block4/dw/act/Relu_output_0", True),
        ("b4_pw", "block4.pw.conv", "/block4/pw/conv/Conv_output_0", False),
        ("fc", "classifier", "logits_QuantizeLinear_Input", False),
    ]

    # Locate node inputs for each conv/gemm to verify exact input scale/zp
    op_nodes_by_weight: Dict[str, onnx.NodeProto] = {}
    add_nodes_by_out: Dict[str, onnx.NodeProto] = {}
    for n in model.graph.node:
        if n.op_type in ("Conv", "Gemm"):
            w_q_name = dq_map[n.input[1]][0]
            op_nodes_by_weight[w_q_name] = n
        elif n.op_type == "Add":
            add_nodes_by_out[n.output[0]] = n

    lines: List[str] = [
        "/* Auto-generated by stm32_deploy/c_int8_kernel/export_c_weights.py — DO NOT EDIT.",
        " * Source ONNX : exported_models/depthwisesep_tcn_int8_qdq.onnx",
        " * Architecture: DepthwiseSepTCN PTQ-INT8 (20,742 params, 95.89% unseen UCI HAR acc)",
        " * Arithmetic  : Per-channel symmetric INT8 weights, INT32 biases, Q31 integer requant.",
        " */",
        "",
        "#ifndef TCN_INT8_WEIGHTS_H",
        "#define TCN_INT8_WEIGHTS_H",
        "",
        "#include <stdint.h>",
        "",
        "#define TCN_IN_CHANNELS   9",
        "#define TCN_IN_LENGTH     128",
        "#define TCN_NUM_CLASSES   6",
        "",
    ]

    # Global input & output quantization parameters
    in_scale = float(inits["imu_window_scale"])
    in_zp = int(inits["imu_window_zero_point"])
    out_scale = float(inits["logits_scale"])
    out_zp = int(inits["logits_zero_point"])

    lines.append(f"#define TCN_INPUT_SCALE      ({in_scale:.10e}f)")
    lines.append(f"#define TCN_INPUT_INV_SCALE  ({1.0 / in_scale:.10e}f)")
    lines.append(f"#define TCN_INPUT_ZP         ({in_zp})")
    lines.append(f"#define TCN_LOGITS_SCALE     ({out_scale:.10e}f)")
    lines.append(f"#define TCN_LOGITS_ZP        ({out_zp})")
    lines.append("")

    total_wt_bytes = 0
    total_bias_bytes = 0
    total_req_bytes = 0

    for cname, prefix, out_tensor, has_relu in conv_specs:
        w_q_name = f"{prefix}.weight_quantized"
        w_s_name = f"{prefix}.weight_scale"
        w_zp_name = f"{prefix}.weight_zero_point"
        b_q_name = f"{prefix}.bias_quantized"

        node = op_nodes_by_weight[w_q_name]
        _, x_s_name, x_zp_name = dq_map[node.input[0]]
        _, y_s_name, y_zp_name = q_map[out_tensor]

        x_scale = float(inits[x_s_name])
        x_zp = int(inits[x_zp_name])
        y_scale = float(inits[y_s_name])
        y_zp = int(inits[y_zp_name])

        w_q = inits[w_q_name].astype(np.int8)
        w_s = inits[w_s_name].astype(np.float64)
        w_zp = inits[w_zp_name]
        b_q = inits[b_q_name].astype(np.int32)

        assert int(np.max(np.abs(w_zp))) == 0, f"Non-zero weight ZP in {prefix}"
        out_ch = int(w_q.shape[0])
        assert b_q.shape == (out_ch,)

        mults = np.zeros(out_ch, dtype=np.int32)
        rshifts = np.zeros(out_ch, dtype=np.int8)
        for oc in range(out_ch):
            real_m = (x_scale * float(w_s[oc])) / y_scale
            m_q31, rs = quantize_multiplier_q31(real_m)
            mults[oc] = m_q31
            rshifts[oc] = rs

        act_min = y_zp if has_relu else -128
        tag = cname.upper()
        lines.append(f"/* Layer: {prefix} | shape={tuple(int(d) for d in w_q.shape)} | relu={has_relu} */")
        lines.append(f"#define TCN_{tag}_IN_ZP     ({x_zp})")
        lines.append(f"#define TCN_{tag}_OUT_ZP    ({y_zp})")
        lines.append(f"#define TCN_{tag}_ACT_MIN   ({act_min})")
        lines.append(fmt_c_array(w_q, "int8_t", f"TCN_{tag}_WEIGHT"))
        lines.append(fmt_c_array(b_q, "int32_t", f"TCN_{tag}_BIAS", per_line=8))
        lines.append(fmt_c_array(mults, "int32_t", f"TCN_{tag}_MULT", per_line=8))
        lines.append(fmt_c_array(rshifts, "int8_t", f"TCN_{tag}_RSHIFT", per_line=16))
        lines.append("")

        total_wt_bytes += int(w_q.size)
        total_bias_bytes += int(b_q.size) * 4
        total_req_bytes += int(mults.size) * 4 + int(rshifts.size)

    # Residual Add layers (4 blocks, all followed by fused ReLU -> act_min = out_zp = -128)
    add_specs = [
        ("b1_add", "/block1/relu/Relu_output_0"),
        ("b2_add", "/block2/relu/Relu_output_0"),
        ("b3_add", "/block3/relu/Relu_output_0"),
        ("b4_add", "/block4/relu/Relu_output_0"),
    ]
    for cname, out_tensor in add_specs:
        node = add_nodes_by_out[out_tensor]
        _, sa_name, zpa_name = dq_map[node.input[0]]
        _, sb_name, zpb_name = dq_map[node.input[1]]
        _, sy_name, zpy_name = q_map[out_tensor]

        sa, zpa = float(inits[sa_name]), int(inits[zpa_name])
        sb, zpb = float(inits[sb_name]), int(inits[zpb_name])
        sy, zpy = float(inits[sy_name]), int(inits[zpy_name])
        ma, mb, fbits = quantize_add_multipliers(sa, sb, sy)

        tag = cname.upper()
        lines.append(f"/* Residual Add + ReLU: {out_tensor} */")
        lines.append(f"#define TCN_{tag}_ZPA      ({zpa})")
        lines.append(f"#define TCN_{tag}_ZPB      ({zpb})")
        lines.append(f"#define TCN_{tag}_ZPOUT    ({zpy})")
        lines.append(f"#define TCN_{tag}_ACT_MIN  ({zpy})")
        lines.append(f"#define TCN_{tag}_MULT_A   ({ma}LL)")
        lines.append(f"#define TCN_{tag}_MULT_B   ({mb}LL)")
        lines.append(f"#define TCN_{tag}_SHIFT    ({fbits})")
        lines.append("")

    # GlobalAveragePool1d (L = 16): /block4/relu/Relu_output_0 -> /gap/GlobalAveragePool_output_0
    gap_in_s = float(inits["/block4/relu/Relu_output_0_scale"])
    gap_in_zp = int(inits["/block4/relu/Relu_output_0_zero_point"])
    gap_out_s = float(inits["/gap/GlobalAveragePool_output_0_scale"])
    gap_out_zp = int(inits["/gap/GlobalAveragePool_output_0_zero_point"])
    gap_mult, gap_rshift = quantize_multiplier_q31((gap_in_s / 16.0) / gap_out_s)

    lines.append("/* GlobalAveragePool (L=16) requantization */")
    lines.append(f"#define TCN_GAP_IN_ZP      ({gap_in_zp})")
    lines.append(f"#define TCN_GAP_OUT_ZP     ({gap_out_zp})")
    lines.append(f"#define TCN_GAP_MULT       ({gap_mult})")
    lines.append(f"#define TCN_GAP_RSHIFT     ({gap_rshift})")
    lines.append("")
    lines.append("#endif /* TCN_INT8_WEIGHTS_H */")
    lines.append("")

    out_h.write_text("\n".join(lines), encoding="utf-8")
    print(f"[EXPORTED] {out_h}")
    print(f"  INT8 weights : {total_wt_bytes:,} bytes")
    print(f"  INT32 biases : {total_bias_bytes:,} bytes")
    print(f"  Q31 requant  : {total_req_bytes:,} bytes")
    print(f"  Total ROM    : {total_wt_bytes + total_bias_bytes + total_req_bytes:,} bytes "
          f"({(total_wt_bytes + total_bias_bytes + total_req_bytes)/1024.0:.2f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
