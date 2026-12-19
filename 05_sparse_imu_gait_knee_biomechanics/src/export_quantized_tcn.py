"""Export BN-Fused FP32 + Static INT8 QDQ ONNX models of CausalDepthwiseSepTCN
and verify strict numerical parity, exact causal impulse response, analytical MCU
footprint (MACs, INT8 weight KB, ping-pong activation SRAM), and ARM64 ORT latency.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)

from src.knee_angle_regression import regression_metrics
from src.models import CausalDepthwiseSepTCN, count_parameters


class _CalibrationReader(CalibrationDataReader):
    def __init__(self, input_name: str, calib_array: np.ndarray) -> None:
        self.input_name = input_name
        self.samples = [calib_array[i : i + 1].astype(np.float32) for i in range(len(calib_array))]
        self._iter = iter(self.samples)

    def get_next(self) -> Dict[str, np.ndarray] | None:
        sample = next(self._iter, None)
        if sample is None:
            return None
        return {self.input_name: sample}

    def rewind(self) -> None:
        self._iter = iter(self.samples)


def profile_causal_tcn_analytical(model: CausalDepthwiseSepTCN, input_shape: tuple[int, int, int]) -> Dict[str, Any]:
    """Compute exact Conv1d MACs, weight memory (FP32 & INT8), and ping-pong peak activation SRAM."""
    macs_total = 0
    layer_macs: List[Dict[str, Any]] = []
    peak_act_elems = 0
    peak_layer_name = ""

    hooks = []

    def _hook(name: str):
        def fn(mod: nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            nonlocal macs_total, peak_act_elems, peak_layer_name
            x = inp[0]
            in_elems = int(x.numel())
            out_elems = int(out.numel())
            if in_elems + out_elems > peak_act_elems:
                peak_act_elems = in_elems + out_elems
                peak_layer_name = name
            if isinstance(mod, nn.Conv1d):
                l_out = int(out.shape[-1])
                c_in = mod.in_channels
                c_out = mod.out_channels
                k = mod.kernel_size[0]
                g = mod.groups
                m = int(l_out * c_out * (c_in // g) * k)
                macs_total += m
                layer_macs.append({"layer": name, "macs": m, "out_shape": list(out.shape)})
        return fn

    for nm, mod in model.named_modules():
        if isinstance(mod, nn.Conv1d):
            hooks.append(mod.register_forward_hook(_hook(nm)))

    dummy = torch.zeros(input_shape, dtype=torch.float32)
    with torch.no_grad():
        _ = model(dummy)
    for h in hooks:
        h.remove()

    n_params = count_parameters(model)
    n_weight_params = sum(p.numel() for nm, p in model.named_parameters() if "weight" in nm)
    n_bias_params = sum(p.numel() for nm, p in model.named_parameters() if "bias" in nm)
    return {
        "trainable_params": int(n_params),
        "weight_params": int(n_weight_params),
        "bias_params": int(n_bias_params),
        "analytical_fp32_weights_kb": round(n_params * 4.0 / 1024.0, 3),
        "analytical_int8_weights_kb": round((n_weight_params * 1.0 + n_bias_params * 4.0) / 1024.0, 3),
        "analytical_macs": int(macs_total),
        "peak_pingpong_act_elems": int(peak_act_elems),
        "peak_pingpong_layer": peak_layer_name,
        "peak_act_fp32_kb": round(peak_act_elems * 4.0 / 1024.0, 3),
        "peak_act_int8_kb": round(peak_act_elems * 1.0 / 1024.0, 3),
        "layer_breakdown": layer_macs,
    }


def verify_exact_causal_impulse_response(model: CausalDepthwiseSepTCN, in_channels: int, win_len: int) -> Dict[str, Any]:
    """Verify mathematically that perturbing future samples t > t0 produces EXACT 0.0 change at <= t0."""
    model.eval()
    rng = np.random.default_rng(123)
    x_base = torch.from_numpy(rng.standard_normal((2, in_channels, win_len)).astype(np.float32))
    t_split = win_len // 2
    x_fut = x_base.clone()
    x_fut[:, :, t_split + 1 :] += 1e4  # massive future perturbation

    with torch.no_grad():
        y_base = model.forward_seq(x_base)
        y_fut = model.forward_seq(x_fut)
        diff = (y_fut - y_base).abs()
        max_past_leakage = float(diff[:, :, : t_split + 1].max().item())
        max_future_response = float(diff[:, :, t_split + 1 :].max().item())

        # Also extract causal impulse response from a unit pulse at t_pulse = 10
        x_zero = torch.zeros((1, in_channels, win_len), dtype=torch.float32)
        x_imp = torch.zeros((1, in_channels, win_len), dtype=torch.float32)
        t_pulse = 10
        x_imp[:, :, t_pulse] = 1.0
        imp_resp = (model.forward_seq(x_imp) - model.forward_seq(x_zero)).squeeze().numpy()
        pre_pulse_max = float(np.max(np.abs(imp_resp[:t_pulse])))

    assert max_past_leakage == 0.0, f"CAUSALITY VIOLATION: past leakage = {max_past_leakage}"
    assert pre_pulse_max == 0.0, f"CAUSALITY VIOLATION: pre-pulse impulse = {pre_pulse_max}"
    assert max_future_response > 0.0, "Model ignored future perturbation!"
    return {
        "split_index": int(t_split),
        "max_past_leakage_under_1e4_future_perturbation": max_past_leakage,
        "max_future_response": round(max_future_response, 4),
        "impulse_t_pulse": int(t_pulse),
        "pre_pulse_max_abs": pre_pulse_max,
        "impulse_response_curve": [round(float(v), 5) for v in imp_resp],
        "strictly_causal_verified": True,
    }


def benchmark_ort_latency(onnx_path: str, sample_input: np.ndarray, warmup: int = 100, runs: int = 1000) -> Dict[str, float]:
    """Measure single-threaded host CPUExecutionProvider latency over 1,000 timed runs."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    feed = {in_name: sample_input.astype(np.float32)}
    for _ in range(warmup):
        sess.run(None, feed)
    times_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, feed)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 4),
        "std_ms": round(float(arr.std()), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "runs": int(runs),
    }


def run_ort_predictions(onnx_path: str, X_test: np.ndarray) -> np.ndarray:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    preds = np.empty((len(X_test),), dtype=np.float32)
    for i in range(len(X_test)):
        out = sess.run(None, {in_name: X_test[i : i + 1].astype(np.float32)})[0]
        preds[i] = float(out.reshape(-1)[0])
    return preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Export & Verify FP32 + Static INT8 QDQ ONNX CausalDepthwiseSepTCN")
    parser.add_argument(
        "--ckpt-path",
        type=str,
        default=os.environ.get("GAIT_CKPT_PATH", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "fold0_causal_tcn_ckpt.pt")),
    )
    parser.add_argument("--out-dir", type=str, default=".")
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt_path, map_location="cpu", weights_only=False)
    in_ch = int(ckpt["in_channels"])
    win_len = int(ckpt["win_len"])
    calib_X = np.asarray(ckpt["calib_X"], dtype=np.float32)
    test_X = np.asarray(ckpt["test_X"], dtype=np.float32)
    test_y = np.asarray(ckpt["test_y"], dtype=np.float32)

    model = CausalDepthwiseSepTCN(
        in_channels=in_ch,
        channels=(32, 48, 48, 32),
        dilations=(1, 2, 4, 8),
        kernel_size=5,
        dropout=0.25,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # 1. Exact Conv1d + BatchNorm1d folding parity check
    fused = model.fuse_for_export()
    with torch.no_grad():
        x_t = torch.from_numpy(test_X)
        y_raw_pt = model(x_t).squeeze(-1).numpy()
        y_fused_pt = fused(x_t).squeeze(-1).numpy()
    bn_fold_max_err = float(np.max(np.abs(y_raw_pt - y_fused_pt)))
    assert bn_fold_max_err < 1e-4, f"BN fold parity error too large: {bn_fold_max_err}"

    # 2. Strict causal impulse-response verification
    causality_report = verify_exact_causal_impulse_response(fused, in_channels=in_ch, win_len=win_len)
    profile_report = profile_causal_tcn_analytical(fused, input_shape=(1, in_ch, win_len))

    # 3. Export opset-17 FP32 ONNX (static [1, C, L] shape for MCU / STEdgeAI readiness)
    exp_dir = os.path.join(args.out_dir, "exported_models")
    os.makedirs(exp_dir, exist_ok=True)
    fp32_path = os.path.join(exp_dir, "causal_tcn_knee_fp32.onnx")
    int8_path = os.path.join(exp_dir, "causal_tcn_knee_int8_qdq.onnx")

    dummy_in = torch.zeros((1, in_ch, win_len), dtype=torch.float32)
    torch.onnx.export(
        fused,
        dummy_in,
        fp32_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["emg_stream_100hz"],
        output_names=["knee_angle_deg"],
        dynamo=False,
    )
    onnx_fp32 = onnx.load(fp32_path)
    onnx.checker.check_model(onnx_fp32)
    fp32_ops = sorted(set(n.op_type for n in onnx_fp32.graph.node))
    assert "BatchNormalization" not in fp32_ops, "Unfused BatchNormalization op remained in ONNX!"

    # 4. Static INT8 QDQ PTQ calibrated strictly on 256 Fold-0 training windows (zero test leakage!)
    reader = _CalibrationReader("emg_stream_100hz", calib_X)
    quantize_static(
        model_input=fp32_path,
        model_output=int8_path,
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=CalibrationMethod.MinMax,
        extra_options={"ActivationSymmetric": False, "WeightSymmetric": True},
    )
    onnx_int8 = onnx.load(int8_path)
    onnx.checker.check_model(onnx_int8)
    int8_ops = sorted(set(n.op_type for n in onnx_int8.graph.node))
    assert "QuantizeLinear" in int8_ops and "DequantizeLinear" in int8_ops

    # 5. Evaluate FP32 ONNX vs INT8 QDQ ONNX across ALL unseen Fold-0 test windows
    pred_fp32 = run_ort_predictions(fp32_path, test_X)
    pred_int8 = run_ort_predictions(int8_path, test_X)

    pt_vs_onnx_max = float(np.max(np.abs(y_fused_pt - pred_fp32)))
    pt_vs_onnx_mean = float(np.mean(np.abs(y_fused_pt - pred_fp32)))
    fp32_vs_int8_abs = np.abs(pred_fp32 - pred_int8)
    fp32_vs_int8_signed = pred_int8 - pred_fp32

    m_fp32 = regression_metrics(test_y, pred_fp32)
    m_int8 = regression_metrics(test_y, pred_int8)

    # 6. Host single-threaded CPU latency benchmarks
    lat_fp32 = benchmark_ort_latency(fp32_path, test_X[:1], warmup=100, runs=1000)
    lat_int8 = benchmark_ort_latency(int8_path, test_X[:1], warmup=100, runs=1000)

    # Store subsampled scatter points (up to 600 points) for clean high-DPI plotting
    step_sub = max(1, len(test_y) // 600)
    scatter_sample = {
        "y_true_deg": [round(float(v), 2) for v in test_y[::step_sub]],
        "pred_fp32_deg": [round(float(v), 2) for v in pred_fp32[::step_sub]],
        "pred_int8_deg": [round(float(v), 2) for v in pred_int8[::step_sub]],
        "quant_err_deg": [round(float(v), 4) for v in fp32_vs_int8_signed],
    }

    report = {
        "model_name": "CausalDepthwiseSepTCN",
        "input_shape": [1, in_ch, win_len],
        "control_loop_hz": 100.0,
        "window_ms": win_len * 10,
        "train_subjects": ckpt["train_subjects"],
        "unseen_test_subjects": ckpt["test_subjects"],
        "n_calibration_train_windows": int(len(calib_X)),
        "n_unseen_test_windows": int(len(test_y)),
        "bn_fusion_max_abs_err": bn_fold_max_err,
        "pytorch_vs_onnx_fp32": {
            "max_abs_err_deg": pt_vs_onnx_max,
            "mean_abs_err_deg": pt_vs_onnx_mean,
        },
        "onnx_fp32": {
            "file": os.path.basename(fp32_path),
            "file_size_kb": round(os.path.getsize(fp32_path) / 1024.0, 2),
            "op_types": fp32_ops,
            "unseen_test_metrics": m_fp32,
            "host_ort_latency_ms": lat_fp32,
        },
        "onnx_int8_qdq": {
            "file": os.path.basename(int8_path),
            "file_size_kb": round(os.path.getsize(int8_path) / 1024.0, 2),
            "op_types": int8_ops,
            "unseen_test_metrics": m_int8,
            "host_ort_latency_ms": lat_int8,
            "delta_rmse_vs_fp32_deg": round(m_int8["rmse_deg"] - m_fp32["rmse_deg"], 4),
            "delta_mae_vs_fp32_deg": round(m_int8["mae_deg"] - m_fp32["mae_deg"], 4),
            "delta_pearson_r_vs_fp32": round(m_int8["pearson_r"] - m_fp32["pearson_r"], 4),
            "fp32_vs_int8_mean_abs_diff_deg": round(float(fp32_vs_int8_abs.mean()), 4),
            "fp32_vs_int8_p95_abs_diff_deg": round(float(np.percentile(fp32_vs_int8_abs, 95)), 4),
            "fp32_vs_int8_max_abs_diff_deg": round(float(fp32_vs_int8_abs.max()), 4),
            "fp32_vs_int8_pearson_r": round(float(np.corrcoef(pred_fp32, pred_int8)[0, 1]), 6),
        },
        "analytical_mcu_profile": profile_report,
        "causality_verification": causality_report,
        "norm_stats_fold0_train_only": {
            "mean": [round(float(v), 6) for v in ckpt["norm_mean"].reshape(-1)],
            "std": [round(float(v), 6) for v in ckpt["norm_std"].reshape(-1)],
        },
        "plot_samples": scatter_sample,
    }

    report_path = os.path.join(exp_dir, "onnx_parity_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[ONNX] Exported FP32 ({report['onnx_fp32']['file_size_kb']} KB) & Static INT8 QDQ ({report['onnx_int8_qdq']['file_size_kb']} KB)")
    print(f"  BN fold max_err      = {bn_fold_max_err:.3e} | PyTorch vs ONNX max_err = {pt_vs_onnx_max:.3e}")
    print(f"  Causality past leak  = {causality_report['max_past_leakage_under_1e4_future_perturbation']:.1e} (VERIFIED)")
    print(f"  FP32 Unseen Fold-0   : RMSE={m_fp32['rmse_deg']:.2f}°, MAE={m_fp32['mae_deg']:.2f}°, r={m_fp32['pearson_r']:.4f} | ORT {lat_fp32['mean_ms']:.4f} ms")
    print(f"  INT8 Unseen Fold-0   : RMSE={m_int8['rmse_deg']:.2f}°, MAE={m_int8['mae_deg']:.2f}°, r={m_int8['pearson_r']:.4f} | ORT {lat_int8['mean_ms']:.4f} ms")
    print(f"  FP32 vs INT8 parity  : mean|Δ|={report['onnx_int8_qdq']['fp32_vs_int8_mean_abs_diff_deg']:.4f}°, ΔRMSE={report['onnx_int8_qdq']['delta_rmse_vs_fp32_deg']:+.4f}°, r={report['onnx_int8_qdq']['fp32_vs_int8_pearson_r']:.6f}")
    print(f"  Analytical MCU prof  : {profile_report['trainable_params']} params, {profile_report['analytical_int8_weights_kb']} KB INT8 wt, {profile_report['analytical_macs']:,} MACs, {profile_report['peak_act_int8_kb']} KB peak act SRAM")


if __name__ == "__main__":
    main()
