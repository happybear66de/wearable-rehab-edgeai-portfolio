"""Automated pytest suite verifying Edge AI Quantization Benchmark integrity.

Verifies:
1. Model architectures (including dual-IMU 12-channel configurability) & exact BN fusion.
2. Analytical Cortex-M7 profiler invariants (MACs > 0, FLOPs == 2 * MACs, SRAM > 0).
3. All exported FP32 & Static INT8 QDQ ONNX models pass onnx.checker.check_model,
   contain QDQ ops, have zero unfused BatchNorm ops, and compress on disk vs FP32.
4. PyTorch vs ONNX FP32 numerical equivalence (max_abs_err < 1e-4, 100% argmax match).
5. STRICT INTEGRITY GUARD: STM32H723_HARDWARE_BENCHMARK_TEMPLATE.csv and benchmark
   reports contain ZERO fabricated STM32 hardware latency/Flash/RAM numbers.
6. STM32 deployment headers, C harness, shell script dry-run, and figures exist.
"""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from src.edge_models import MODEL_REGISTRY, MODEL_SLUG, fuse_model_bn
from src.m7_profiler import profile_model_m7

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPORT_DIR = PROJECT_ROOT / "exported_models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
STM32_DIR = PROJECT_ROOT / "stm32_deploy"

PENDING_HW_TOKEN = "PENDING_STM32H723_HARDWARE_RUN"


def test_models_bn_fusion_and_dual_imu_portability() -> None:
    """Verify exact BN folding (<1e-5 error), param budgets, and 12-ch knee brace drop-in."""
    param_ranges = {
        "UltraTiny1DCNN": (4000, 8000),
        "DepthwiseSepTCN": (15000, 30000),
        "CompactRes1DCNN": (45000, 80000),
    }
    x_uci = torch.randn(4, 9, 128)
    x_dual_imu = torch.randn(2, 12, 128)

    for name, ctor in MODEL_REGISTRY.items():
        m = ctor(in_channels=9, num_classes=6).eval()
        fused = fuse_model_bn(m)
        with torch.no_grad():
            diff = (m(x_uci) - fused(x_uci)).abs().max().item()
        assert diff < 1e-5, f"{name} BN fusion error too high: {diff}"

        # No BatchNorm1d should remain after fusion
        bn_left = [mod for mod in fused.modules() if isinstance(mod, torch.nn.BatchNorm1d)]
        assert len(bn_left) == 0, f"{name} still has unfused BatchNorm1d layers"

        # Check parameter budget targets
        n_params = sum(p.numel() for p in fused.parameters())
        lo, hi = param_ranges[name]
        assert lo <= n_params <= hi, f"{name} params={n_params} outside [{lo}, {hi}]"

        # Verify direct reconfigurability to dual-IMU knee brace (12 channels x 128)
        m_brace = ctor(in_channels=12, num_classes=5).eval()
        with torch.no_grad():
            out_brace = m_brace(x_dual_imu)
        assert out_brace.shape == (2, 5)


def test_analytical_m7_profiler_invariants() -> None:
    """Verify analytical MACs > 0, FLOPs == 2 * MACs, and positive activation SRAM."""
    for name, ctor in MODEL_REGISTRY.items():
        fused = fuse_model_bn(ctor().eval())
        prof = profile_model_m7(fused, name, input_shape=(1, 9, 128))
        assert prof.total_macs > 0
        assert prof.total_flops == 2 * prof.total_macs
        assert prof.int8_weights_kb == pytest.approx(prof.total_params / 1024.0, rel=1e-4)
        assert prof.fp32_weights_kb == pytest.approx(prof.total_params * 4.0 / 1024.0, rel=1e-4)
        assert prof.analytical_peak_act_int8_kb > 0.0
        assert prof.analytical_peak_act_fp32_kb == pytest.approx(
            prof.analytical_peak_act_int8_kb * 4.0, rel=1e-4
        )
        assert "not a physical stm32h723 measurement" in prof.estimate_note.lower()


@pytest.mark.parametrize("model_name", list(MODEL_REGISTRY.keys()))
def test_exported_onnx_validity_and_int8_compression(model_name: str) -> None:
    """Verify FP32, PTQ-INT8, and QAT-INT8 ONNX models are valid, QDQ-quantized, and smaller."""
    slug = MODEL_SLUG[model_name]
    fp32_path = EXPORT_DIR / f"{slug}_fp32.onnx"
    ptq_path = EXPORT_DIR / f"{slug}_int8_qdq.onnx"
    qat_fp32_path = EXPORT_DIR / f"{slug}_qat_fp32.onnx"
    qat_int8_path = EXPORT_DIR / f"{slug}_qat_int8_qdq.onnx"

    for p in (fp32_path, ptq_path, qat_fp32_path, qat_int8_path):
        assert p.is_file(), f"Missing exported ONNX artifact: {p}"
        onnx.checker.check_model(str(p))

    # FP32 graphs must have zero BatchNormalization ops
    fp32_ops = {n.op_type for n in onnx.load(str(fp32_path)).graph.node}
    assert "BatchNormalization" not in fp32_ops

    # INT8 graphs must contain QDQ ops and be strictly smaller than FP32 on disk
    fp32_bytes = fp32_path.stat().st_size
    for q_path in (ptq_path, qat_int8_path):
        q_ops = {n.op_type for n in onnx.load(str(q_path)).graph.node}
        assert "QuantizeLinear" in q_ops and "DequantizeLinear" in q_ops
        assert q_path.stat().st_size < fp32_bytes, (
            f"Expected {q_path.name} ({q_path.stat().st_size} B) < "
            f"{fp32_path.name} ({fp32_bytes} B)"
        )

    # Live ONNX Runtime inference sanity check on static [1, 9, 128]
    sample = np.zeros((1, 9, 128), dtype=np.float32)
    for p in (fp32_path, ptq_path, qat_int8_path):
        sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        out = sess.run(None, {"imu_window": sample})[0]
        assert out.shape == (1, 6)
        assert np.all(np.isfinite(out))


def test_pytorch_vs_onnx_numerical_equivalence_and_accuracy() -> None:
    """Verify recorded PyTorch-vs-ONNX parity (<1e-4) and strong unseen-subject UCI HAR metrics."""
    json_path = RESULTS_DIR / "quantization_benchmark.json"
    csv_path = RESULTS_DIR / "quantization_benchmark.csv"
    assert json_path.is_file() and csv_path.is_file()

    with open(json_path, "r", encoding="utf-8") as f:
        report = json.load(f)

    assert len(report["benchmark_table"]) == 9
    assert report["dataset"]["train_windows"] == 7352
    assert report["dataset"]["test_windows"] == 2947
    assert len(set(report["dataset"]["train_subjects"]) & set(report["dataset"]["test_subjects"])) == 0

    for model_name in MODEL_REGISTRY:
        parity = report["model_details"][model_name]["pytorch_vs_onnx_fp32_parity"]
        assert parity["max_abs_err"] < 1e-4, f"{model_name} PT-vs-ONNX max_abs_err too large"
        assert parity["mean_cosine_sim"] > 0.99999
        assert parity["argmax_agreement_pct"] == 100.0

    for row in report["benchmark_table"]:
        assert row["test_accuracy_pct"] > 85.0, f"Unexpectedly low accuracy for {row}"
        assert row["test_macro_f1_pct"] > 85.0
        assert row["host_ort_mean_ms"] > 0.0
        assert row["macs"] > 0


def test_zero_fabricated_stm32_hardware_numbers() -> None:
    """CRITICAL INTEGRITY CHECK: Ensure ZERO fabricated STM32H723 hardware measurements exist."""
    hw_csv = RESULTS_DIR / "STM32H723_HARDWARE_BENCHMARK_TEMPLATE.csv"
    assert hw_csv.is_file(), "Missing STM32H723_HARDWARE_BENCHMARK_TEMPLATE.csv"

    hw_cols = [
        "Cycles_DWT_CYCCNT",
        "Board_Latency_ms",
        "STEdgeAI_Measured_Flash_KB",
        "STEdgeAI_Measured_RAM_KB",
        "OnTarget_Top1_Match_10Vec",
        "Hardware_Run_Status",
    ]
    with open(hw_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 9, f"Expected 9 rows in hardware template CSV, got {len(rows)}"
    for row in rows:
        for col in hw_cols:
            assert row[col] == PENDING_HW_TOKEN, (
                f"Fabricated or non-pending value found in {col} for "
                f"{row['Model']} {row['Quantization']}: {row[col]!r}"
            )

    # Also verify main benchmark CSV/JSON hardware columns are strictly pending
    with open(RESULTS_DIR / "quantization_benchmark.csv", "r", encoding="utf-8") as f:
        main_rows = list(csv.DictReader(f))
    assert len(main_rows) == 9
    for row in main_rows:
        assert row["stm32h723_board_latency_ms"] == PENDING_HW_TOKEN
        assert row["stm32h723_measured_flash_kb"] == PENDING_HW_TOKEN
        assert row["stm32h723_measured_ram_kb"] == PENDING_HW_TOKEN


def test_stm32_deploy_artifacts_and_figures() -> None:
    """Verify generated C headers, Cortex-M7 DWT harness, STEdgeAI script dry-run, and figures."""
    norm_h = STM32_DIR / "inc" / "norm_stats.h"
    vec_h = STM32_DIR / "inc" / "sample_test_vectors.h"
    harness_c = STM32_DIR / "src" / "stm32h723_bench_harness.c"
    stedgeai_sh = STM32_DIR / "run_stedgeai.sh"

    assert norm_h.is_file() and "IMU_CHANNEL_MEAN" in norm_h.read_text(encoding="utf-8")
    assert vec_h.is_file() and "BENCH_NUM_TEST_VECTORS  10U" in vec_h.read_text(encoding="utf-8")

    harness_txt = harness_c.read_text(encoding="utf-8")
    assert "CoreDebug->DEMCR" in harness_txt
    assert "DWT->CYCCNT" in harness_txt
    assert "ai_network_run" in harness_txt

    res = subprocess.run(
        ["bash", str(stedgeai_sh), "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"run_stedgeai.sh --dry-run failed: {res.stderr}"
    assert "stedgeai analyze" in res.stdout and "stedgeai generate" in res.stdout

    for fig_name in ("pareto_footprint_vs_accuracy.png", "quantization_error_and_cm.png"):
        fig_path = FIGURES_DIR / fig_name
        assert fig_path.is_file() and fig_path.stat().st_size > 20_000
