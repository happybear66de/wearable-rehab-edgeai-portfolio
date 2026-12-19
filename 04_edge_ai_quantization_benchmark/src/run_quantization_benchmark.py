"""End-to-End Wearable IMU Edge AI Quantization & Cortex-M7 Profiling Benchmark.

Trains 3 STEdgeAI/CMSIS-NN friendly compact architectures on the real 30-subject
UCI HAR dataset (official 21 train / 9 unseen test subjects), folds BatchNorm into
Conv1d, exports opset-17 FP32 ONNX models, verifies PyTorch-vs-ONNX equivalence,
runs Static INT8 PTQ (QDQ, 256 stratified real training windows) and Simulated INT8
QAT fine-tuning + Static INT8 QDQ export, computes exact analytical Cortex-M7
MACs/SRAM profiles, benchmarks host ARM64 ONNX Runtime latency, exports real C
test vectors for STM32H723 hardware benchmarking, and generates publication figures.

INTEGRITY POLICY:
- Every PC/PyTorch/ONNX metric is 100% measured from real execution.
- All STM32H723 physical board columns are explicitly filled with
  'PENDING_STM32H723_HARDWARE_RUN' — zero fabricated MCU hardware numbers.
"""

from __future__ import annotations

import csv
import json
import os
import platform
import random
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    quant_pre_process,
    quantize_static,
)
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset

from src.edge_models import MODEL_REGISTRY, MODEL_SLUG, fuse_model_bn
from src.m7_profiler import ModelProfile, profile_model_m7
from src.qat_utils import strip_fake_quant, wrap_model_for_qat
from src.uci_har_loader import (
    CLASS_NAMES,
    UCIHARDataset,
    get_stratified_calibration_subset,
    load_uci_har,
    save_norm_stats,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPORT_DIR = PROJECT_ROOT / "exported_models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
STM32_INC_DIR = PROJECT_ROOT / "stm32_deploy" / "inc"

PENDING_HW_TOKEN = "PENDING_STM32H723_HARDWARE_RUN"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def augment_imu_batch(x: torch.Tensor) -> torch.Tensor:
    """Physics-safe wearable IMU training augmentation (noise, gain jitter, small shift)."""
    # Small additive sensor white noise (2% of channel std)
    x = x + 0.02 * torch.randn_like(x)
    # Per-sample, per-channel gain jitter [0.95, 1.05]
    scale = 1.0 + (torch.rand(x.size(0), x.size(1), 1, device=x.device) - 0.5) * 0.10
    x = x * scale
    # Small temporal circular shift +/- 4 samples (+/- 80 ms @ 50 Hz)
    shift = int(torch.randint(-4, 5, (1,)).item())
    if shift != 0:
        x = torch.roll(x, shifts=shift, dims=-1)
    return x


def train_fp32_model(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    device: torch.device,
    epochs: int = 45,
    batch_size: int = 128,
    lr: float = 2.5e-3,
    weight_decay: float = 1e-3,
    seed: int = 42,
) -> Dict[str, float]:
    """Train FP32 model strictly on the 21 training subjects (zero test peeking)."""
    set_seed(seed)
    model.to(device)
    ds = TensorDataset(
        torch.from_numpy(x_train),
        torch.from_numpy(y_train),
    )
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen, drop_last=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    t0 = time.perf_counter()
    final_loss = 0.0
    final_train_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            xb = augment_imu_batch(xb)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            running_loss += float(loss.item()) * xb.size(0)
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            total += int(xb.size(0))

        scheduler.step()
        final_loss = running_loss / total
        final_train_acc = 100.0 * correct / total

    train_time_s = time.perf_counter() - t0
    model.cpu().eval()
    return {
        "epochs": epochs,
        "final_train_loss": round(final_loss, 5),
        "final_train_acc_pct": round(final_train_acc, 2),
        "train_time_s": round(train_time_s, 2),
    }


def finetune_qat_model(
    fused_fp32_model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    device: torch.device,
    epochs: int = 18,
    batch_size: int = 128,
    lr: float = 2.5e-4,
    weight_decay: float = 1e-4,
    seed: int = 142,
) -> Tuple[nn.Module, Dict[str, float]]:
    """Fine-tune BN-folded model with STE INT8 fake-quantization, then strip wrappers."""
    set_seed(seed)
    qat_model = wrap_model_for_qat(fused_fp32_model).to(device)

    ds = TensorDataset(
        torch.from_numpy(x_train),
        torch.from_numpy(y_train),
    )
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen, drop_last=False)

    # 1 epoch forward-only observer warm-up so activation EMA ranges stabilize cleanly
    qat_model.train()
    with torch.no_grad():
        for xb, _ in loader:
            _ = qat_model(xb.to(device))

    optimizer = torch.optim.AdamW(qat_model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.03)

    t0 = time.perf_counter()
    final_loss = 0.0
    final_train_acc = 0.0
    for _ in range(epochs):
        qat_model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            xb = augment_imu_batch(xb)

            optimizer.zero_grad(set_to_none=True)
            logits = qat_model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(qat_model.parameters(), max_norm=1.5)
            optimizer.step()

            running_loss += float(loss.item()) * xb.size(0)
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            total += int(xb.size(0))

        scheduler.step()
        final_loss = running_loss / total
        final_train_acc = 100.0 * correct / total

    qat_time_s = time.perf_counter() - t0
    clean_model = strip_fake_quant(qat_model)
    return clean_model, {
        "qat_epochs": epochs,
        "final_qat_train_loss": round(final_loss, 5),
        "final_qat_train_acc_pct": round(final_train_acc, 2),
        "qat_time_s": round(qat_time_s, 2),
    }


def export_fp32_onnx(fused_model: nn.Module, out_path: Path) -> None:
    """Export BN-fused model to static [1, 9, 128] opset-17 FP32 ONNX for STEdgeAI."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fused_model.cpu().eval()
    dummy = torch.zeros(1, 9, 128, dtype=torch.float32)
    torch.onnx.export(
        fused_model,
        dummy,
        str(out_path),
        opset_version=17,
        do_constant_folding=True,
        input_names=["imu_window"],
        output_names=["logits"],
        dynamo=False,
    )
    onnx.checker.check_model(str(out_path))
    # Verify zero unfused BatchNormalization nodes remain
    m = onnx.load(str(out_path))
    ops = {node.op_type for node in m.graph.node}
    assert "BatchNormalization" not in ops, f"Unfused BatchNormalization found in {out_path}"


class IMUCalibrationReader(CalibrationDataReader):
    """CalibrationDataReader feeding single [1, 9, 128] stratified training windows."""

    def __init__(self, cal_x: np.ndarray, input_name: str = "imu_window") -> None:
        self._data = [{input_name: cal_x[i : i + 1].astype(np.float32)} for i in range(len(cal_x))]
        self._iter = iter(self._data)

    def get_next(self) -> Dict[str, np.ndarray] | None:
        return next(self._iter, None)

    def rewind(self) -> None:
        self._iter = iter(self._data)


def quantize_onnx_static_int8(
    fp32_onnx_path: Path,
    int8_onnx_path: Path,
    cal_x: np.ndarray,
) -> None:
    """Run Static INT8 QDQ quantization calibrated strictly on stratified training windows."""
    int8_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        prep_path = Path(td) / "preprocessed.onnx"
        quant_pre_process(str(fp32_onnx_path), str(prep_path))
        reader = IMUCalibrationReader(cal_x, input_name="imu_window")
        quantize_static(
            model_input=str(prep_path),
            model_output=str(int8_onnx_path),
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            weight_type=QuantType.QInt8,
            activation_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.MinMax,
            extra_options={
                "WeightSymmetric": True,
                "ActivationSymmetric": False,
            },
        )
    onnx.checker.check_model(str(int8_onnx_path))


def _make_ort_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def run_ort_inference(onnx_path: Path, x: np.ndarray) -> np.ndarray:
    """Run single-window [1, 9, 128] inference across all N test windows."""
    sess = _make_ort_session(onnx_path)
    inp_name = sess.get_inputs()[0].name
    outputs = np.empty((len(x), len(CLASS_NAMES)), dtype=np.float32)
    for i in range(len(x)):
        outputs[i] = sess.run(None, {inp_name: x[i : i + 1]})[0][0]
    return outputs


def benchmark_ort_latency_ms(
    onnx_path: Path,
    sample: np.ndarray,
    warmup: int = 100,
    runs: int = 1000,
) -> Dict[str, float]:
    """Measure single-threaded host ARM64 ONNX Runtime latency (ms/window) over 1,000 runs."""
    sess = _make_ort_session(onnx_path)
    inp_name = sess.get_inputs()[0].name
    feed = {inp_name: sample[:1].astype(np.float32)}

    for _ in range(warmup):
        sess.run(None, feed)

    times_ms = np.empty(runs, dtype=np.float64)
    for i in range(runs):
        t0 = time.perf_counter()
        sess.run(None, feed)
        times_ms[i] = (time.perf_counter() - t0) * 1000.0

    return {
        "mean_ms": round(float(times_ms.mean()), 5),
        "median_ms": round(float(np.median(times_ms)), 5),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 5),
        "runs": runs,
    }


def compute_logit_parity(ref_logits: np.ndarray, test_logits: np.ndarray) -> Dict[str, float]:
    """Compute max/mean absolute error, cosine similarity, and argmax agreement."""
    diff = np.abs(ref_logits - test_logits)
    max_err = float(diff.max())
    mean_err = float(diff.mean())
    num = np.sum(ref_logits * test_logits, axis=1)
    denom = np.linalg.norm(ref_logits, axis=1) * np.linalg.norm(test_logits, axis=1)
    cos_sim = float(np.mean(num / np.maximum(denom, 1e-12)))
    argmax_agree = float(
        100.0 * np.mean(np.argmax(ref_logits, axis=1) == np.argmax(test_logits, axis=1))
    )
    return {
        "max_abs_err": max_err,
        "mean_abs_err": mean_err,
        "mean_cosine_sim": cos_sim,
        "argmax_agreement_pct": round(argmax_agree, 4),
    }


def evaluate_predictions(y_true: np.ndarray, logits: np.ndarray) -> Dict[str, float]:
    preds = np.argmax(logits, axis=1)
    acc = 100.0 * float(accuracy_score(y_true, preds))
    mf1 = 100.0 * float(f1_score(y_true, preds, average="macro"))
    return {
        "test_accuracy_pct": round(acc, 4),
        "test_macro_f1_pct": round(mf1, 4),
    }


def export_stm32_test_vectors_header(
    dataset: UCIHARDataset,
    ref_model_name: str,
    ref_int8_logits: np.ndarray,
    out_header: Path,
    num_vectors: int = 10,
) -> List[int]:
    """Export 10 real class-balanced UCI HAR test windows + reference INT8 logits to C header."""
    out_header.parent.mkdir(parents=True, exist_ok=True)
    # Pick 10 real unseen test windows covering all 6 classes (first 4 classes get 2, last 2 get 1)
    selected_indices: List[int] = []
    counts = [2, 2, 2, 2, 1, 1]
    preds = np.argmax(ref_int8_logits, axis=1)
    for cls, k in enumerate(counts):
        # Prefer correctly predicted real windows first so MCU sanity test validates clear cases
        cls_correct = np.where((dataset.y_test == cls) & (preds == cls))[0]
        cls_all = np.where(dataset.y_test == cls)[0]
        pool = cls_correct if len(cls_correct) >= k else cls_all
        # Evenly spread across the class pool
        picks = [int(pool[int(round(i * (len(pool) - 1) / max(k - 1, 1)))]) for i in range(k)]
        selected_indices.extend(picks)

    assert len(selected_indices) == num_vectors

    blocks: List[str] = []
    for vec_i, idx in enumerate(selected_indices):
        flat = dataset.x_test[idx].reshape(-1)  # channel-first [9][128] = 1152 floats
        lines = []
        for start in range(0, len(flat), 8):
            chunk = ", ".join(f"{float(v):.6f}f" for v in flat[start : start + 8])
            lines.append(f"        {chunk}")
        arr_body = ",\n".join(lines)
        blocks.append(
            f"    /* Vector {vec_i}: UCI HAR test[{idx}] | subject={int(dataset.subj_test[idx])} | "
            f"label={int(dataset.y_test[idx])} ({CLASS_NAMES[int(dataset.y_test[idx])]}) */\n"
            f"    {{\n{arr_body}\n    }}"
        )

    labels_str = ", ".join(str(int(dataset.y_test[idx])) for idx in selected_indices)
    ref_preds_str = ", ".join(str(int(preds[idx])) for idx in selected_indices)
    indices_str = ", ".join(str(idx) for idx in selected_indices)
    logits_blocks = []
    for idx in selected_indices:
        row = ", ".join(f"{float(v):.5f}f" for v in ref_int8_logits[idx])
        logits_blocks.append(f"    {{{row}}}")

    logits_body = ",\n".join(logits_blocks)
    inputs_body = ",\n".join(blocks)

    header = f"""/* Auto-generated by src/run_quantization_benchmark.py — DO NOT EDIT MANUALLY.
 * 10 real unseen UCI HAR test windows (standardized channel-first [9][128] float32)
 * covering all 6 locomotion classes for STM32H723 on-target verification.
 * Host ONNX Runtime INT8 reference model: {ref_model_name}
 */

#ifndef EDGE_AI_SAMPLE_TEST_VECTORS_H
#define EDGE_AI_SAMPLE_TEST_VECTORS_H

#include <stdint.h>
#include "norm_stats.h"

#define BENCH_NUM_TEST_VECTORS  {num_vectors}U

static const uint16_t BENCH_UCI_TEST_INDICES[BENCH_NUM_TEST_VECTORS] = {{
    {indices_str}
}};

static const uint8_t BENCH_TRUE_LABELS[BENCH_NUM_TEST_VECTORS] = {{
    {labels_str}
}};

static const uint8_t BENCH_REF_ONNX_INT8_PREDS[BENCH_NUM_TEST_VECTORS] = {{
    {ref_preds_str}
}};

static const float BENCH_REF_ONNX_INT8_LOGITS[BENCH_NUM_TEST_VECTORS][IMU_NUM_CLASSES] = {{
{logits_body}
}};

static const float BENCH_TEST_INPUTS[BENCH_NUM_TEST_VECTORS][IMU_INPUT_ELEMS] = {{
{inputs_body}
}};

#endif /* EDGE_AI_SAMPLE_TEST_VECTORS_H */
"""
    with open(out_header, "w", encoding="utf-8") as f:
        f.write(header)

    return selected_indices


def write_stm32_hardware_template_csv(
    benchmark_rows: List[Dict[str, Any]],
    out_csv: Path,
) -> None:
    """Create STM32H723 hardware benchmark template with ZERO fabricated board numbers."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "Model",
        "Quantization",
        "ONNX_Artifact",
        "Params",
        "Analytical_Weights_KB",
        "Analytical_MACs",
        "Analytical_Peak_Act_KB_LowerBound",
        "Host_Test_Accuracy_Pct",
        "Host_Test_MacroF1_Pct",
        "Target_MCU",
        "SYSCLK_MHz",
        "Cycles_DWT_CYCCNT",
        "Board_Latency_ms",
        "STEdgeAI_Measured_Flash_KB",
        "STEdgeAI_Measured_RAM_KB",
        "OnTarget_Top1_Match_10Vec",
        "Hardware_Run_Status",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in benchmark_rows:
            writer.writerow(
                {
                    "Model": row["model"],
                    "Quantization": row["variant"],
                    "ONNX_Artifact": row["onnx_file"],
                    "Params": row["params"],
                    "Analytical_Weights_KB": row["weights_kb_analytical"],
                    "Analytical_MACs": row["macs"],
                    "Analytical_Peak_Act_KB_LowerBound": row["peak_act_kb_analytical"],
                    "Host_Test_Accuracy_Pct": row["test_accuracy_pct"],
                    "Host_Test_MacroF1_Pct": row["test_macro_f1_pct"],
                    "Target_MCU": "STM32H723ZG (Cortex-M7, 1024KB Flash / 564KB SRAM)",
                    "SYSCLK_MHz": 550,
                    "Cycles_DWT_CYCCNT": PENDING_HW_TOKEN,
                    "Board_Latency_ms": PENDING_HW_TOKEN,
                    "STEdgeAI_Measured_Flash_KB": PENDING_HW_TOKEN,
                    "STEdgeAI_Measured_RAM_KB": PENDING_HW_TOKEN,
                    "OnTarget_Top1_Match_10Vec": PENDING_HW_TOKEN,
                    "Hardware_Run_Status": PENDING_HW_TOKEN,
                }
            )


def plot_pareto_figure(
    benchmark_rows: List[Dict[str, Any]],
    out_path: Path,
) -> None:
    """Publication-grade 2-panel Pareto frontier: Weight KB & MACs vs Accuracy/Macro-F1."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300)

    model_colors = {
        "UltraTiny1DCNN": "#1b7837",
        "DepthwiseSepTCN": "#2166ac",
        "CompactRes1DCNN": "#b2182b",
    }
    variant_markers = {
        "FP32": ("o", 100, 1.0, "FP32 (ONNX)"),
        "PTQ-INT8": ("s", 105, 0.92, "PTQ-INT8 (QDQ)"),
        "QAT-INT8": ("D", 110, 0.95, "QAT-INT8 (STE + QDQ)"),
    }

    # Panel A: Analytical Weight Footprint (KB) vs Unseen-Subject Test Accuracy (%)
    for m_name in MODEL_REGISTRY:
        m_rows = [r for r in benchmark_rows if r["model"] == m_name]
        color = model_colors[m_name]
        fp32_r = next(r for r in m_rows if r["variant"] == "FP32")
        ptq_r = next(r for r in m_rows if r["variant"] == "PTQ-INT8")
        qat_r = next(r for r in m_rows if r["variant"] == "QAT-INT8")

        # Draw arrow showing 4x weight compression from FP32 -> INT8
        ax1.annotate(
            "",
            xy=(ptq_r["weights_kb_analytical"], ptq_r["test_accuracy_pct"]),
            xytext=(fp32_r["weights_kb_analytical"], fp32_r["test_accuracy_pct"]),
            arrowprops=dict(arrowstyle="->", color=color, lw=1.3, alpha=0.55, ls="--"),
        )
        for r in (fp32_r, ptq_r, qat_r):
            mk, sz, alpha, _ = variant_markers[r["variant"]]
            ax1.scatter(
                r["weights_kb_analytical"],
                r["test_accuracy_pct"],
                c=color,
                marker=mk,
                s=sz,
                alpha=alpha,
                edgecolors="white",
                linewidths=1.0,
                zorder=5,
            )

        # Label model near its INT8 cluster
        best_int8 = qat_r if qat_r["test_accuracy_pct"] >= ptq_r["test_accuracy_pct"] else ptq_r
        y_off = 0.35 if m_name != "UltraTiny1DCNN" else -0.65
        ax1.annotate(
            f"{m_name}\n({best_int8['weights_kb_analytical']:.1f} KB INT8 | {best_int8['test_accuracy_pct']:.2f}%)",
            xy=(best_int8["weights_kb_analytical"], best_int8["test_accuracy_pct"]),
            xytext=(best_int8["weights_kb_analytical"] * 1.15, best_int8["test_accuracy_pct"] + y_off),
            fontsize=8.8,
            fontweight="bold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=color, alpha=0.85, lw=0.8),
        )

    ax1.set_xscale("log")
    ax1.set_xlabel("Analytical Weight Footprint (KB, log scale — 4× FP32→INT8)", fontweight="bold")
    ax1.set_ylabel("Unseen-Subject Test Accuracy (%)", fontweight="bold")
    ax1.set_title("(a) Memory Footprint vs Accuracy (9 Unseen Subjects)", fontweight="bold", pad=10)

    # Panel B: Analytical MACs (Millions) vs Test Macro-F1 (%)
    for m_name in MODEL_REGISTRY:
        m_rows = [r for r in benchmark_rows if r["model"] == m_name]
        color = model_colors[m_name]
        for r in m_rows:
            mk, sz, alpha, _ = variant_markers[r["variant"]]
            # Small horizontal jitter so FP32/PTQ/QAT at identical MACs are clearly distinguishable
            jitter = {"FP32": -0.025, "PTQ-INT8": 0.0, "QAT-INT8": 0.025}[r["variant"]]
            x_val = r["macs_millions"] * (1.0 + jitter)
            ax2.scatter(
                x_val,
                r["test_macro_f1_pct"],
                c=color,
                marker=mk,
                s=sz,
                alpha=alpha,
                edgecolors="white",
                linewidths=1.0,
                zorder=5,
            )
        qat_r = next(r for r in m_rows if r["variant"] == "QAT-INT8")
        ptq_r = next(r for r in m_rows if r["variant"] == "PTQ-INT8")
        top_r = qat_r if qat_r["test_macro_f1_pct"] >= ptq_r["test_macro_f1_pct"] else ptq_r
        if m_name == "UltraTiny1DCNN":
            xy_off, ha_align = (10, -34), "left"
        elif m_name == "CompactRes1DCNN":
            xy_off, ha_align = (-8, 16), "right"
        else:
            xy_off, ha_align = (0, 16), "center"
        ax2.annotate(
            f"{m_name}\n{top_r['macs_millions']:.2f}M MACs | {top_r['peak_act_kb_analytical']:.1f} KB act*",
            xy=(top_r["macs_millions"], top_r["test_macro_f1_pct"]),
            xytext=xy_off,
            textcoords="offset points",
            ha=ha_align,
            fontsize=8.6,
            fontweight="bold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=color, alpha=0.85, lw=0.8),
        )

    ax2.set_xlabel("Analytical Compute Complexity (Million MACs / window)", fontweight="bold")
    ax2.set_ylabel("Unseen-Subject Test Macro-F1 (%)", fontweight="bold")
    ax2.set_title("(b) Compute Budget vs Macro-F1 (Analytical Profile)", fontweight="bold", pad=10)
    ax2.set_xlim(0.0, 2.15)

    # Pad y-axes cleanly so annotations never clip
    all_acc = [r["test_accuracy_pct"] for r in benchmark_rows]
    all_f1 = [r["test_macro_f1_pct"] for r in benchmark_rows]
    ax1.set_ylim(min(all_acc) - 1.5, min(100.0, max(all_acc) + 1.8))
    ax2.set_ylim(min(all_f1) - 1.8, min(100.0, max(all_f1) + 2.0))

    # Shared legend for precision markers
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker=mk,
            color="none",
            markerfacecolor="#444444",
            markeredgecolor="white",
            markersize=9,
            label=lbl,
        )
        for mk, _, _, lbl in variant_markers.values()
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        bbox_to_anchor=(0.5, 0.99),
    )

    fig.text(
        0.5,
        0.01,
        "*Analytical lower-bound peak activation buffer (INT8) before STEdgeAI graph memory planning. "
        "UCI HAR official split: 21 train subjects (7,352 windows) -> 9 unseen test subjects (2,947 windows).",
        ha="center",
        fontsize=8.5,
        color="#555555",
        style="italic",
    )

    plt.tight_layout(rect=[0.0, 0.04, 1.0, 0.92])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_error_and_cm_figure(
    logit_errors_ptq: Dict[str, np.ndarray],
    logit_errors_qat: Dict[str, np.ndarray],
    best_model_label: str,
    best_cm: np.ndarray,
    best_acc: float,
    out_path: Path,
) -> None:
    """Publication-grade 2-panel diagnostic: FP32-vs-INT8 logit error + best INT8 confusion matrix."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.0,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5), dpi=300)

    # Panel A: Histogram of absolute logit quantization error |z_FP32 - z_INT8|
    # Plot PTQ vs QAT for the best architecture (and summarize all 3)
    best_base_model = best_model_label.split(" ")[0]
    err_ptq = logit_errors_ptq[best_base_model]
    err_qat = logit_errors_qat[best_base_model]
    clip_hi = float(np.percentile(np.concatenate([err_ptq, err_qat]), 99.5))
    bins = np.linspace(0.0, max(clip_hi, 0.05), 45)

    ax1.hist(
        err_ptq,
        bins=bins,
        alpha=0.58,
        color="#d95f02",
        density=True,
        label=(
            f"{best_base_model} PTQ-INT8 "
            f"(mean={err_ptq.mean():.4f}, p99={np.percentile(err_ptq, 99):.4f})"
        ),
    )
    ax1.hist(
        err_qat,
        bins=bins,
        alpha=0.58,
        color="#1b9e77",
        density=True,
        label=(
            f"{best_base_model} QAT-INT8 "
            f"(mean={err_qat.mean():.4f}, p99={np.percentile(err_qat, 99):.4f})"
        ),
    )
    ax1.axvline(err_ptq.mean(), color="#a63603", ls="--", lw=1.6)
    ax1.axvline(err_qat.mean(), color="#006d2c", ls="--", lw=1.6)

    # Inset summary box for all 3 models
    summary_lines = ["Mean |Δlogit| (PTQ / QAT):"]
    for m_name in MODEL_REGISTRY:
        summary_lines.append(
            f"  {m_name}: {logit_errors_ptq[m_name].mean():.4f} / {logit_errors_qat[m_name].mean():.4f}"
        )
    ax1.text(
        0.97,
        0.68,
        "\n".join(summary_lines),
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=8.4,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", fc="#f8f9fa", ec="#bbbbbb", alpha=0.92),
    )

    ax1.set_xlabel("Absolute Logit Quantization Error |z_FP32 − z_INT8|", fontweight="bold")
    ax1.set_ylabel("Probability Density", fontweight="bold")
    ax1.set_title("(a) FP32 vs INT8 Logit Quantization Error (2,947 × 6 Logits)", fontweight="bold", pad=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(alpha=0.25, linestyle="--")
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel B: Row-normalized 6x6 confusion matrix of the best INT8 model
    cm_norm = best_cm.astype(np.float64) / np.maximum(best_cm.sum(axis=1, keepdims=True), 1)
    im = ax2.imshow(cm_norm * 100.0, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
    short_labels = ["Walk", "Walk Up", "Walk Down", "Sitting", "Standing", "Laying"]
    ax2.set_xticks(np.arange(len(short_labels)))
    ax2.set_yticks(np.arange(len(short_labels)))
    ax2.set_xticklabels(short_labels, rotation=28, ha="right", fontsize=9.2)
    ax2.set_yticklabels(short_labels, fontsize=9.2)

    for i in range(best_cm.shape[0]):
        for j in range(best_cm.shape[1]):
            pct = cm_norm[i, j] * 100.0
            cnt = int(best_cm[i, j])
            txt_color = "white" if pct > 55.0 else "#1a1a1a"
            ax2.text(
                j,
                i,
                f"{pct:.1f}%\n({cnt})",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=8.0,
                fontweight="bold" if i == j else "normal",
            )

    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Row Recall (%)", fontsize=9.2)
    ax2.set_xlabel("Predicted Activity (INT8 ONNX Runtime)", fontweight="bold")
    ax2.set_ylabel("True Activity (Unseen Subjects)", fontweight="bold")
    ax2.set_title(
        f"(b) Best INT8 Confusion Matrix: {best_model_label} ({best_acc:.2f}%)",
        fontweight="bold",
        pad=10,
    )

    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    set_seed(42)
    device = get_device()
    print(f"[EdgeAI Benchmark] Device={device} | Host={platform.platform()} ({platform.machine()})")
    print(
        f"[EdgeAI Benchmark] PyTorch={torch.__version__} | ONNX={onnx.__version__} | "
        f"ONNXRuntime={ort.__version__}"
    )

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    STM32_INC_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load real UCI HAR dataset & export train-only normalization stats
    dataset = load_uci_har()
    norm_payload = save_norm_stats(
        dataset,
        json_path=RESULTS_DIR / "norm_stats.json",
        c_header_path=STM32_INC_DIR / "norm_stats.h",
    )
    cal_x = get_stratified_calibration_subset(
        dataset.x_train, dataset.y_train, num_samples=256, seed=42
    )
    print(
        f"[UCI HAR] Train={dataset.x_train.shape} (21 subjects) | "
        f"Test={dataset.x_test.shape} (9 unseen subjects) | Calib={cal_x.shape}"
    )

    benchmark_rows: List[Dict[str, Any]] = []
    model_details: Dict[str, Any] = {}
    logit_errors_ptq: Dict[str, np.ndarray] = {}
    logit_errors_qat: Dict[str, np.ndarray] = {}
    int8_logits_by_tag: Dict[str, np.ndarray] = {}

    for idx, (model_name, ctor) in enumerate(MODEL_REGISTRY.items()):
        slug = MODEL_SLUG[model_name]
        print(f"\n{'=' * 78}")
        print(f"[{idx + 1}/3] Training & Quantizing {model_name} ({slug})")
        print(f"{'=' * 78}")

        # Train FP32 model on real UCI HAR training set
        model = ctor(in_channels=9, num_classes=6)
        train_stats = train_fp32_model(
            model,
            dataset.x_train,
            dataset.y_train,
            device=device,
            epochs=45,
            batch_size=128,
            lr=2.5e-3,
            weight_decay=1e-3,
            seed=42 + idx * 10,
        )

        # Fuse BatchNorm into Conv1d and verify mathematical equivalence
        model.cpu().eval()
        fused_fp32 = fuse_model_bn(model)
        with torch.no_grad():
            x_test_tensor = torch.from_numpy(dataset.x_test)
            pt_unfused_logits = model(x_test_tensor).numpy()
            pt_fused_logits = fused_fp32(x_test_tensor).numpy()
        bn_fuse_err = float(np.max(np.abs(pt_unfused_logits - pt_fused_logits)))
        assert bn_fuse_err < 1e-4, f"BN fusion mismatch too large: {bn_fuse_err}"

        # Analytical Cortex-M7 profiling on BN-fused model
        m7_profile: ModelProfile = profile_model_m7(fused_fp32, model_name, input_shape=(1, 9, 128))

        # Export FP32 ONNX & verify PyTorch vs ONNX numerical parity
        fp32_onnx_path = EXPORT_DIR / f"{slug}_fp32.onnx"
        export_fp32_onnx(fused_fp32, fp32_onnx_path)
        ort_fp32_logits = run_ort_inference(fp32_onnx_path, dataset.x_test)
        pt_vs_ort_parity = compute_logit_parity(pt_fused_logits, ort_fp32_logits)
        assert pt_vs_ort_parity["max_abs_err"] < 1e-4, (
            f"PyTorch vs ONNX FP32 mismatch: {pt_vs_ort_parity}"
        )

        fp32_metrics = evaluate_predictions(dataset.y_test, ort_fp32_logits)
        fp32_lat = benchmark_ort_latency_ms(fp32_onnx_path, dataset.x_test)
        fp32_file_kb = round(fp32_onnx_path.stat().st_size / 1024.0, 2)

        print(
            f"  [FP32]     Acc={fp32_metrics['test_accuracy_pct']:.2f}% | "
            f"Macro-F1={fp32_metrics['test_macro_f1_pct']:.2f}% | "
            f"ONNX={fp32_file_kb:.2f} KB | PT-vs-ORT max_err={pt_vs_ort_parity['max_abs_err']:.2e} | "
            f"Host ORT={fp32_lat['mean_ms']:.4f} ms"
        )

        # Static INT8 PTQ (QDQ, 256 stratified real training windows)
        ptq_onnx_path = EXPORT_DIR / f"{slug}_int8_qdq.onnx"
        quantize_onnx_static_int8(fp32_onnx_path, ptq_onnx_path, cal_x)
        ort_ptq_logits = run_ort_inference(ptq_onnx_path, dataset.x_test)
        ptq_metrics = evaluate_predictions(dataset.y_test, ort_ptq_logits)
        ptq_parity = compute_logit_parity(ort_fp32_logits, ort_ptq_logits)
        ptq_lat = benchmark_ort_latency_ms(ptq_onnx_path, dataset.x_test)
        ptq_file_kb = round(ptq_onnx_path.stat().st_size / 1024.0, 2)
        ptq_delta_acc = round(
            ptq_metrics["test_accuracy_pct"] - fp32_metrics["test_accuracy_pct"], 4
        )
        ptq_delta_f1 = round(
            ptq_metrics["test_macro_f1_pct"] - fp32_metrics["test_macro_f1_pct"], 4
        )
        logit_errors_ptq[model_name] = np.abs(ort_fp32_logits - ort_ptq_logits).reshape(-1)
        int8_logits_by_tag[f"{model_name} PTQ-INT8"] = ort_ptq_logits

        print(
            f"  [PTQ-INT8] Acc={ptq_metrics['test_accuracy_pct']:.2f}% (Δ={ptq_delta_acc:+.2f}%) | "
            f"Macro-F1={ptq_metrics['test_macro_f1_pct']:.2f}% | "
            f"ONNX={ptq_file_kb:.2f} KB | mean|Δz|={ptq_parity['mean_abs_err']:.4f} | "
            f"Host ORT={ptq_lat['mean_ms']:.4f} ms"
        )

        # Simulated INT8 QAT fine-tuning -> FP32 ONNX -> Static INT8 QDQ
        qat_clean_model, qat_train_stats = finetune_qat_model(
            fused_fp32,
            dataset.x_train,
            dataset.y_train,
            device=device,
            epochs=18,
            batch_size=128,
            lr=2.5e-4,
            weight_decay=1e-4,
            seed=142 + idx * 10,
        )
        qat_fp32_onnx_path = EXPORT_DIR / f"{slug}_qat_fp32.onnx"
        qat_int8_onnx_path = EXPORT_DIR / f"{slug}_qat_int8_qdq.onnx"
        export_fp32_onnx(qat_clean_model, qat_fp32_onnx_path)
        quantize_onnx_static_int8(qat_fp32_onnx_path, qat_int8_onnx_path, cal_x)

        ort_qat_fp32_logits = run_ort_inference(qat_fp32_onnx_path, dataset.x_test)
        ort_qat_int8_logits = run_ort_inference(qat_int8_onnx_path, dataset.x_test)
        qat_metrics = evaluate_predictions(dataset.y_test, ort_qat_int8_logits)
        # Measure both: (a) quantization error relative to its own QAT-FP32 weights, and
        # (b) delta accuracy relative to the baseline FP32 model
        qat_self_parity = compute_logit_parity(ort_qat_fp32_logits, ort_qat_int8_logits)
        qat_vs_base_parity = compute_logit_parity(ort_fp32_logits, ort_qat_int8_logits)
        qat_lat = benchmark_ort_latency_ms(qat_int8_onnx_path, dataset.x_test)
        qat_file_kb = round(qat_int8_onnx_path.stat().st_size / 1024.0, 2)
        qat_delta_acc = round(
            qat_metrics["test_accuracy_pct"] - fp32_metrics["test_accuracy_pct"], 4
        )
        qat_delta_f1 = round(
            qat_metrics["test_macro_f1_pct"] - fp32_metrics["test_macro_f1_pct"], 4
        )
        logit_errors_qat[model_name] = np.abs(ort_qat_fp32_logits - ort_qat_int8_logits).reshape(-1)
        int8_logits_by_tag[f"{model_name} QAT-INT8"] = ort_qat_int8_logits

        print(
            f"  [QAT-INT8] Acc={qat_metrics['test_accuracy_pct']:.2f}% (Δ={qat_delta_acc:+.2f}%) | "
            f"Macro-F1={qat_metrics['test_macro_f1_pct']:.2f}% | "
            f"ONNX={qat_file_kb:.2f} KB | mean|Δz|={qat_self_parity['mean_abs_err']:.4f} | "
            f"Host ORT={qat_lat['mean_ms']:.4f} ms"
        )

        # Append all 3 variants to unified benchmark rows
        base_common = {
            "model": model_name,
            "slug": slug,
            "params": m7_profile.total_params,
            "macs": m7_profile.total_macs,
            "macs_millions": m7_profile.macs_millions,
            "flops": m7_profile.total_flops,
            "peak_act_layer": m7_profile.peak_activation_layer,
        }
        benchmark_rows.append(
            {
                **base_common,
                "variant": "FP32",
                "onnx_file": fp32_onnx_path.name,
                "onnx_file_kb": fp32_file_kb,
                "weights_kb_analytical": m7_profile.fp32_weights_kb,
                "peak_act_kb_analytical": m7_profile.analytical_peak_act_fp32_kb,
                "test_accuracy_pct": fp32_metrics["test_accuracy_pct"],
                "test_macro_f1_pct": fp32_metrics["test_macro_f1_pct"],
                "delta_acc_vs_fp32_pct": 0.0,
                "delta_f1_vs_fp32_pct": 0.0,
                "logit_mean_abs_err": 0.0,
                "logit_max_abs_err": 0.0,
                "logit_cosine_sim": 1.0,
                "pred_agreement_vs_fp32_pct": 100.0,
                "host_ort_mean_ms": fp32_lat["mean_ms"],
                "host_ort_median_ms": fp32_lat["median_ms"],
                "host_ort_p95_ms": fp32_lat["p95_ms"],
                "stm32h723_board_latency_ms": PENDING_HW_TOKEN,
                "stm32h723_measured_flash_kb": PENDING_HW_TOKEN,
                "stm32h723_measured_ram_kb": PENDING_HW_TOKEN,
            }
        )
        benchmark_rows.append(
            {
                **base_common,
                "variant": "PTQ-INT8",
                "onnx_file": ptq_onnx_path.name,
                "onnx_file_kb": ptq_file_kb,
                "weights_kb_analytical": m7_profile.int8_weights_kb,
                "peak_act_kb_analytical": m7_profile.analytical_peak_act_int8_kb,
                "test_accuracy_pct": ptq_metrics["test_accuracy_pct"],
                "test_macro_f1_pct": ptq_metrics["test_macro_f1_pct"],
                "delta_acc_vs_fp32_pct": ptq_delta_acc,
                "delta_f1_vs_fp32_pct": ptq_delta_f1,
                "logit_mean_abs_err": round(ptq_parity["mean_abs_err"], 6),
                "logit_max_abs_err": round(ptq_parity["max_abs_err"], 6),
                "logit_cosine_sim": round(ptq_parity["mean_cosine_sim"], 6),
                "pred_agreement_vs_fp32_pct": ptq_parity["argmax_agreement_pct"],
                "host_ort_mean_ms": ptq_lat["mean_ms"],
                "host_ort_median_ms": ptq_lat["median_ms"],
                "host_ort_p95_ms": ptq_lat["p95_ms"],
                "stm32h723_board_latency_ms": PENDING_HW_TOKEN,
                "stm32h723_measured_flash_kb": PENDING_HW_TOKEN,
                "stm32h723_measured_ram_kb": PENDING_HW_TOKEN,
            }
        )
        benchmark_rows.append(
            {
                **base_common,
                "variant": "QAT-INT8",
                "onnx_file": qat_int8_onnx_path.name,
                "onnx_file_kb": qat_file_kb,
                "weights_kb_analytical": m7_profile.int8_weights_kb,
                "peak_act_kb_analytical": m7_profile.analytical_peak_act_int8_kb,
                "test_accuracy_pct": qat_metrics["test_accuracy_pct"],
                "test_macro_f1_pct": qat_metrics["test_macro_f1_pct"],
                "delta_acc_vs_fp32_pct": qat_delta_acc,
                "delta_f1_vs_fp32_pct": qat_delta_f1,
                "logit_mean_abs_err": round(qat_self_parity["mean_abs_err"], 6),
                "logit_max_abs_err": round(qat_self_parity["max_abs_err"], 6),
                "logit_cosine_sim": round(qat_self_parity["mean_cosine_sim"], 6),
                "pred_agreement_vs_fp32_pct": qat_vs_base_parity["argmax_agreement_pct"],
                "host_ort_mean_ms": qat_lat["mean_ms"],
                "host_ort_median_ms": qat_lat["median_ms"],
                "host_ort_p95_ms": qat_lat["p95_ms"],
                "stm32h723_board_latency_ms": PENDING_HW_TOKEN,
                "stm32h723_measured_flash_kb": PENDING_HW_TOKEN,
                "stm32h723_measured_ram_kb": PENDING_HW_TOKEN,
            }
        )

        model_details[model_name] = {
            "slug": slug,
            "train_stats": train_stats,
            "qat_train_stats": qat_train_stats,
            "bn_fuse_max_abs_err": bn_fuse_err,
            "pytorch_vs_onnx_fp32_parity": pt_vs_ort_parity,
            "ptq_vs_fp32_parity": ptq_parity,
            "qat_int8_vs_qat_fp32_parity": qat_self_parity,
            "qat_int8_vs_base_fp32_parity": qat_vs_base_parity,
            "m7_analytical_profile": m7_profile.to_dict(),
        }

    # Select best INT8 model (highest unseen-subject test accuracy, Macro-F1 tiebreaker)
    int8_rows = [r for r in benchmark_rows if r["variant"] in ("PTQ-INT8", "QAT-INT8")]
    best_int8_row = max(
        int8_rows, key=lambda r: (r["test_accuracy_pct"], r["test_macro_f1_pct"])
    )
    best_tag = f"{best_int8_row['model']} {best_int8_row['variant']}"
    best_logits = int8_logits_by_tag[best_tag]
    best_preds = np.argmax(best_logits, axis=1)
    best_cm = confusion_matrix(dataset.y_test, best_preds, labels=list(range(len(CLASS_NAMES))))

    # Export 10 real unseen test vectors to STM32 C header
    exported_vec_indices = export_stm32_test_vectors_header(
        dataset=dataset,
        ref_model_name=best_tag,
        ref_int8_logits=best_logits,
        out_header=STM32_INC_DIR / "sample_test_vectors.h",
        num_vectors=10,
    )

    # Save JSON summary
    full_report = {
        "metadata": {
            "project": "Wearable IMU Edge AI Quantization & Cortex-M7 Profiler Benchmark",
            "target_mcu": "STM32H723ZG (ARM Cortex-M7 @ 550 MHz, 1024 KB Flash, 564 KB SRAM)",
            "hardware_measurement_policy": (
                "ALL PC/PyTorch/ONNX metrics are 100% real measured values. "
                "ALL physical STM32H723 board metrics are explicitly marked "
                f"'{PENDING_HW_TOKEN}' until the user flashes the physical board."
            ),
            "host_platform": platform.platform(),
            "host_machine": platform.machine(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "onnx_version": onnx.__version__,
            "onnxruntime_version": ort.__version__,
            "train_device": str(device),
            "seed": 42,
            "calibration_samples": int(len(cal_x)),
            "quantization_spec": {
                "format": "QDQ",
                "weight_type": "QInt8 (per-channel symmetric)",
                "activation_type": "QInt8 (per-tensor asymmetric)",
                "calibration_method": "MinMax (256 stratified real training windows)",
            },
        },
        "dataset": norm_payload,
        "best_int8_model": {
            "label": best_tag,
            "onnx_file": best_int8_row["onnx_file"],
            "test_accuracy_pct": best_int8_row["test_accuracy_pct"],
            "test_macro_f1_pct": best_int8_row["test_macro_f1_pct"],
            "weights_kb_analytical": best_int8_row["weights_kb_analytical"],
            "onnx_file_kb": best_int8_row["onnx_file_kb"],
            "macs": best_int8_row["macs"],
            "confusion_matrix": best_cm.tolist(),
            "class_names": list(CLASS_NAMES),
            "exported_stm32_test_vector_indices": exported_vec_indices,
        },
        "benchmark_table": benchmark_rows,
        "model_details": model_details,
    }

    json_out = RESULTS_DIR / "quantization_benchmark.json"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    # Save CSV benchmark table
    csv_out = RESULTS_DIR / "quantization_benchmark.csv"
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(benchmark_rows[0].keys()))
        writer.writeheader()
        writer.writerows(benchmark_rows)

    # Save STM32H723 hardware benchmark template CSV (zero fabricated numbers!)
    hw_csv_out = RESULTS_DIR / "STM32H723_HARDWARE_BENCHMARK_TEMPLATE.csv"
    write_stm32_hardware_template_csv(benchmark_rows, hw_csv_out)

    # Generate publication-grade figures
    plot_pareto_figure(
        benchmark_rows,
        out_path=FIGURES_DIR / "pareto_footprint_vs_accuracy.png",
    )
    plot_error_and_cm_figure(
        logit_errors_ptq=logit_errors_ptq,
        logit_errors_qat=logit_errors_qat,
        best_model_label=best_tag,
        best_cm=best_cm,
        best_acc=best_int8_row["test_accuracy_pct"],
        out_path=FIGURES_DIR / "quantization_error_and_cm.png",
    )

    print(f"\n{'=' * 78}")
    print("[DONE] Benchmark complete!")
    print(f"  Best INT8 model : {best_tag} ({best_int8_row['test_accuracy_pct']:.2f}% acc, "
          f"{best_int8_row['test_macro_f1_pct']:.2f}% Macro-F1)")
    print(f"  JSON report     : {json_out}")
    print(f"  CSV table       : {csv_out}")
    print(f"  STM32 template  : {hw_csv_out}")
    print(f"  Figures         : {FIGURES_DIR}")
    print(f"{'=' * 78}")


if __name__ == "__main__":
    main()
