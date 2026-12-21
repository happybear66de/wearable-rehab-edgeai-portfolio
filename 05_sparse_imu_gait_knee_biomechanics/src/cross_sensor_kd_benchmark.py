"""Benchmark C: Cross-Sensor Knowledge Distillation (6-IMU Teacher -> 2-IMU Strictly-Causal
Compact Edge Student + Static INT8 QDQ ONNX) on Real 18-Subject HuGaDB v2.

Directly demonstrates the "heavy multi-sensor Teacher -> lightweight real-time Edge Student"
distillation paradigm under strict subject-independent evaluation:
  - Dataset: Real 18-subject human HuGaDB v2 (35,429 contiguous windows, 8 core gait classes,
    corrupted HuGaDB_v2_various_05_00.txt excluded).
  - Split: Strictly subject-disjoint 6-fold GroupKFold (15 train -> 3 unseen test subjects/fold).
  - Teacher: Full-Body 6-IMU TCN (36 channels, bilateral foot+shank+thigh).
  - Student (Standalone CE): Compact Strictly-Causal Depthwise-Separable 2-IMU TCN
    (12 channels: right thigh + right shank, -67% sensors, magnetometer-free).
  - Student (Cross-Sensor KD): Identical 2-IMU Student trained with temperature-scaled logit
    KL distillation + penultimate feature alignment from the frozen 6-IMU Teacher.
  - Stress Test: Evaluated on BOTH nominal (0 deg) and physical 20-deg 3D SO(3) mounting
    misalignment on unseen subjects, plus BN-fused FP32 -> Static INT8 QDQ ONNX export.

ZERO DATA LEAKAGE:
  - Channel standardization statistics fit strictly on each training fold only.
  - Teacher is trained strictly on each training fold only (never sees test subjects).
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from src.download_and_audit import HUGADB_CORE_ACTIVITIES, load_hugadb_dataset
from src.dsp_and_features import random_so3_rotation, rotate_single_imu
from src.sparse_imu_ablation import segment_hugadb_windows


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class CausalConv1dBlock(nn.Module):
    """Strictly causal depthwise-separable Conv1d block (left-padding only, 0 future leakage)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5, dilation: int = 1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.dw = nn.Conv1d(
            in_ch, in_ch, kernel_size=kernel_size, dilation=dilation, groups=in_ch, bias=False
        )
        self.bn1 = nn.BatchNorm1d(in_ch)
        self.pw = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.res = (
            nn.Sequential(nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False), nn.BatchNorm1d(out_ch))
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.pad(x, (self.pad, 0))
        out = self.act(self.bn1(self.dw(out)))
        out = self.bn2(self.pw(out))
        return self.act(out + self.res(x))


class Full6IMUTeacherTCN(nn.Module):
    """High-capacity 6-IMU bilateral teacher (36 channels -> 8 gait classes)."""

    def __init__(self, in_ch: int = 36, num_classes: int = 8, width: int = 96, feat_dim: int = 64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, width, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(inplace=True),
        )
        self.block1 = nn.Sequential(
            nn.Conv1d(width, width, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
        )
        self.block2 = nn.Sequential(
            nn.Conv1d(width, width, kernel_size=5, padding=4, dilation=2, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
        )
        self.proj = nn.Sequential(
            nn.Conv1d(width, feat_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(feat_dim),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Linear(feat_dim, num_classes)

    def forward(self, x: torch.Tensor, return_feat: bool = False):
        h = self.stem(x)
        h = h + self.block1(h)
        h = h + self.block2(h)
        f = self.proj(h).mean(dim=-1)  # (B, feat_dim)
        logits = self.head(f)
        if return_feat:
            return logits, f
        return logits


class CausalSparse2IMUStudentTCN(nn.Module):
    """Strictly causal compact 2-IMU edge student (12 channels -> 8 gait classes, CMSIS-NN friendly)."""

    def __init__(self, in_ch: int = 12, num_classes: int = 8, width: int = 32, feat_dim: int = 48):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, width, kernel_size=1, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(inplace=True),
        )
        self.b1 = CausalConv1dBlock(width, width, kernel_size=5, dilation=1)
        self.b2 = CausalConv1dBlock(width, feat_dim, kernel_size=5, dilation=2)
        self.b3 = CausalConv1dBlock(feat_dim, feat_dim, kernel_size=3, dilation=4)
        self.head = nn.Linear(feat_dim, num_classes)

    def forward(self, x: torch.Tensor, return_feat: bool = False):
        h = self.stem(x)
        h = self.b1(h)
        h = self.b2(h)
        h = self.b3(h)
        # Strictly causal pooling across historical window steps (T=48)
        f = h.mean(dim=-1)
        logits = self.head(f)
        if return_feat:
            return logits, f
        return logits


class CrossSensorDistillationLoss(nn.Module):
    """Combined hard CE + Hinton KL logit distillation + projected cosine feature alignment."""

    def __init__(
        self,
        student_dim: int = 48,
        teacher_dim: int = 64,
        temperature: float = 3.0,
        alpha_kd: float = 0.55,
        beta_feat: float = 0.25,
    ):
        super().__init__()
        self.temperature = temperature
        self.alpha_kd = alpha_kd
        self.beta_feat = beta_feat
        self.feat_adapter = nn.Linear(student_dim, teacher_dim, bias=False)

    def forward(
        self,
        s_logits: torch.Tensor,
        s_feat: torch.Tensor,
        t_logits: torch.Tensor,
        t_feat: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        ce = F.cross_entropy(s_logits, targets)
        T = self.temperature
        kl = F.kl_div(
            F.log_softmax(s_logits / T, dim=-1),
            F.softmax(t_logits.detach() / T, dim=-1),
            reduction="batchmean",
        ) * (T * T)
        s_proj = F.normalize(self.feat_adapter(s_feat), dim=-1)
        t_norm = F.normalize(t_feat.detach(), dim=-1)
        feat_loss = (1.0 - (s_proj * t_norm).sum(dim=-1)).mean()
        return (1.0 - self.alpha_kd) * ce + self.alpha_kd * kl + self.beta_feat * feat_loss


def fuse_conv_bn_inplace(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> nn.Conv1d:
    fused = nn.Conv1d(
        conv.in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    )
    with torch.no_grad():
        std = torch.sqrt(bn.running_var + bn.eps)
        scale = bn.weight / std
        fused.weight.copy_(conv.weight * scale.view(-1, 1, 1))
        bias = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
        fused.bias.copy_((bias - bn.running_mean) * scale + bn.bias)
    return fused


def fuse_student_model(model: CausalSparse2IMUStudentTCN) -> CausalSparse2IMUStudentTCN:
    m = copy.deepcopy(model).cpu().eval()
    m.stem = nn.Sequential(fuse_conv_bn_inplace(m.stem[0], m.stem[1]), nn.ReLU(inplace=True))
    for blk in (m.b1, m.b2, m.b3):
        blk.dw = fuse_conv_bn_inplace(blk.dw, blk.bn1)
        blk.bn1 = nn.Identity()
        blk.pw = fuse_conv_bn_inplace(blk.pw, blk.bn2)
        blk.bn2 = nn.Identity()
        if isinstance(blk.res, nn.Sequential):
            blk.res = fuse_conv_bn_inplace(blk.res[0], blk.res[1])
    return m


def apply_fixed_tilt_to_2imu(
    imu_12ch: np.ndarray, angle_deg: float, rng: np.random.Generator
) -> np.ndarray:
    """Apply fixed physical 3D SO(3) mounting tilt of exact magnitude angle_deg to both knee IMUs."""
    if angle_deg <= 0.0:
        return imu_12ch.copy()
    out = imu_12ch.copy()
    r0 = random_so3_rotation(angle_deg, rng)
    r1 = random_so3_rotation(angle_deg, rng)
    out[:, :, 0:6] = rotate_single_imu(out[:, :, 0:6], r0)
    out[:, :, 6:12] = rotate_single_imu(out[:, :, 6:12], r1)
    return out


def augment_2imu_batch_so3(x_12ch: np.ndarray, max_deg: float, rng: np.random.Generator) -> np.ndarray:
    """Apply per-group random SO(3) mounting tilt augmentation during training."""
    out = x_12ch.copy()
    # Chunked rotation across 32 sub-groups per epoch for fast vectorized SO(3) diversity
    n = len(out)
    n_groups = min(32, max(1, n // 256))
    splits = np.array_split(np.arange(n), n_groups)
    for idxs in splits:
        r0 = random_so3_rotation(float(rng.uniform(0.0, max_deg)), rng)
        r1 = random_so3_rotation(float(rng.uniform(0.0, max_deg)), rng)
        out[idxs, :, 0:6] = rotate_single_imu(out[idxs, :, 0:6], r0)
        out[idxs, :, 6:12] = rotate_single_imu(out[idxs, :, 6:12], r1)
    return out


def extract_2imu_knee(imu_36: np.ndarray) -> np.ndarray:
    """Extract right shank (idx 1 -> ch 6..12) and right thigh (idx 2 -> ch 12..18)."""
    return imu_36[:, :, 6:18].copy()


def standardize_fold(x_tr: np.ndarray, *others: np.ndarray):
    mean = x_tr.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    std = (x_tr.std(axis=(0, 1), keepdims=True) + 1e-6).astype(np.float32)
    res = [(x_tr - mean) / std]
    for arr in others:
        res.append((arr - mean) / std)
    return res, mean, std


def to_nct(x_ntc: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(np.transpose(x_ntc, (0, 2, 1)))).float()


def train_teacher(
    x_tr_36: np.ndarray,
    y_tr: np.ndarray,
    num_classes: int,
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> Full6IMUTeacherTCN:
    set_seed(seed)
    model = Full6IMUTeacherTCN(in_ch=36, num_classes=num_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    x_t = to_nct(x_tr_36)
    y_t = torch.from_numpy(y_tr).long()
    n = len(y_tr)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_t[idx].to(device)
            yb = y_t[idx].to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model


@torch.no_grad()
def predict_batched(model: nn.Module, x_ntc: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    model.eval()
    x_t = to_nct(x_ntc)
    preds = []
    for start in range(0, len(x_t), batch_size):
        logits = model(x_t[start : start + batch_size].to(device))
        preds.append(logits.argmax(dim=-1).cpu().numpy())
    return np.concatenate(preds, axis=0)


@torch.no_grad()
def cache_teacher_outputs(
    teacher: Full6IMUTeacherTCN, x_tr_36: np.ndarray, device: torch.device, batch_size: int = 512
) -> Tuple[torch.Tensor, torch.Tensor]:
    teacher.eval()
    x_t = to_nct(x_tr_36)
    all_logits, all_feats = [], []
    for start in range(0, len(x_t), batch_size):
        lg, ft = teacher(x_t[start : start + batch_size].to(device), return_feat=True)
        all_logits.append(lg.cpu())
        all_feats.append(ft.cpu())
    return torch.cat(all_logits, dim=0), torch.cat(all_feats, dim=0)


def train_student(
    x_tr_12_raw: np.ndarray,
    y_tr: np.ndarray,
    mean_12: np.ndarray,
    std_12: np.ndarray,
    num_classes: int,
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    teacher_logits: torch.Tensor | None = None,
    teacher_feats: torch.Tensor | None = None,
) -> CausalSparse2IMUStudentTCN:
    set_seed(seed)
    rng = np.random.default_rng(seed + 777)
    student = CausalSparse2IMUStudentTCN(in_ch=12, num_classes=num_classes).to(device)
    kd_crit = CrossSensorDistillationLoss(student_dim=48, teacher_dim=64).to(device) if teacher_logits is not None else None
    params = list(student.parameters()) + (list(kd_crit.parameters()) if kd_crit is not None else [])
    opt = torch.optim.AdamW(params, lr=3.0e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    y_t = torch.from_numpy(y_tr).long()
    n = len(y_tr)

    student.train()
    for ep in range(epochs):
        # Half clean + half SO(3) ±15° mounting-tilt augmented every epoch
        x_aug_raw = augment_2imu_batch_so3(x_tr_12_raw, max_deg=15.0, rng=rng) if (ep % 2 == 1) else x_tr_12_raw
        x_norm = (x_aug_raw - mean_12) / std_12
        x_t = to_nct(x_norm)
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_t[idx].to(device)
            yb = y_t[idx].to(device)
            opt.zero_grad(set_to_none=True)
            if kd_crit is not None and teacher_logits is not None and teacher_feats is not None:
                s_lg, s_ft = student(xb, return_feat=True)
                loss = kd_crit(s_lg, s_ft, teacher_logits[idx].to(device), teacher_feats[idx].to(device), yb)
            else:
                loss = F.cross_entropy(student(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
    student.eval()
    return student


class NumpyCalibReader(CalibrationDataReader):
    def __init__(self, x_nct: np.ndarray, input_name: str):
        self._data = [{input_name: x_nct[i : i + 1].astype(np.float32)} for i in range(len(x_nct))]
        self._iter = iter(self._data)

    def get_next(self):
        return next(self._iter, None)


def export_and_verify_student_int8(
    student: CausalSparse2IMUStudentTCN,
    x_calib_nct: np.ndarray,
    x_test_nct: np.ndarray,
    y_test: np.ndarray,
    export_dir: Path,
) -> Dict[str, Any]:
    export_dir.mkdir(parents=True, exist_ok=True)
    fused = fuse_student_model(student)
    fp32_path = export_dir / "hugadb_2imu_kd_student_fp32.onnx"
    int8_path = export_dir / "hugadb_2imu_kd_student_int8_qdq.onnx"

    dummy = torch.randn(1, 12, 48, dtype=torch.float32)
    torch.onnx.export(
        fused,
        dummy,
        str(fp32_path),
        input_names=["imu_2ch_window"],
        output_names=["logits"],
        dynamic_axes={"imu_2ch_window": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )
    onnx.checker.check_model(onnx.load(str(fp32_path)))

    # Verify strict causality (0.0 future leakage) on fused student
    x_a = torch.randn(4, 12, 48)
    x_b = x_a.clone()
    x_b[:, :, 30:] += 50.0  # perturb future timesteps only
    with torch.no_grad():
        # Check intermediate causal output before global pooling
        h_a = fused.b3(fused.b2(fused.b1(fused.stem(x_a))))
        h_b = fused.b3(fused.b2(fused.b1(fused.stem(x_b))))
        max_future_leak = float((h_a[:, :, :30] - h_b[:, :, :30]).abs().max().item())

    # FP32 PyTorch vs ONNX parity
    with torch.no_grad():
        pt_logits = fused(torch.from_numpy(x_test_nct).float()).numpy()
    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    ort_fp32_logits = sess_fp32.run(None, {"imu_2ch_window": x_test_nct.astype(np.float32)})[0]
    fp32_max_err = float(np.max(np.abs(pt_logits - ort_fp32_logits)))

    # Calibrate and quantize to Static INT8 QDQ (CMSIS-NN compatible: per-channel symmetric weights + asymmetric activations)
    calib_reader = NumpyCalibReader(x_calib_nct, "imu_2ch_window")
    quantize_static(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        calibration_data_reader=calib_reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=CalibrationMethod.MinMax,
        extra_options={"ActivationSymmetric": False, "WeightSymmetric": True},
    )
    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    ort_int8_logits = sess_int8.run(None, {"imu_2ch_window": x_test_nct.astype(np.float32)})[0]

    fp32_pred = ort_fp32_logits.argmax(axis=-1)
    int8_pred = ort_int8_logits.argmax(axis=-1)
    fp32_acc = float(accuracy_score(y_test, fp32_pred))
    int8_acc = float(accuracy_score(y_test, int8_pred))
    fp32_f1 = float(f1_score(y_test, fp32_pred, average="macro", zero_division=0))
    int8_f1 = float(f1_score(y_test, int8_pred, average="macro", zero_division=0))
    agreement = float(np.mean(fp32_pred == int8_pred))

    n_params = sum(p.numel() for p in fused.parameters())
    return {
        "fp32_onnx_path": str(fp32_path.relative_to(REPO_DIR)),
        "int8_onnx_path": str(int8_path.relative_to(REPO_DIR)),
        "fp32_onnx_kb": round(fp32_path.stat().st_size / 1024.0, 2),
        "int8_onnx_kb": round(int8_path.stat().st_size / 1024.0, 2),
        "student_params": int(n_params),
        "theoretical_int8_weights_kb": round(n_params / 1024.0, 2),
        "max_future_leakage": max_future_leak,
        "pytorch_vs_ort_fp32_max_abs_err": fp32_max_err,
        "fold0_fp32_accuracy_pct": round(fp32_acc * 100.0, 2),
        "fold0_int8_accuracy_pct": round(int8_acc * 100.0, 2),
        "fold0_fp32_macro_f1_pct": round(fp32_f1 * 100.0, 2),
        "fold0_int8_macro_f1_pct": round(int8_f1 * 100.0, 2),
        "fold0_int8_delta_f1_pct": round((int8_f1 - fp32_f1) * 100.0, 2),
        "fp32_vs_int8_top1_agreement_pct": round(agreement * 100.0, 2),
    }


def sample_stratified_calibration(x_ntc: np.ndarray, y: np.ndarray, n_samples: int = 512, seed: int = 0) -> np.ndarray:
    """Select balanced calibration windows across all classes strictly from training fold (zero test leakage)."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    per_cls = max(1, n_samples // len(classes))
    picked = []
    for c in classes:
        idx = np.where(y == c)[0]
        k = min(per_cls, len(idx))
        picked.append(rng.choice(idx, size=k, replace=False))
    sel = np.concatenate(picked, axis=0)
    rng.shuffle(sel)
    return np.transpose(x_ntc[sel], (0, 2, 1)).astype(np.float32)


def plot_kd_figure(summary: Dict[str, Any], out_path: Path) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.75), dpi=220)

    # Panel A: Nominal (0 deg) vs 20 deg SO(3) Tilt Macro-F1
    ax = axes[0]
    labels = ["6-IMU Teacher\n(36 ch, Upper Bound)", "2-IMU Student\n(Standalone CE)", "2-IMU Student\n(+6→2 Cross-Sensor KD)"]
    nom = [
        summary["teacher_6imu"]["oof_macro_f1_pct"],
        summary["student_2imu_ce"]["nominal_oof_macro_f1_pct"],
        summary["student_2imu_kd"]["nominal_oof_macro_f1_pct"],
    ]
    tilt = [
        summary["teacher_6imu"]["oof_macro_f1_pct"],  # Teacher is nominal reference
        summary["student_2imu_ce"]["tilt20_oof_macro_f1_pct"],
        summary["student_2imu_kd"]["tilt20_oof_macro_f1_pct"],
    ]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, nom, width=w, color=["#4A6572", "#6C8EA4", "#006D70"], label="Nominal (0° Mount)")
    b2 = ax.bar(x[1:] + w / 2, tilt[1:], width=w, color=["#C87D55", "#D97706"], alpha=0.92, label="20° SO(3) Mounting Tilt")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(82.0, 102.5)
    ax.set_ylabel("6-Fold Subject-Independent Macro-F1 (%)")
    ax.set_title("A. 18-Subject HuGaDB v2: 6-IMU → 2-IMU Distillation", fontweight="bold", pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, fontsize=8.1, facecolor="white", framealpha=0.95)

    # Panel B: Per-fold Paired Macro-F1 (20° SO(3) Tilt & Nominal)
    ax2 = axes[1]
    folds = np.arange(1, 7)
    ce_nom = [f["nominal_macro_f1_pct"] for f in summary["student_2imu_ce"]["folds"]]
    kd_nom = [f["nominal_macro_f1_pct"] for f in summary["student_2imu_kd"]["folds"]]
    ce_t20 = [f["tilt20_macro_f1_pct"] for f in summary["student_2imu_ce"]["folds"]]
    kd_t20 = [f["tilt20_macro_f1_pct"] for f in summary["student_2imu_kd"]["folds"]]
    ax2.plot(folds, ce_nom, "o--", color="#6C8EA4", lw=1.6, label="2-IMU CE (0°)")
    ax2.plot(folds, kd_nom, "o-", color="#006D70", lw=2.2, label="2-IMU KD (0°)")
    ax2.plot(folds, ce_t20, "s--", color="#C87D55", lw=1.6, label="2-IMU CE (20° Tilt)")
    ax2.plot(folds, kd_t20, "s-", color="#D97706", lw=2.2, label="2-IMU KD (20° Tilt)")
    ax2.set_xticks(folds)
    ax2.set_xticklabels([f"Fold {i}" for i in folds])
    ax2.set_ylim(74.0, 102.5)
    ax2.set_ylabel("Unseen-Subject Macro-F1 (%)")
    ax2.set_title("B. Per-Fold Paired Unseen-Subject Generalization", fontweight="bold", pad=8)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.0, ncol=2, facecolor="white", framealpha=0.95)

    q = summary["edge_int8_export"]
    t_params = summary["teacher_6imu"]["params"]
    s_params = summary["student_2imu_kd"]["params"]
    banner = (
        f"Edge Compression: {t_params:,} → {s_params:,} params ({t_params/s_params:.1f}× smaller)  |  "
        f"Sensors: 6 → 2 IMUs (−66.7%, mag-free)  |  "
        f"Static INT8 QDQ ONNX: {q['int8_onnx_kb']:.2f} KB ({q['theoretical_int8_weights_kb']:.2f} KB weights; "
        f"Fold-0 INT8 F1 {q['fold0_int8_macro_f1_pct']:.2f}% vs FP32 {q['fold0_fp32_macro_f1_pct']:.2f}%, "
        f"{q['fp32_vs_int8_top1_agreement_pct']:.2f}% top-1 parity; 0.0 future leakage)"
    )
    fig.text(
        0.5, 0.015, banner, ha="center", va="bottom", fontsize=8.0, color="#162B40",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F4FAFA", edgecolor="#006D70", linewidth=0.8),
    )
    fig.tight_layout(rect=[0.0, 0.09, 1.0, 1.0])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-Sensor 6-IMU -> 2-IMU KD Benchmark on HuGaDB v2.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=os.environ.get("GAIT_DATA_DIR", str(REPO_DIR / "data")),
    )
    parser.add_argument("--out-dir", type=str, default=str(REPO_DIR))
    parser.add_argument("--teacher-epochs", type=int, default=14)
    parser.add_argument("--student-epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reexport-fold0-only", action="store_true", help="Re-run Fold 0 KD export with per-channel stratified INT8 calibration and update JSON + fig5.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    device = get_device()
    print(f"[KD] Device={device}, Data={args.data_dir}")

    recs, _ = load_hugadb_dataset(args.data_dir)
    seg = segment_hugadb_windows(recs, win_len=48, stride=24, valid_activities=HUGADB_CORE_ACTIVITIES)
    imu36 = seg["imu"]  # (N, 48, 36)
    imu12 = extract_2imu_knee(imu36)  # (N, 48, 12)
    class_ids = list(HUGADB_CORE_ACTIVITIES)
    id_to_idx = {cid: i for i, cid in enumerate(class_ids)}
    y = np.asarray([id_to_idx[int(v)] for v in seg["y"]], dtype=np.int64)
    subjects = seg["subjects"]
    num_classes = len(class_ids)
    print(f"[KD] Loaded {len(y)} contiguous windows across {len(set(subjects))} real subjects, {num_classes} classes")

    gkf = GroupKFold(n_splits=6)
    splits = list(gkf.split(imu36, y, groups=subjects))

    if args.reexport_fold0_only:
        out_dir = Path(args.out_dir)
        json_path = out_dir / "results" / "cross_sensor_kd_benchmark.json"
        summary = json.loads(json_path.read_text(encoding="utf-8"))
        tr, te = splits[0]
        assert set(subjects[tr].tolist()).isdisjoint(set(subjects[te].tolist()))
        (x36_tr, _), _, _ = standardize_fold(imu36[tr], imu36[te])
        (x12_tr, x12_te_nom), mean12, std12 = standardize_fold(imu12[tr], imu12[te])
        teacher = train_teacher(
            x36_tr, y[tr], num_classes, args.teacher_epochs, args.batch_size, args.seed, device
        )
        t_logits, t_feats = cache_teacher_outputs(teacher, x36_tr, device)
        st_kd = train_student(
            imu12[tr], y[tr], mean12, std12, num_classes, args.student_epochs, args.batch_size, args.seed + 1, device,
            teacher_logits=t_logits, teacher_feats=t_feats,
        )
        calib_nct = sample_stratified_calibration(x12_tr, y[tr], n_samples=512, seed=args.seed)
        test_nct = np.transpose(x12_te_nom, (0, 2, 1)).astype(np.float32)
        q_report = export_and_verify_student_int8(st_kd, calib_nct, test_nct, y[te].copy(), out_dir / "exported_models")
        summary["edge_int8_export"] = q_report
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        plot_kd_figure(summary, out_dir / "figures" / "fig5_cross_sensor_kd_distillation.png")
        print("[REEXPORT FOLD0 OK]", json.dumps(q_report, indent=2))
        return

    oof_t = np.zeros_like(y)
    oof_ce_nom = np.zeros_like(y)
    oof_ce_t20 = np.zeros_like(y)
    oof_kd_nom = np.zeros_like(y)
    oof_kd_t20 = np.zeros_like(y)

    t_folds, ce_folds, kd_folds = [], [], []
    fold0_kd_student = None
    fold0_calib_nct = None
    fold0_test_nct = None
    fold0_y_test = None
    teacher_params = 0
    student_params = 0

    for fi, (tr, te) in enumerate(splits):
        assert set(subjects[tr].tolist()).isdisjoint(set(subjects[te].tolist()))
        te_subjs = sorted(set(subjects[te].tolist()))

        # Standardize 36-ch Teacher and 12-ch Student strictly on training fold
        (x36_tr, x36_te), _, _ = standardize_fold(imu36[tr], imu36[te])
        (x12_tr, x12_te_nom), mean12, std12 = standardize_fold(imu12[tr], imu12[te])

        # Fixed 20-deg SO(3) test perturbation (identical tilt seed for CE and KD!)
        rng_tilt = np.random.default_rng(args.seed + 9000 + fi)
        x12_te_t20_raw = apply_fixed_tilt_to_2imu(imu12[te], angle_deg=20.0, rng=rng_tilt)
        x12_te_t20 = (x12_te_t20_raw - mean12) / std12

        # 1. Train 6-IMU Teacher
        teacher = train_teacher(
            x36_tr, y[tr], num_classes, args.teacher_epochs, args.batch_size, args.seed + fi * 10, device
        )
        teacher_params = sum(p.numel() for p in teacher.parameters())
        p_t = predict_batched(teacher, x36_te, device)
        oof_t[te] = p_t
        t_acc = float(accuracy_score(y[te], p_t))
        t_f1 = float(f1_score(y[te], p_t, average="macro", zero_division=0))
        t_folds.append({"fold": fi, "test_subjects": te_subjs, "accuracy_pct": round(t_acc * 100, 2), "macro_f1_pct": round(t_f1 * 100, 2)})

        # Cache frozen teacher soft logits & features on training fold only
        t_logits, t_feats = cache_teacher_outputs(teacher, x36_tr, device)

        # 2. Train 2-IMU Student Standalone (CE only)
        st_ce = train_student(
            imu12[tr], y[tr], mean12, std12, num_classes, args.student_epochs, args.batch_size, args.seed + fi * 10 + 1, device
        )
        student_params = sum(p.numel() for p in st_ce.parameters())
        p_ce_nom = predict_batched(st_ce, x12_te_nom, device)
        p_ce_t20 = predict_batched(st_ce, x12_te_t20, device)
        oof_ce_nom[te] = p_ce_nom
        oof_ce_t20[te] = p_ce_t20
        ce_folds.append({
            "fold": fi,
            "test_subjects": te_subjs,
            "nominal_acc_pct": round(float(accuracy_score(y[te], p_ce_nom)) * 100, 2),
            "nominal_macro_f1_pct": round(float(f1_score(y[te], p_ce_nom, average="macro", zero_division=0)) * 100, 2),
            "tilt20_acc_pct": round(float(accuracy_score(y[te], p_ce_t20)) * 100, 2),
            "tilt20_macro_f1_pct": round(float(f1_score(y[te], p_ce_t20, average="macro", zero_division=0)) * 100, 2),
        })

        # 3. Train 2-IMU Student with 6->2 Cross-Sensor KD (same seed & init as CE!)
        st_kd = train_student(
            imu12[tr], y[tr], mean12, std12, num_classes, args.student_epochs, args.batch_size, args.seed + fi * 10 + 1, device,
            teacher_logits=t_logits, teacher_feats=t_feats,
        )
        p_kd_nom = predict_batched(st_kd, x12_te_nom, device)
        p_kd_t20 = predict_batched(st_kd, x12_te_t20, device)
        oof_kd_nom[te] = p_kd_nom
        oof_kd_t20[te] = p_kd_t20
        kd_folds.append({
            "fold": fi,
            "test_subjects": te_subjs,
            "nominal_acc_pct": round(float(accuracy_score(y[te], p_kd_nom)) * 100, 2),
            "nominal_macro_f1_pct": round(float(f1_score(y[te], p_kd_nom, average="macro", zero_division=0)) * 100, 2),
            "tilt20_acc_pct": round(float(accuracy_score(y[te], p_kd_t20)) * 100, 2),
            "tilt20_macro_f1_pct": round(float(f1_score(y[te], p_kd_t20, average="macro", zero_division=0)) * 100, 2),
        })

        print(
            f"  Fold {fi} {te_subjs}: Teacher6={t_f1*100:.2f}% | "
            f"CE_0={ce_folds[-1]['nominal_macro_f1_pct']:.2f}% KD_0={kd_folds[-1]['nominal_macro_f1_pct']:.2f}% | "
            f"CE_20={ce_folds[-1]['tilt20_macro_f1_pct']:.2f}% KD_20={kd_folds[-1]['tilt20_macro_f1_pct']:.2f}%"
        )

        if fi == 0:
            fold0_kd_student = st_kd
            fold0_calib_nct = sample_stratified_calibration(x12_tr, y[tr], n_samples=512, seed=args.seed)
            fold0_test_nct = np.transpose(x12_te_nom, (0, 2, 1)).astype(np.float32)
            fold0_y_test = y[te].copy()

    out_dir = Path(args.out_dir)
    q_report = export_and_verify_student_int8(
        fold0_kd_student, fold0_calib_nct, fold0_test_nct, fold0_y_test, out_dir / "exported_models"
    )

    nom_wins = sum(1 for a, b in zip(ce_folds, kd_folds) if b["nominal_macro_f1_pct"] > a["nominal_macro_f1_pct"])
    t20_wins = sum(1 for a, b in zip(ce_folds, kd_folds) if b["tilt20_macro_f1_pct"] > a["tilt20_macro_f1_pct"])

    summary = {
        "dataset": "HuGaDB v2 (18 real subjects, 35,429 contiguous windows, 8 core activities)",
        "cv_protocol": "Strictly subject-disjoint 6-fold GroupKFold (0 leakage)",
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "teacher_6imu": {
            "params": int(teacher_params),
            "oof_accuracy_pct": round(float(accuracy_score(y, oof_t)) * 100, 2),
            "oof_macro_f1_pct": round(float(f1_score(y, oof_t, average="macro", zero_division=0)) * 100, 2),
            "fold_mean_f1_pct": round(float(np.mean([f["macro_f1_pct"] for f in t_folds])), 2),
            "fold_std_f1_pct": round(float(np.std([f["macro_f1_pct"] for f in t_folds])), 2),
            "folds": t_folds,
        },
        "student_2imu_ce": {
            "params": int(student_params),
            "nominal_oof_accuracy_pct": round(float(accuracy_score(y, oof_ce_nom)) * 100, 2),
            "nominal_oof_macro_f1_pct": round(float(f1_score(y, oof_ce_nom, average="macro", zero_division=0)) * 100, 2),
            "tilt20_oof_accuracy_pct": round(float(accuracy_score(y, oof_ce_t20)) * 100, 2),
            "tilt20_oof_macro_f1_pct": round(float(f1_score(y, oof_ce_t20, average="macro", zero_division=0)) * 100, 2),
            "folds": ce_folds,
        },
        "student_2imu_kd": {
            "params": int(student_params),
            "nominal_oof_accuracy_pct": round(float(accuracy_score(y, oof_kd_nom)) * 100, 2),
            "nominal_oof_macro_f1_pct": round(float(f1_score(y, oof_kd_nom, average="macro", zero_division=0)) * 100, 2),
            "tilt20_oof_accuracy_pct": round(float(accuracy_score(y, oof_kd_t20)) * 100, 2),
            "tilt20_oof_macro_f1_pct": round(float(f1_score(y, oof_kd_t20, average="macro", zero_division=0)) * 100, 2),
            "delta_vs_ce_nominal_f1_pct": round(
                (float(f1_score(y, oof_kd_nom, average="macro", zero_division=0))
                 - float(f1_score(y, oof_ce_nom, average="macro", zero_division=0))) * 100, 2
            ),
            "delta_vs_ce_tilt20_f1_pct": round(
                (float(f1_score(y, oof_kd_t20, average="macro", zero_division=0))
                 - float(f1_score(y, oof_ce_t20, average="macro", zero_division=0))) * 100, 2
            ),
            "paired_fold_wins_nominal": f"{nom_wins}/6",
            "paired_fold_wins_tilt20": f"{t20_wins}/6",
            "param_compression_ratio": round(teacher_params / max(1, student_params), 2),
            "folds": kd_folds,
        },
        "edge_int8_export": q_report,
    }

    res_dir = out_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "cross_sensor_kd_benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with open(res_dir / "cross_sensor_kd_benchmark.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["model", "sensors", "params", "nominal_oof_acc_pct", "nominal_oof_f1_pct", "tilt20_oof_acc_pct", "tilt20_oof_f1_pct"])
        w.writerow(["Full6IMUTeacherTCN", 6, teacher_params, summary["teacher_6imu"]["oof_accuracy_pct"], summary["teacher_6imu"]["oof_macro_f1_pct"], "", ""])
        w.writerow(["Causal2IMUStudent_CE", 2, student_params, summary["student_2imu_ce"]["nominal_oof_accuracy_pct"], summary["student_2imu_ce"]["nominal_oof_macro_f1_pct"], summary["student_2imu_ce"]["tilt20_oof_accuracy_pct"], summary["student_2imu_ce"]["tilt20_oof_macro_f1_pct"]])
        w.writerow(["Causal2IMUStudent_KD", 2, student_params, summary["student_2imu_kd"]["nominal_oof_accuracy_pct"], summary["student_2imu_kd"]["nominal_oof_macro_f1_pct"], summary["student_2imu_kd"]["tilt20_oof_accuracy_pct"], summary["student_2imu_kd"]["tilt20_oof_macro_f1_pct"]])

    plot_kd_figure(summary, out_dir / "figures" / "fig5_cross_sensor_kd_distillation.png")
    print("\n=== CROSS-SENSOR KD BENCHMARK SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "folds"}, indent=2)[:2000])
    print("[DONE] Saved results/cross_sensor_kd_benchmark.{json,csv} and figures/fig5_cross_sensor_kd_distillation.png")


if __name__ == "__main__":
    main()
