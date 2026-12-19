"""UCI 36-Subject 8-Channel sEMG Hand Gesture Cross-Subject Decoding Benchmark.

Dataset:
    UCI Machine Learning Repository #481 — "EMG data for gestures"
    (Lobov et al., Sensors, 2018; 36 human subjects, 8-channel Myo armband).

Protocol:
    - Empirically verifies sampling timestamps (`time` in ms) across all 72 recordings.
    - Excludes unmarked transitions (class 0), incomplete gesture (class 7), and NaN rows.
    - Retains the 6 core static hand gestures (classes 1..6) present in all 36 subjects.
    - Resamples each contiguous single-gesture segment onto a uniform 200.0 Hz grid
      (native Myo Thalmic ADC rate; Nyquist = 100.0 Hz > 55 Hz).
    - Applies zero-phase 50 Hz IIR notch + 4th-order Butterworth bandpass (10-90 Hz)
      within each contiguous segment prior to windowing (ZERO cross-gesture bleed).
    - Segments into 400 ms windows (80 samples) with 50% overlap (200 ms stride).
    - Evaluates 6-Fold Subject-Independent GroupKFold (30 train vs 6 unseen test subjects
      per fold) with strict train-only normalization/scaling across 5 models:
      1. Hudgins + DWT + RandomForest
      2. Hudgins + DWT + RBF-SVM
      3. Simple1DCNN
      4. DilatedTCN
      5. CNNBiGRU
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.signal import welch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dsp_filters import (
    butter_bandpass_filter,
    compute_rms_envelope,
    extract_semg_feature_matrix,
    notch_filter,
)
from src.models import CNNBiGRU, DilatedTCN, Simple1DCNN, count_parameters

DEFAULT_DATA_DIR = os.environ.get(
    "BIOSIGNAL_DATA_DIR",
    str(REPO_ROOT / "data"),
)
UCI_URL = "https://archive.ics.uci.edu/static/public/481/emg+data+for+gestures.zip"

GESTURE_LABELS = [
    "Rest",
    "Fist",
    "Wrist Flexion",
    "Wrist Extension",
    "Radial Dev.",
    "Ulnar Dev.",
]
CHANNEL_COLS = [f"channel{i}" for i in range(1, 9)]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer_mps: bool = True) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ensure_uci_dataset(data_dir: str) -> Path:
    """Download and extract the UCI EMG gestures dataset into the scratch cache."""
    data_root = Path(data_dir)
    data_root.mkdir(parents=True, exist_ok=True)
    zip_path = data_root / "emg_data_for_gestures.zip"
    extract_dir = data_root / "uci_emg_gestures"

    if not zip_path.exists():
        print(f"[sEMG] Downloading UCI dataset from {UCI_URL} ...")
        urllib.request.urlretrieve(UCI_URL, zip_path)

    txts = list(extract_dir.glob("**/*.txt")) if extract_dir.exists() else []
    if len(txts) < 70:
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        for nested in extract_dir.glob("**/*.zip"):
            with zipfile.ZipFile(nested, "r") as zf2:
                zf2.extractall(nested.parent)

    # Locate the folder containing numbered subject folders 01..36
    candidates = [p.parent for p in extract_dir.glob("**/01")]
    if not candidates:
        raise FileNotFoundError(f"Could not locate UCI subject directories under {extract_dir}")
    return candidates[0]


def resample_segment_uniform(
    time_ms: np.ndarray,
    signals: np.ndarray,
    target_fs: float = 200.0,
) -> np.ndarray:
    """Resample an irregularly logged segment onto a uniform time grid via linear interpolation."""
    # Ensure strictly increasing timestamps for interpolation
    order = np.argsort(time_ms, kind="mergesort")
    t = time_ms[order].astype(np.float64)
    x = signals[order].astype(np.float64)

    _, unique_idx = np.unique(t, return_index=True)
    t = t[unique_idx]
    x = x[unique_idx]

    dur_ms = t[-1] - t[0]
    step_ms = 1000.0 / target_fs
    n_out = int(np.floor(dur_ms / step_ms)) + 1
    if n_out < 10:
        return np.empty((signals.shape[1], 0), dtype=np.float64)

    t_grid = t[0] + np.arange(n_out, dtype=np.float64) * step_ms
    out = np.empty((signals.shape[1], n_out), dtype=np.float64)
    for ch in range(signals.shape[1]):
        out[ch] = np.interp(t_grid, t, x[:, ch])
    return out


def load_and_preprocess_semg(
    dataset_root: Path,
    target_fs: float = 200.0,
    lowcut: float = 10.0,
    highcut: float = 90.0,
    notch_freq: float = 50.0,
    window_ms: float = 400.0,
    stride_ms: float = 200.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Load all 36 subjects, inspect timestamps, filter per contiguous run, and window."""
    window_samples = int(round(window_ms * target_fs / 1000.0))
    stride_samples = int(round(stride_ms * target_fs / 1000.0))

    logged_rates: List[float] = []
    packet_rates: List[float] = []
    dropped_nan_rows = 0
    total_raw_rows = 0
    raw_class_counts: Dict[int, int] = {}

    windows_list: List[np.ndarray] = []
    labels_list: List[int] = []
    subjects_list: List[int] = []

    subject_dirs = sorted(
        [d for d in dataset_root.iterdir() if d.is_dir() and d.name.isdigit()],
        key=lambda p: int(p.name),
    )

    for sdir in subject_dirs:
        subj_id = int(sdir.name)
        files = sorted(sdir.glob("*.txt"))
        for fpath in files:
            df = pd.read_csv(fpath, sep="\t")
            total_raw_rows += len(df)
            n_before = len(df)
            df = df.dropna(subset=["time", "class"] + CHANNEL_COLS)
            dropped_nan_rows += n_before - len(df)

            t_ms = df["time"].values.astype(np.float64)
            sig = df[CHANNEL_COLS].values.astype(np.float64)
            y_raw = df["class"].values.astype(np.int64)

            dur_s = (t_ms[-1] - t_ms[0]) / 1000.0
            if dur_s > 0:
                logged_rates.append(len(df) / dur_s)
                changed = np.any(np.diff(sig, axis=0) != 0.0, axis=1)
                packet_rates.append(float(np.sum(changed)) / dur_s)

            for cls_val, cnt in zip(*np.unique(y_raw, return_counts=True)):
                raw_class_counts[int(cls_val)] = raw_class_counts.get(int(cls_val), 0) + int(cnt)

            # Segment into strictly contiguous single-gesture runs
            change_pts = np.where(np.diff(y_raw) != 0)[0] + 1
            starts = np.r_[0, change_pts]
            ends = np.r_[change_pts, len(y_raw)]

            for s, e in zip(starts, ends):
                cls = int(y_raw[s])
                if cls < 1 or cls > 6:
                    continue  # Exclude class 0 (unmarked) and class 7 (optional/incomplete)

                seg_u = resample_segment_uniform(t_ms[s:e], sig[s:e], target_fs=target_fs)
                if seg_u.shape[1] < window_samples:
                    continue

                # Apply DSP strictly within this contiguous single-gesture run
                seg_flt = notch_filter(
                    seg_u, notch_freq=notch_freq, fs=target_fs, quality_factor=30.0, axis=-1
                )
                seg_flt = butter_bandpass_filter(
                    seg_flt, lowcut=lowcut, highcut=highcut, fs=target_fs, order=4, axis=-1
                )

                # Sliding windows strictly inside the filtered run (zero boundary leakage)
                n_t = seg_flt.shape[1]
                for w_start in range(0, n_t - window_samples + 1, stride_samples):
                    win = seg_flt[:, w_start : w_start + window_samples]
                    windows_list.append(win.astype(np.float32))
                    labels_list.append(cls - 1)  # Map classes 1..6 -> 0..5
                    subjects_list.append(subj_id)

    X = np.stack(windows_list, axis=0)  # (N, 8, 80)
    y = np.asarray(labels_list, dtype=np.int64)
    groups = np.asarray(subjects_list, dtype=np.int64)

    class_window_counts = {
        GESTURE_LABELS[i]: int(np.sum(y == i)) for i in range(len(GESTURE_LABELS))
    }

    meta: Dict[str, Any] = {
        "n_subjects": len(subject_dirs),
        "n_recordings": len(logged_rates),
        "total_raw_rows": total_raw_rows,
        "dropped_nan_rows": dropped_nan_rows,
        "empirical_logged_fs_mean_hz": round(float(np.mean(logged_rates)), 2),
        "empirical_logged_fs_std_hz": round(float(np.std(logged_rates)), 2),
        "effective_packet_update_hz_mean": round(float(np.mean(packet_rates)), 2),
        "effective_packet_update_hz_std": round(float(np.std(packet_rates)), 2),
        "uniform_resample_fs_hz": target_fs,
        "nyquist_hz": target_fs / 2.0,
        "notch_freq_hz": notch_freq,
        "bandpass_hz": [lowcut, highcut],
        "window_ms": window_ms,
        "stride_ms": stride_ms,
        "window_samples": window_samples,
        "stride_samples": stride_samples,
        "n_windows": int(X.shape[0]),
        "n_channels": int(X.shape[1]),
        "raw_class_row_counts": {str(k): v for k, v in sorted(raw_class_counts.items())},
        "window_class_counts": class_window_counts,
    }
    return X, y, groups, meta


def train_and_eval_torch_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    device: torch.device,
    epochs: int = 45,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-3,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Train a PyTorch sEMG model strictly on training subjects and predict on test subjects."""
    set_seed(seed)
    model = model.to(device)

    # Fit per-channel normalization ONLY on training fold (preserves rest vs active amplitude!)
    ch_mean = X_train.mean(axis=(0, 2), keepdims=True)
    ch_std = X_train.std(axis=(0, 2), keepdims=True) + 1e-8
    X_tr_norm = ((X_train - ch_mean) / ch_std).astype(np.float32)
    X_te_norm = ((X_test - ch_mean) / ch_std).astype(np.float32)

    train_ds = TensorDataset(
        torch.from_numpy(X_tr_norm),
        torch.from_numpy(y_train.astype(np.int64)),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    model.train()
    for _ in range(epochs):
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
        scheduler.step()

    model.eval()
    probs_list = []
    with torch.no_grad():
        for start in range(0, len(X_te_norm), 256):
            xb = torch.from_numpy(X_te_norm[start : start + 256]).to(device)
            logits = model(xb)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            probs_list.append(probs)

    y_prob = np.vstack(probs_list)
    y_pred = np.argmax(y_prob, axis=1)
    return y_pred, y_prob


def plot_semg_dsp_figure(
    dataset_root: Path,
    out_path: Path,
    target_fs: float = 200.0,
    lowcut: float = 10.0,
    highcut: float = 90.0,
    notch_freq: float = 50.0,
) -> None:
    """Generate 3-panel publication figure: 8-ch sEMG, RMS envelope, and Raw vs Filtered PSD."""
    subj01_file = sorted((dataset_root / "01").glob("*.txt"))[0]
    df = pd.read_csv(subj01_file, sep="\t").dropna()
    t_ms = df["time"].values.astype(np.float64)
    sig = df[CHANNEL_COLS].values.astype(np.float64)
    y_raw = df["class"].values.astype(np.int64)

    # Uniformly resample the first 28 seconds covering Rest -> Fist -> Wrist Flexion
    mask = (t_ms - t_ms[0]) <= 28000.0
    sig_u = resample_segment_uniform(t_ms[mask], sig[mask], target_fs=target_fs) * 1e3  # mV
    t_sec = np.arange(sig_u.shape[1]) / target_fs

    # Resample class labels onto same uniform time grid for gesture shading
    t_rel = t_ms[mask] - t_ms[mask][0]
    y_u = np.interp(t_sec * 1000.0, t_rel, y_raw[mask]).round().astype(int)

    sig_flt = notch_filter(sig_u, notch_freq=notch_freq, fs=target_fs, quality_factor=30.0)
    sig_flt = butter_bandpass_filter(sig_flt, lowcut=lowcut, highcut=highcut, fs=target_fs, order=4)

    # Extract a 2.0s Fist segment for 8-channel view
    fist_idx = np.where(y_u == 2)[0]
    f_start = fist_idx[0]
    f_end = min(f_start + int(2.0 * target_fs), fist_idx[-1])
    t_fist = (np.arange(f_end - f_start) / target_fs)

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=300)

    # Panel A: 8-channel stacked Raw vs Filtered sEMG during Fist gesture
    ax = axes[0]
    offset_step = 0.65
    for ch in range(8):
        y_off = (7 - ch) * offset_step
        ax.plot(
            t_fist,
            sig_u[ch, f_start:f_end] + y_off,
            color="#94a3b8",
            linewidth=0.75,
            alpha=0.7,
            label="Raw (200 Hz grid)" if ch == 0 else None,
        )
        ax.plot(
            t_fist,
            sig_flt[ch, f_start:f_end] + y_off,
            color="#1d4ed8",
            linewidth=0.95,
            label="Filtered (10–90 Hz + 50 Hz Notch)" if ch == 0 else None,
        )
    ax.set_yticks([(7 - ch) * offset_step for ch in range(8)])
    ax.set_yticklabels([f"Ch{ch + 1}" for ch in range(8)])
    ax.set_xlabel("Time within Fist Gesture (s)")
    ax.set_title("A. 8-Ch Forearm sEMG (Subject 01 — Fist)")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.92)
    ax.grid(axis="x", alpha=0.3, linestyle="--")

    # Panel B: Active channel filtered sEMG + RMS envelope across Rest -> Fist -> Flexion
    ax = axes[1]
    # Pick channel with highest energy during Fist
    dom_ch = int(np.argmax(np.std(sig_flt[:, f_start:f_end], axis=1)))
    env = compute_rms_envelope(sig_flt[dom_ch], window_samples=int(0.08 * target_fs))
    # Show window covering first 3 gestures (classes 1, 2, 3)
    c3_idx = np.where(y_u == 3)[0]
    end_view = min(len(t_sec), c3_idx[-1] + int(1.0 * target_fs)) if len(c3_idx) else len(t_sec)
    t_v = t_sec[:end_view]
    ax.plot(t_v, sig_flt[dom_ch, :end_view], color="#64748b", linewidth=0.6, alpha=0.65, label="Filtered sEMG")
    ax.plot(t_v, env[:end_view], color="#dc2626", linewidth=1.6, label="RMS Envelope (80 ms)")
    ax.plot(t_v, -env[:end_view], color="#dc2626", linewidth=1.0, alpha=0.45)

    shade_colors = {1: ("#dcfce7", "Rest"), 2: ("#fee2e2", "Fist"), 3: ("#dbeafe", "Wrist Flex.")}
    used_lbls = set()
    for cls_id, (col, name) in shade_colors.items():
        idxs = np.where(y_u[:end_view] == cls_id)[0]
        if len(idxs) > 0:
            splits = np.where(np.diff(idxs) > 1)[0] + 1
            for grp in np.split(idxs, splits):
                lbl = name if name not in used_lbls else None
                used_lbls.add(name)
                ax.axvspan(t_v[grp[0]], t_v[grp[-1]], color=col, alpha=0.45, label=lbl)
    ax.set_xlabel("Recording Time (s)")
    ax.set_ylabel(f"Channel {dom_ch + 1} Amplitude (mV)")
    ax.set_title(f"B. Filtered sEMG & RMS Envelope (Ch{dom_ch + 1})")
    ax.legend(loc="upper left", fontsize=7.5, ncol=2, framealpha=0.92)
    ax.grid(alpha=0.25, linestyle="--")

    # Panel C: Mean Welch PSD across all 8 channels (Raw vs Filtered)
    ax = axes[2]
    f_raw, P_raw = welch(sig_u, fs=target_fs, nperseg=256, axis=-1)
    f_flt, P_flt = welch(sig_flt, fs=target_fs, nperseg=256, axis=-1)
    psd_raw_db = 10.0 * np.log10(P_raw.mean(axis=0) + 1e-15)
    psd_flt_db = 10.0 * np.log10(P_flt.mean(axis=0) + 1e-15)

    ax.plot(f_raw, psd_raw_db, color="#64748b", linewidth=1.5, linestyle="--", label="Raw (Uniform 200 Hz)")
    ax.plot(f_flt, psd_flt_db, color="#1d4ed8", linewidth=1.8, label="Filtered (10–90 Hz + 50 Hz Notch)")
    ax.axvspan(lowcut, highcut, color="#dbeafe", alpha=0.35, label="sEMG Passband (10–90 Hz)")
    ax.axvline(notch_freq, color="#dc2626", linestyle=":", linewidth=1.4, label="50 Hz Mains Notch")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Mean PSD (dB rel. mV²/Hz)")
    ax.set_title("C. 8-Ch Mean Power Spectral Density")
    ax.legend(loc="lower left", fontsize=8, framealpha=0.92)
    ax.grid(alpha=0.3, linestyle="--")

    fig.suptitle(
        "UCI 8-Channel Myo sEMG Digital Signal Processing Pipeline (Uniform 200 Hz Grid, Zero-Phase IIR)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_semg_comparison_figure(
    summary_rows: List[Dict[str, Any]],
    best_model_name: str,
    best_cm: np.ndarray,
    out_path: Path,
) -> None:
    """Generate 2-panel benchmark figure: 6-fold Accuracy/Macro-F1 bars + best 6x6 confusion matrix."""
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Grouped bar chart (Accuracy & Macro-F1 with ±std)
    ax = axes[0]
    names = [r["model"] for r in summary_rows]
    acc_m = [r["accuracy_mean"] * 100.0 for r in summary_rows]
    acc_s = [r["accuracy_std"] * 100.0 for r in summary_rows]
    f1_m = [r["macro_f1_mean"] * 100.0 for r in summary_rows]
    f1_s = [r["macro_f1_std"] * 100.0 for r in summary_rows]

    x = np.arange(len(names))
    w = 0.36
    b1 = ax.bar(x - w / 2, acc_m, width=w, yerr=acc_s, capsize=4, color="#2563eb", alpha=0.9, label="Accuracy (%)")
    b2 = ax.bar(x + w / 2, f1_m, width=w, yerr=f1_s, capsize=4, color="#0d9488", alpha=0.9, label="Macro-F1 (%)")

    ax.axhline(100.0 / 6.0, color="#dc2626", linestyle="--", linewidth=1.2, label="6-Class Chance (16.7%)")
    for bars, errs in ((b1, acc_s), (b2, f1_s)):
        for bar, err in zip(bars, errs):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + err + 1.4,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Cross-Subject Score (%)")
    ax.set_title("A. 6-Fold Subject-Independent Decoding (36 Subjects)")
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.95)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    # Panel B: Row-normalized 6x6 confusion matrix of best model
    ax = axes[1]
    cm_norm = best_cm.astype(np.float64) / np.maximum(best_cm.sum(axis=1, keepdims=True), 1)
    im = ax.imshow(cm_norm * 100.0, cmap="Blues", vmin=0.0, vmax=100.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Recall (%)")

    ax.set_xticks(range(len(GESTURE_LABELS)))
    ax.set_yticks(range(len(GESTURE_LABELS)))
    ax.set_xticklabels(GESTURE_LABELS, rotation=30, ha="right", fontsize=8.5)
    ax.set_yticklabels(GESTURE_LABELS, fontsize=8.5)
    ax.set_xlabel("Predicted Gesture")
    ax.set_ylabel("True Gesture")
    ax.set_title(f"B. Out-of-Fold Confusion Matrix ({best_model_name})")

    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            pct = cm_norm[i, j] * 100.0
            cnt = int(best_cm[i, j])
            txt_color = "white" if pct > 52.0 else "#0f172a"
            ax.text(j, i, f"{pct:.1f}%\n({cnt})", ha="center", va="center", color=txt_color, fontsize=7.2)

    fig.suptitle(
        "UCI 36-Subject sEMG Hand Gesture Benchmark (Strictly Subject-Independent GroupKFold)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_semg_benchmark(data_dir: str, out_dir: Path, epochs: int = 35, seed: int = 42) -> Dict[str, Any]:
    set_seed(seed)
    t0 = time.time()
    device = get_device(prefer_mps=True)
    print(f"[sEMG] Using compute device: {device}")

    dataset_root = ensure_uci_dataset(data_dir)
    print("[sEMG] Loading, verifying timestamps, filtering, and windowing all 36 subjects...")
    X, y, groups, meta = load_and_preprocess_semg(dataset_root)
    print(
        f"[sEMG] Loaded {meta['n_windows']} windows of shape {X.shape[1:]} across "
        f"{meta['n_subjects']} subjects | empirical logged rate={meta['empirical_logged_fs_mean_hz']} Hz "
        f"| resampled={meta['uniform_resample_fs_hz']} Hz"
    )

    print("[sEMG] Extracting Hudgins TD + db4 DWT features for classical ML baselines...")
    X_feat = extract_semg_feature_matrix(X, wavelet="db4", dwt_level=3, zc_threshold=1e-6, ssc_threshold=1e-6)
    print(f"[sEMG] Feature matrix shape: {X_feat.shape}")

    n_channels, n_samples = X.shape[1], X.shape[2]
    n_classes = len(GESTURE_LABELS)
    gkf = GroupKFold(n_splits=6)

    model_names = [
        "Hudgins+DWT + RF",
        "Hudgins+DWT + RBF-SVM",
        "Simple1DCNN",
        "DilatedTCN",
        "CNNBiGRU",
    ]
    fold_results: Dict[str, List[Dict[str, Any]]] = {m: [] for m in model_names}
    oof_preds: Dict[str, np.ndarray] = {m: np.zeros(len(y), dtype=np.int64) for m in model_names}

    param_counts = {
        "Hudgins+DWT + RF": None,
        "Hudgins+DWT + RBF-SVM": None,
        "Simple1DCNN": count_parameters(Simple1DCNN(n_channels, n_samples, n_classes)),
        "DilatedTCN": count_parameters(
            DilatedTCN(n_channels, n_samples, n_classes, hidden_channels=64, kernel_size=5, dilations=(1, 2, 4, 8))
        ),
        "CNNBiGRU": count_parameters(
            CNNBiGRU(n_channels, n_samples, n_classes, cnn_channels=64, gru_hidden=64, gru_layers=2)
        ),
    }

    for fold_idx, (tr_idx, te_idx) in enumerate(gkf.split(X, y, groups), start=1):
        tr_subjs = sorted(set(groups[tr_idx].tolist()))
        te_subjs = sorted(set(groups[te_idx].tolist()))
        assert set(tr_subjs).isdisjoint(set(te_subjs)), "Subject leakage detected!"
        print(f"\n[sEMG] Fold {fold_idx}/6 | Train subjs: {len(tr_subjs)} | Test subjs: {te_subjs}", flush=True)

        y_tr, y_te = y[tr_idx], y[te_idx]

        # 1. Hudgins+DWT + RandomForest (fit ONLY on training subjects)
        rf = RandomForestClassifier(n_estimators=300, max_features="sqrt", random_state=seed + fold_idx, n_jobs=-1)
        rf.fit(X_feat[tr_idx], y_tr)
        rf_prob = rf.predict_proba(X_feat[te_idx])
        rf_pred = np.argmax(rf_prob, axis=1)

        # 2. Hudgins+DWT + RBF-SVM (StandardScaler fit ONLY on training subjects)
        scaler = StandardScaler()
        Xf_tr = scaler.fit_transform(X_feat[tr_idx])
        Xf_te = scaler.transform(X_feat[te_idx])
        svm = SVC(kernel="rbf", C=5.0, gamma="scale", probability=True, random_state=seed + fold_idx)
        svm.fit(Xf_tr, y_tr)
        svm_prob = svm.predict_proba(Xf_te)
        svm_pred = np.argmax(svm_prob, axis=1)

        # 3. Simple1DCNN
        cnn = Simple1DCNN(n_channels, n_samples, n_classes, base_channels=32, dropout=0.3)
        cnn_pred, cnn_prob = train_and_eval_torch_model(
            cnn, X[tr_idx], y_tr, X[te_idx], device=device, epochs=epochs, batch_size=128, lr=2e-3, seed=seed + fold_idx
        )

        # 4. DilatedTCN
        tcn = DilatedTCN(
            n_channels, n_samples, n_classes, hidden_channels=64, kernel_size=5, dilations=(1, 2, 4, 8), dropout=0.3
        )
        tcn_pred, tcn_prob = train_and_eval_torch_model(
            tcn, X[tr_idx], y_tr, X[te_idx], device=device, epochs=epochs, batch_size=128, lr=2e-3, seed=seed + fold_idx
        )

        # 5. CNNBiGRU
        gru = CNNBiGRU(n_channels, n_samples, n_classes, cnn_channels=64, gru_hidden=64, gru_layers=2, dropout=0.3)
        gru_pred, gru_prob = train_and_eval_torch_model(
            gru, X[tr_idx], y_tr, X[te_idx], device=device, epochs=epochs, batch_size=128, lr=2e-3, seed=seed + fold_idx
        )

        preds_map = {
            "Hudgins+DWT + RF": (rf_pred, rf_prob),
            "Hudgins+DWT + RBF-SVM": (svm_pred, svm_prob),
            "Simple1DCNN": (cnn_pred, cnn_prob),
            "DilatedTCN": (tcn_pred, tcn_prob),
            "CNNBiGRU": (gru_pred, gru_prob),
        }

        for mname, (yp, ypr) in preds_map.items():
            oof_preds[mname][te_idx] = yp
            acc = float(accuracy_score(y_te, yp))
            mf1 = float(f1_score(y_te, yp, average="macro"))
            auc = float(roc_auc_score(y_te, ypr, multi_class="ovr", average="macro"))
            fold_results[mname].append(
                {
                    "fold": fold_idx,
                    "test_subjects": te_subjs,
                    "n_test_windows": int(len(te_idx)),
                    "accuracy": round(acc, 4),
                    "macro_f1": round(mf1, 4),
                    "roc_auc_ovr": round(auc, 4),
                }
            )
            print(f"  {mname:<24s} | Acc={acc*100:5.2f}% | Macro-F1={mf1*100:5.2f}% | AUC={auc*100:5.2f}%", flush=True)

    summary_rows = []
    for mname in model_names:
        accs = [r["accuracy"] for r in fold_results[mname]]
        f1s = [r["macro_f1"] for r in fold_results[mname]]
        aucs = [r["roc_auc_ovr"] for r in fold_results[mname]]
        cm = confusion_matrix(y, oof_preds[mname], labels=list(range(n_classes)))
        summary_rows.append(
            {
                "model": mname,
                "trainable_params": param_counts[mname],
                "accuracy_mean": round(float(np.mean(accs)), 4),
                "accuracy_std": round(float(np.std(accs)), 4),
                "macro_f1_mean": round(float(np.mean(f1s)), 4),
                "macro_f1_std": round(float(np.std(f1s)), 4),
                "roc_auc_ovr_mean": round(float(np.mean(aucs)), 4),
                "roc_auc_ovr_std": round(float(np.std(aucs)), 4),
                "oof_accuracy": round(float(accuracy_score(y, oof_preds[mname])), 4),
                "oof_macro_f1": round(float(f1_score(y, oof_preds[mname], average="macro")), 4),
                "confusion_matrix": cm.tolist(),
            }
        )

    best_row = max(summary_rows, key=lambda r: r["macro_f1_mean"])
    best_model = best_row["model"]
    best_cm = np.array(best_row["confusion_matrix"], dtype=np.int64)

    results_dir = out_dir / "results"
    figures_dir = out_dir / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "experiment": "UCI 36-Subject 8-Ch sEMG Hand Gesture Cross-Subject Decoding",
        "dataset": "UCI Machine Learning Repository #481 (Lobov et al., Sensors 2018)",
        "cv_protocol": "6-Fold Subject-Independent GroupKFold (30 train vs 6 unseen test subjects/fold)",
        "device": str(device),
        "torch_epochs": epochs,
        "seed": seed,
        "elapsed_seconds": round(time.time() - t0, 2),
        "gesture_labels": GESTURE_LABELS,
        "dataset_metadata": meta,
        "best_model": best_model,
        "summary": summary_rows,
        "folds": fold_results,
    }

    with open(results_dir / "semg_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    df_csv = pd.DataFrame(
        [
            {
                "model": r["model"],
                "trainable_params": r["trainable_params"] if r["trainable_params"] is not None else "N/A",
                "accuracy_mean": r["accuracy_mean"],
                "accuracy_std": r["accuracy_std"],
                "macro_f1_mean": r["macro_f1_mean"],
                "macro_f1_std": r["macro_f1_std"],
                "roc_auc_ovr_mean": r["roc_auc_ovr_mean"],
                "roc_auc_ovr_std": r["roc_auc_ovr_std"],
                "oof_accuracy": r["oof_accuracy"],
                "oof_macro_f1": r["oof_macro_f1"],
            }
            for r in summary_rows
        ]
    )
    df_csv.to_csv(results_dir / "semg_benchmark.csv", index=False)

    print("\n[sEMG] Generating publication-grade figures...")
    plot_semg_dsp_figure(dataset_root, figures_dir / "semg_dsp_envelope_and_psd.png")
    plot_semg_comparison_figure(
        summary_rows, best_model, best_cm, figures_dir / "semg_cross_subject_comparison.png"
    )
    print(f"[sEMG] Done in {payload['elapsed_seconds']}s. Best model: {best_model} "
          f"(Acc={best_row['accuracy_mean']*100:.2f}%, Macro-F1={best_row['macro_f1_mean']*100:.2f}%)")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run UCI 36-subject sEMG cross-subject benchmark.")
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT))
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_semg_benchmark(args.data_dir, Path(args.out_dir), epochs=args.epochs, seed=args.seed)


if __name__ == "__main__":
    main()
