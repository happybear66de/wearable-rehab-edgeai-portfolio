"""PhysioNet EEGBCI 20-Subject Motor Imagery Cross-Subject Decoding Benchmark.

Dataset:
    PhysioNet EEG Motor Movement/Imagery Dataset (EEGBCI, Schalk et al., 2004),
    loaded via ``mne.datasets.eegbci.load_data(..., update_path=False)``.
    Subjects 1..20, Runs [4, 8, 12] (Left Fist vs Right Fist imagined movement),
    64 channels, 160 Hz.

Protocol:
    - Per-run zero-phase DSP: 60 Hz IIR notch (Q=30) -> 8-30 Hz 4th-order Butterworth
      bandpass (mu + beta sensorimotor rhythms) -> Common Average Reference (CAR).
    - Epochs extracted strictly on [0.5 s, 3.5 s] post-cue (480 samples at 160 Hz)
      for T1 (Left Fist MI) vs T2 (Right Fist MI).
    - Evaluates 5-Fold Subject-Independent GroupKFold (16 train vs 4 unseen test
      subjects per fold) with strict train-only CSP & normalization fitting across 5 models:
      1. CSP (6 components) + LogisticRegression
      2. CSP (6 components) + RBF-SVM
      3. EEGNet (Lawhern et al., 2018)
      4. ShallowConvNet (Schirrmeister et al., 2017)
      5. DilatedTCN (multi-scale dilated 1D residual TCN)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from mne.decoding import CSP
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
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
    common_average_reference,
    compute_dwt_subband_energies,
    notch_filter,
    summarize_filter_attenuation_db,
)
from src.models import DilatedTCN, EEGNet, ShallowConvNet, count_parameters

DEFAULT_DATA_DIR = os.environ.get(
    "BIOSIGNAL_DATA_DIR",
    str(Path(__file__).resolve().parents[1] / "data"),
)
CLASS_LABELS = ["Left Fist MI (T1)", "Right Fist MI (T2)"]
MI_RUNS = [4, 8, 12]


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


def load_and_preprocess_eeg(
    data_dir: str,
    subjects: List[int],
    runs: List[int] = MI_RUNS,
    lowcut: float = 8.0,
    highcut: float = 30.0,
    notch_freq: float = 60.0,
    tmin: float = 0.5,
    tmax: float = 3.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any], Dict[str, Any]]:
    """Download, filter, CAR-reference, and epoch PhysioNet EEGBCI motor imagery data."""
    mne.set_log_level("WARNING")
    Path(data_dir).mkdir(parents=True, exist_ok=True)

    epochs_list: List[np.ndarray] = []
    labels_list: List[int] = []
    groups_list: List[int] = []

    ch_names_ref: List[str] = []
    fs_ref: float = 160.0
    sample_raw_for_plot: Dict[str, Any] = {}

    for subj in subjects:
        edf_paths = mne.datasets.eegbci.load_data(
            subj, runs, path=data_dir, update_path=False, verbose=False
        )
        for run_idx, fpath in enumerate(edf_paths):
            raw = mne.io.read_raw_edf(fpath, preload=True, verbose=False)
            mne.datasets.eegbci.standardize(raw)

            fs = float(raw.info["sfreq"])
            if abs(fs - 160.0) > 1e-3:
                raw.resample(160.0, verbose=False)
                fs = 160.0

            if not ch_names_ref:
                ch_names_ref = list(raw.ch_names)
                fs_ref = fs

            # Raw data in microvolts (uV) for clean numerical scale
            raw_uv = raw.get_data() * 1e6  # (64, T)

            # Zero-phase DSP pipeline applied to continuous run before epoching
            notched = notch_filter(raw_uv, notch_freq=notch_freq, fs=fs, quality_factor=30.0, axis=-1)
            bandpassed = butter_bandpass_filter(
                notched, lowcut=lowcut, highcut=highcut, fs=fs, order=4, axis=-1
            )
            car_data = common_average_reference(bandpassed, channel_axis=0)

            if subj == subjects[0] and run_idx == 0:
                sample_raw_for_plot = {
                    "subject": subj,
                    "run": runs[run_idx],
                    "fs": fs,
                    "ch_names": ch_names_ref,
                    "raw_uv": raw_uv.copy(),
                    "filtered_uv": car_data.copy(),
                }

            events, event_id = mne.events_from_annotations(raw, verbose=False)
            t1_code = event_id.get("T1")
            t2_code = event_id.get("T2")
            if t1_code is None or t2_code is None:
                continue

            start_off = int(round(tmin * fs))
            win_len = int(round((tmax - tmin) * fs))  # 480 samples for 3.0s at 160 Hz
            n_total = car_data.shape[1]

            for ev_sample, _, ev_code in events:
                if ev_code == t1_code:
                    lbl = 0
                elif ev_code == t2_code:
                    lbl = 1
                else:
                    continue
                s = int(ev_sample) + start_off
                e = s + win_len
                if s >= 0 and e <= n_total:
                    epochs_list.append(car_data[:, s:e].astype(np.float32))
                    labels_list.append(lbl)
                    groups_list.append(subj)

    X = np.stack(epochs_list, axis=0)  # (N_trials, 64, 480)
    y = np.asarray(labels_list, dtype=np.int64)
    groups = np.asarray(groups_list, dtype=np.int64)

    # Measure empirical 60 Hz notch+bandpass suppression per channel (mean across 64 ch)
    ch_attens = [
        summarize_filter_attenuation_db(
            sample_raw_for_plot["raw_uv"][ch],
            sample_raw_for_plot["filtered_uv"][ch],
            target_freq=60.0,
            fs=fs_ref,
        )
        for ch in range(sample_raw_for_plot["raw_uv"].shape[0])
    ]
    att_60_db = float(np.mean(ch_attens))

    meta = {
        "n_subjects": len(subjects),
        "subject_ids": subjects,
        "runs": runs,
        "fs_hz": fs_ref,
        "n_channels": int(X.shape[1]),
        "epoch_window_s": [tmin, tmax],
        "n_samples_per_epoch": int(X.shape[2]),
        "notch_freq_hz": notch_freq,
        "bandpass_hz": [lowcut, highcut],
        "spatial_reference": "Common Average Reference (CAR)",
        "n_trials_total": int(X.shape[0]),
        "n_trials_left_fist": int(np.sum(y == 0)),
        "n_trials_right_fist": int(np.sum(y == 1)),
        "sample_s001_r04_60hz_suppression_db": round(float(att_60_db), 2),
        "c3_index": ch_names_ref.index("C3") if "C3" in ch_names_ref else None,
        "c4_index": ch_names_ref.index("C4") if "C4" in ch_names_ref else None,
    }
    return X, y, groups, meta, sample_raw_for_plot


def train_and_eval_eeg_torch(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    device: torch.device,
    epochs: int = 80,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Train a PyTorch EEG decoder strictly on training subjects (zero test leakage)."""
    set_seed(seed)
    model = model.to(device)

    # Fit per-channel normalization ONLY on training fold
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
        for start in range(0, len(X_te_norm), 128):
            xb = torch.from_numpy(X_te_norm[start : start + 128]).to(device)
            logits = model(xb)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            probs_list.append(probs)

    y_prob = np.vstack(probs_list)
    y_pred = np.argmax(y_prob, axis=1)
    return y_pred, y_prob


def plot_eeg_dsp_figure(
    sample_data: Dict[str, Any],
    X_epochs: np.ndarray,
    y_epochs: np.ndarray,
    meta: Dict[str, Any],
    out_path: Path,
) -> None:
    """Generate 3-panel publication figure: PSD notch/bandpass, C3/C4 mu-beta PSD, DWT energy."""
    fs = sample_data["fs"]
    raw_uv = sample_data["raw_uv"]
    flt_uv = sample_data["filtered_uv"]
    c3_idx = meta["c3_index"]
    c4_idx = meta["c4_index"]

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=300)

    # Panel A: 64-ch Mean PSD (Raw vs 60 Hz Notch + 8-30 Hz BP + CAR)
    ax = axes[0]
    f_raw, P_raw = welch(raw_uv, fs=fs, nperseg=512, axis=-1)
    f_flt, P_flt = welch(flt_uv, fs=fs, nperseg=512, axis=-1)
    psd_raw_db = 10.0 * np.log10(P_raw.mean(axis=0) + 1e-12)
    psd_flt_db = 10.0 * np.log10(P_flt.mean(axis=0) + 1e-12)

    ax.plot(f_raw, psd_raw_db, color="#64748b", linewidth=1.4, linestyle="--", label="Raw 64-ch EEG")
    ax.plot(f_flt, psd_flt_db, color="#1d4ed8", linewidth=1.8, label="60 Hz Notch + 8–30 Hz BP + CAR")
    ax.axvspan(8, 30, color="#dbeafe", alpha=0.45, label="Mu/Beta Band (8–30 Hz)")
    ax.axvline(60.0, color="#dc2626", linestyle=":", linewidth=1.5, label="60 Hz US Mains Notch")
    ax.set_xlim(0, 80)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Mean PSD (dB rel. µV²/Hz)")
    ax.set_title("A. 64-Ch Mean PSD (Subject 01, Run 04)")
    ax.legend(loc="lower left", fontsize=8, framealpha=0.92)
    ax.grid(alpha=0.3, linestyle="--")

    # Panel B: Grand-average C3 vs C4 mu/beta PSD across Left vs Right MI epochs
    ax = axes[1]
    left_ep = X_epochs[y_epochs == 0]
    right_ep = X_epochs[y_epochs == 1]

    f_ep, P_c3_L = welch(left_ep[:, c3_idx, :], fs=fs, nperseg=256, axis=-1)
    _, P_c4_L = welch(left_ep[:, c4_idx, :], fs=fs, nperseg=256, axis=-1)
    _, P_c3_R = welch(right_ep[:, c3_idx, :], fs=fs, nperseg=256, axis=-1)
    _, P_c4_R = welch(right_ep[:, c4_idx, :], fs=fs, nperseg=256, axis=-1)

    ax.plot(f_ep, 10 * np.log10(P_c3_L.mean(axis=0) + 1e-12), color="#2563eb", lw=1.8, label="C3 — Left MI")
    ax.plot(f_ep, 10 * np.log10(P_c3_R.mean(axis=0) + 1e-12), color="#2563eb", lw=1.6, ls="--", label="C3 — Right MI")
    ax.plot(f_ep, 10 * np.log10(P_c4_L.mean(axis=0) + 1e-12), color="#dc2626", lw=1.8, label="C4 — Left MI")
    ax.plot(f_ep, 10 * np.log10(P_c4_R.mean(axis=0) + 1e-12), color="#dc2626", lw=1.6, ls="--", label="C4 — Right MI")
    ax.axvspan(8, 13, color="#fef3c7", alpha=0.55, label="Mu (8–13 Hz)")
    ax.axvspan(13, 30, color="#e0e7ff", alpha=0.35, label="Beta (13–30 Hz)")
    ax.set_xlim(5, 36)
    ax.set_ylim(-24, 12)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Grand-Avg PSD (dB rel. µV²/Hz)")
    ax.set_title("B. Motor Cortex C3 / C4 Mu-Beta Spectrum (20 Subjects)")
    ax.legend(loc="lower left", fontsize=7.5, ncol=2, framealpha=0.92)
    ax.grid(alpha=0.3, linestyle="--")

    # Panel C: 4-level db4 DWT relative sub-band energy (Raw vs Filtered)
    ax = axes[2]
    band_names, e_raw = compute_dwt_subband_energies(raw_uv, wavelet="db4", level=4, axis=-1)
    _, e_flt = compute_dwt_subband_energies(flt_uv, wavelet="db4", level=4, axis=-1)

    rel_raw = (e_raw.mean(axis=1) / np.sum(e_raw.mean(axis=1))) * 100.0
    rel_flt = (e_flt.mean(axis=1) / np.sum(e_flt.mean(axis=1))) * 100.0
    band_labels = [
        "cA4\n(0–5 Hz)",
        "cD4\n(5–10 Hz)",
        "cD3\n(10–20 Hz)",
        "cD2\n(20–40 Hz)",
        "cD1\n(40–80 Hz)",
    ]
    x = np.arange(len(band_names))
    w = 0.36
    ax.bar(x - w / 2, rel_raw, width=w, color="#94a3b8", label="Raw EEG")
    ax.bar(x + w / 2, rel_flt, width=w, color="#0d9488", label="Filtered + CAR EEG")
    for idx_b in range(len(band_names)):
        ax.text(x[idx_b] + w / 2, rel_flt[idx_b] + 1.2, f"{rel_flt[idx_b]:.1f}%", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(band_labels, fontsize=8.5)
    ax.set_ylim(0, max(rel_raw.max(), rel_flt.max()) + 14)
    ax.set_ylabel("Relative Sub-Band Energy (%)")
    ax.set_title("C. 4-Level Daubechies-4 (db4) DWT Energy")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.92)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    fig.suptitle(
        "PhysioNet EEGBCI Motor Imagery DSP Pipeline (60 Hz Notch + 8–30 Hz Bandpass + CAR + DWT)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_eeg_comparison_figure(
    summary_rows: List[Dict[str, Any]],
    best_model_name: str,
    best_cm: np.ndarray,
    out_path: Path,
) -> None:
    """Generate 2-panel benchmark figure: 5-fold Accuracy/ROC-AUC bars + best 2x2 confusion matrix."""
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0), dpi=300, gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Panel A: Grouped bar chart (Accuracy & ROC-AUC with ±std)
    ax = axes[0]
    names = [r["model"] for r in summary_rows]
    acc_m = [r["accuracy_mean"] * 100.0 for r in summary_rows]
    acc_s = [r["accuracy_std"] * 100.0 for r in summary_rows]
    auc_m = [r["roc_auc_mean"] * 100.0 for r in summary_rows]
    auc_s = [r["roc_auc_std"] * 100.0 for r in summary_rows]

    x = np.arange(len(names))
    w = 0.36
    b1 = ax.bar(x - w / 2, acc_m, width=w, yerr=acc_s, capsize=4, color="#2563eb", alpha=0.9, label="Accuracy (%)")
    b2 = ax.bar(x + w / 2, auc_m, width=w, yerr=auc_s, capsize=4, color="#7c3aed", alpha=0.9, label="ROC-AUC (%)")
    ax.axhline(50.0, color="#dc2626", linestyle="--", linewidth=1.2, label="Binary Chance (50.0%)")

    for bars, errs in ((b1, acc_s), (b2, auc_s)):
        for bar, err in zip(bars, errs):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + err + 1.2,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylim(30, 102)
    ax.set_ylabel("Cross-Subject Score (%)")
    ax.set_title("A. 5-Fold Subject-Independent MI Decoding (20 Subjects)")
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.95)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    # Panel B: Normalized 2x2 out-of-fold confusion matrix
    ax = axes[1]
    cm_norm = best_cm.astype(np.float64) / np.maximum(best_cm.sum(axis=1, keepdims=True), 1)
    im = ax.imshow(cm_norm * 100.0, cmap="Blues", vmin=0.0, vmax=100.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Recall (%)")

    short_labels = ["Left Fist (T1)", "Right Fist (T2)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(short_labels)
    ax.set_yticklabels(short_labels)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(f"B. Out-of-Fold Confusion Matrix ({best_model_name})")

    for i in range(2):
        for j in range(2):
            pct = cm_norm[i, j] * 100.0
            cnt = int(best_cm[i, j])
            txt_color = "white" if pct > 55.0 else "#0f172a"
            ax.text(j, i, f"{pct:.1f}%\n({cnt} trials)", ha="center", va="center", color=txt_color, fontsize=10, fontweight="bold")

    fig.suptitle(
        "PhysioNet EEGBCI Left vs Right Motor Imagery Benchmark (Strictly Subject-Independent GroupKFold)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_eeg_benchmark(data_dir: str, out_dir: Path, epochs: int = 45, seed: int = 42) -> Dict[str, Any]:
    set_seed(seed)
    t0 = time.time()
    device = get_device(prefer_mps=True)
    print(f"[EEG] Using compute device: {device}")

    subjects = list(range(1, 21))
    print(f"[EEG] Loading and preprocessing PhysioNet EEGBCI subjects 1..20, runs {MI_RUNS}...")
    X, y, groups, meta, sample_plot_data = load_and_preprocess_eeg(data_dir, subjects=subjects)
    print(
        f"[EEG] Loaded {meta['n_trials_total']} epochs of shape {X.shape[1:]} "
        f"(Left={meta['n_trials_left_fist']}, Right={meta['n_trials_right_fist']})"
    )

    n_channels, n_samples = X.shape[1], X.shape[2]
    n_classes = 2
    gkf = GroupKFold(n_splits=5)

    model_names = [
        "CSP + LogReg",
        "CSP + RBF-SVM",
        "EEGNet",
        "ShallowConvNet",
        "DilatedTCN",
    ]
    fold_results: Dict[str, List[Dict[str, Any]]] = {m: [] for m in model_names}
    oof_preds: Dict[str, np.ndarray] = {m: np.zeros(len(y), dtype=np.int64) for m in model_names}
    oof_probs: Dict[str, np.ndarray] = {m: np.zeros(len(y), dtype=np.float64) for m in model_names}

    param_counts = {
        "CSP + LogReg": None,
        "CSP + RBF-SVM": None,
        "EEGNet": count_parameters(EEGNet(n_channels, n_samples, n_classes, F1=8, D=2, F2=16, kern_length=64)),
        "ShallowConvNet": count_parameters(ShallowConvNet(n_channels, n_samples, n_classes)),
        "DilatedTCN": count_parameters(
            DilatedTCN(n_channels, n_samples, n_classes, hidden_channels=48, kernel_size=7, dilations=(1, 2, 4, 8))
        ),
    }

    # On Apple Silicon MPS, ShallowConvNet's wide 2D temporal kernel (1x25 over 64 ch)
    # executes ~2.5x faster on multi-threaded CPU than MPS Metal fallback.
    if device.type == "mps":
        torch.set_num_threads(min(8, max(4, torch.get_num_threads() * 2)))
    shallow_device = torch.device("cpu") if device.type == "mps" else device

    for fold_idx, (tr_idx, te_idx) in enumerate(gkf.split(X, y, groups), start=1):
        tr_subjs = sorted(set(groups[tr_idx].tolist()))
        te_subjs = sorted(set(groups[te_idx].tolist()))
        assert set(tr_subjs).isdisjoint(set(te_subjs)), "Subject leakage detected!"
        print(f"\n[EEG] Fold {fold_idx}/5 | Train subjs: {len(tr_subjs)} | Test subjs: {te_subjs}", flush=True)

        y_tr, y_te = y[tr_idx], y[te_idx]

        # 1 & 2. CSP (6 components) fit STRICTLY on training subjects (float64 required by MNE CSP)
        csp = CSP(n_components=6, reg="ledoit_wolf", log=True, norm_trace=False)
        X_tr_csp = csp.fit_transform(X[tr_idx].astype(np.float64), y_tr)
        X_te_csp = csp.transform(X[te_idx].astype(np.float64))

        scaler = StandardScaler()
        X_tr_csp_s = scaler.fit_transform(X_tr_csp)
        X_te_csp_s = scaler.transform(X_te_csp)

        lr_clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed + fold_idx)
        lr_clf.fit(X_tr_csp_s, y_tr)
        lr_prob = lr_clf.predict_proba(X_te_csp_s)
        lr_pred = np.argmax(lr_prob, axis=1)

        svm_clf = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=seed + fold_idx)
        svm_clf.fit(X_tr_csp_s, y_tr)
        svm_prob = svm_clf.predict_proba(X_te_csp_s)
        svm_pred = np.argmax(svm_prob, axis=1)

        # 3. EEGNet (Lawhern et al., 2018)
        eegnet = EEGNet(
            n_channels, n_samples, n_classes, F1=8, D=2, F2=16, kern_length=64, sep_kern_length=16, dropout=0.5
        )
        en_pred, en_prob = train_and_eval_eeg_torch(
            eegnet, X[tr_idx], y_tr, X[te_idx], device=device, epochs=epochs, batch_size=64, lr=2e-3, weight_decay=1e-2, seed=seed + fold_idx
        )

        # 4. ShallowConvNet (Schirrmeister et al., 2017)
        shallow = ShallowConvNet(
            n_channels, n_samples, n_classes, n_filters_time=40, n_filters_spat=40, filter_time_length=25, pool_time_length=75, pool_time_stride=15, dropout=0.5
        )
        sh_pred, sh_prob = train_and_eval_eeg_torch(
            shallow, X[tr_idx], y_tr, X[te_idx], device=shallow_device, epochs=min(epochs, 35), batch_size=64, lr=2e-3, weight_decay=1e-2, seed=seed + fold_idx
        )

        # 5. DilatedTCN
        tcn = DilatedTCN(
            n_channels, n_samples, n_classes, hidden_channels=48, kernel_size=7, dilations=(1, 2, 4, 8), dropout=0.4
        )
        tcn_pred, tcn_prob = train_and_eval_eeg_torch(
            tcn, X[tr_idx], y_tr, X[te_idx], device=device, epochs=epochs, batch_size=64, lr=1.5e-3, weight_decay=2e-2, seed=seed + fold_idx
        )

        preds_map = {
            "CSP + LogReg": (lr_pred, lr_prob),
            "CSP + RBF-SVM": (svm_pred, svm_prob),
            "EEGNet": (en_pred, en_prob),
            "ShallowConvNet": (sh_pred, sh_prob),
            "DilatedTCN": (tcn_pred, tcn_prob),
        }

        for mname, (yp, ypr) in preds_map.items():
            oof_preds[mname][te_idx] = yp
            oof_probs[mname][te_idx] = ypr[:, 1]
            acc = float(accuracy_score(y_te, yp))
            mf1 = float(f1_score(y_te, yp, average="macro"))
            auc = float(roc_auc_score(y_te, ypr[:, 1]))
            fold_results[mname].append(
                {
                    "fold": fold_idx,
                    "test_subjects": te_subjs,
                    "n_test_trials": int(len(te_idx)),
                    "accuracy": round(acc, 4),
                    "macro_f1": round(mf1, 4),
                    "roc_auc": round(auc, 4),
                }
            )
            print(f"  {mname:<18s} | Acc={acc*100:5.2f}% | Macro-F1={mf1*100:5.2f}% | AUC={auc*100:5.2f}%", flush=True)

    summary_rows = []
    for mname in model_names:
        accs = [r["accuracy"] for r in fold_results[mname]]
        f1s = [r["macro_f1"] for r in fold_results[mname]]
        aucs = [r["roc_auc"] for r in fold_results[mname]]
        cm = confusion_matrix(y, oof_preds[mname], labels=[0, 1])
        summary_rows.append(
            {
                "model": mname,
                "trainable_params": param_counts[mname],
                "accuracy_mean": round(float(np.mean(accs)), 4),
                "accuracy_std": round(float(np.std(accs)), 4),
                "macro_f1_mean": round(float(np.mean(f1s)), 4),
                "macro_f1_std": round(float(np.std(f1s)), 4),
                "roc_auc_mean": round(float(np.mean(aucs)), 4),
                "roc_auc_std": round(float(np.std(aucs)), 4),
                "oof_accuracy": round(float(accuracy_score(y, oof_preds[mname])), 4),
                "oof_roc_auc": round(float(roc_auc_score(y, oof_probs[mname])), 4),
                "confusion_matrix": cm.tolist(),
            }
        )

    best_row = max(summary_rows, key=lambda r: r["accuracy_mean"])
    best_model = best_row["model"]
    best_cm = np.array(best_row["confusion_matrix"], dtype=np.int64)

    results_dir = out_dir / "results"
    figures_dir = out_dir / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "experiment": "PhysioNet EEGBCI 20-Subject Left vs Right Motor Imagery Cross-Subject Decoding",
        "dataset": "PhysioNet EEGBCI Motor Movement/Imagery Database (Subjects 1-20, Runs 4/8/12)",
        "cv_protocol": "5-Fold Subject-Independent GroupKFold (16 train vs 4 unseen test subjects/fold)",
        "device": str(device),
        "torch_epochs": epochs,
        "seed": seed,
        "elapsed_seconds": round(time.time() - t0, 2),
        "class_labels": CLASS_LABELS,
        "dataset_metadata": meta,
        "best_model": best_model,
        "summary": summary_rows,
        "folds": fold_results,
    }

    with open(results_dir / "eeg_benchmark.json", "w", encoding="utf-8") as f:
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
                "roc_auc_mean": r["roc_auc_mean"],
                "roc_auc_std": r["roc_auc_std"],
                "oof_accuracy": r["oof_accuracy"],
                "oof_roc_auc": r["oof_roc_auc"],
            }
            for r in summary_rows
        ]
    )
    df_csv.to_csv(results_dir / "eeg_benchmark.csv", index=False)

    print("\n[EEG] Generating publication-grade figures...")
    plot_eeg_dsp_figure(sample_plot_data, X, y, meta, figures_dir / "eeg_dsp_psd_and_dwt.png")
    plot_eeg_comparison_figure(
        summary_rows, best_model, best_cm, figures_dir / "eeg_cross_subject_comparison.png"
    )
    print(f"[EEG] Done in {payload['elapsed_seconds']}s. Best model: {best_model} "
          f"(Acc={best_row['accuracy_mean']*100:.2f}%, AUC={best_row['roc_auc_mean']*100:.2f}%)")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PhysioNet EEGBCI cross-subject benchmark.")
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT))
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_eeg_benchmark(args.data_dir, Path(args.out_dir), epochs=args.epochs, seed=args.seed)


if __name__ == "__main__":
    main()
