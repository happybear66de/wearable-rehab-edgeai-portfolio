"""Generate 4 publication-grade 300-DPI figures from verified JSON results:

  1. figures/fig1_uci278_audit_and_trajectories.png
     - Panel A: UCI #278 forensic goniometer polarity audit (Raw vs Canonicalized) + 60 Hz notch PSD
     - Panel B: Unseen Healthy subject continuous knee-angle tracking (Goniometer GT vs Causal TCN vs Ridge)
     - Panel C: Unseen Knee-Pathology subject continuous knee-angle tracking (Goniometer GT vs Causal TCN vs Ridge)
  2. figures/fig2_knee_model_and_ablations.png
     - Panel A: 5-Model Cross-Subject Comparison (RMSE & Pearson r, 22 subjects 5-fold GroupKFold)
     - Panel B: Causal Sliding Window Length Ablation (250 ms vs 500 ms vs 1000 ms)
     - Panel C: Lower-Limb Muscle Channel Dropout Ablation (4-ch vs 2-ch vs 1-ch)
     - Panel D: Clinical Domain Shift Matrix (Healthy N=11 <-> Knee Pathology A=11)
  3. figures/fig3_hugadb_sparse_imu_and_misalignment.png
     - Panel A: Sparse Lower-Limb IMU Placement Ablation (6 -> 3 -> 2 -> 1 IMU + EMG, 18 subjects 6-fold GroupKFold)
     - Panel B: 3D SO(3) Mounting Misalignment Robustness (0°..20°: Raw vs SO(3)-Aug vs Gravity-Invariant vs Hybrid)
     - Panel C: Indoor Ferromagnetic Yaw Disturbance (0°..180°: 9-Axis Heading Proxy vs Mag-Free 6-Axis)
  4. figures/fig4_causal_tcn_quantization_and_latency.png
     - Panel A: Causal Impulse-Response Verification (exact 0.0 pre-pulse response -> zero future leakage)
     - Panel B: FP32 vs Static INT8 QDQ ONNX Unseen-Subject Parity Scatter & Error Distribution
     - Panel C: Edge Footprint, MACs, and Single-Thread Host ORT Latency Summary
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from src.download_and_audit import load_uci278_dataset
from src.dsp_and_features import causal_filter_emg

# Publication-grade typography & colorblind-safe Okabe-Ito inspired palette
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

PALETTE = {
    "navy": "#1B3B6F",
    "teal": "#008080",
    "orange": "#D95F02",
    "purple": "#7570B3",
    "crimson": "#C0392B",
    "green": "#2E8B57",
    "slate": "#5A6B7C",
    "gold": "#C49102",
}


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_fig1_audit_and_trajectories(out_dir: str, data_dir: str) -> str:
    audit = load_json(os.path.join(out_dir, "results", "dataset_audit.json"))["uci278"]
    bench = load_json(os.path.join(out_dir, "results", "knee_regression_benchmark.json"))
    records, _ = load_uci278_dataset(data_dir, deduplicate=True)

    # Pick 1Npie.txt (highest 60 Hz SNR = 17.8x) to show real causal 60 Hz notch + 20-450 Hz BP PSD
    rec_psd = next(r for r in records if r.filename == "1Npie.txt")
    f_raw, p_raw = signal.welch(rec_psd.emg[:, 0], fs=1000.0, nperseg=2048)
    emg_bp, _ = causal_filter_emg(rec_psd.emg, fs=1000.0)
    f_flt, p_flt = signal.welch(emg_bp[:, 0], fs=1000.0, nperseg=2048)

    fig = plt.figure(figsize=(13.5, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.08], hspace=0.38, wspace=0.26)

    # Panel A1 (top-left): Real 60 Hz Causal Notch + 20-450 Hz BP PSD on 1Npie.txt
    ax_a1 = fig.add_subplot(gs[0, 0])
    ax_a1.semilogy(f_raw, p_raw + 1e-12, color=PALETTE["slate"], alpha=0.8, lw=1.2, label="Raw sEMG (RF, 1Npie)")
    ax_a1.semilogy(f_flt, p_flt + 1e-12, color=PALETTE["teal"], lw=1.4, label="Causal 60 Hz Notch + 20–450 Hz BP")
    ax_a1.axvline(60.0, color=PALETTE["crimson"], ls=":", lw=1.2, label="60 Hz Colombia Mains")
    ax_a1.set_xlim(0, 500)
    ax_a1.set_ylim(1e-11, 1e-4)
    ax_a1.set_xlabel("Frequency (Hz)")
    ax_a1.set_ylabel("PSD (mV²/Hz)")
    ax_a1.set_title("A. Causal DSP PSD Verification (Real 1Npie RF Channel)")
    ax_a1.legend(loc="lower left", frameon=True, framealpha=0.92)

    # Panel A2 (top-right): Forensic Electrogoniometer Polarity Audit across all 66 raw files
    ax_a2 = fig.add_subplot(gs[0, 1])
    per_file = audit["per_file_audit"]
    raw_mins = [m["fx_raw_min_deg"] for m in per_file]
    raw_maxs = [m["fx_raw_max_deg"] for m in per_file]
    flipped_flags = [m["polarity_flipped"] for m in per_file]
    canon_mins = [m["fx_canon_min_deg"] for m in per_file]
    canon_maxs = [m["fx_canon_max_deg"] for m in per_file]

    idx_pos = [i for i, fl in enumerate(flipped_flags) if not fl]
    idx_neg = [i for i, fl in enumerate(flipped_flags) if fl]
    ax_a2.scatter(
        [raw_mins[i] for i in idx_pos], [raw_maxs[i] for i in idx_pos],
        c=PALETTE["navy"], alpha=0.75, s=34, label=f"Raw Positive Polarity (n={len(idx_pos)})"
    )
    ax_a2.scatter(
        [raw_mins[i] for i in idx_neg], [raw_maxs[i] for i in idx_neg],
        c=PALETTE["crimson"], marker="x", s=44, lw=1.6, label=f"Raw Inverted Polarity (n={len(idx_neg)})"
    )
    ax_a2.scatter(
        [canon_mins[i] for i in idx_neg], [canon_maxs[i] for i in idx_neg],
        facecolors="none", edgecolors=PALETTE["green"], s=58, lw=1.3,
        label="After Anatomical Sign Canonicalization"
    )
    ax_a2.axhline(0, color="black", lw=0.7, alpha=0.5)
    ax_a2.axvline(0, color="black", lw=0.7, alpha=0.5)
    ax_a2.set_xlabel("Recording Min Knee Angle (°)")
    ax_a2.set_ylabel("Recording Max Knee Angle (°)")
    ax_a2.set_title("B. UCI #278 Forensic Goniometer Polarity Audit (66 Files)")
    ax_a2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.0)

    # Panel C (bottom-left): Unseen Healthy Subject Trajectory
    ex_h = bench["example_trajectories"]["healthy_sen"]
    ax_c = fig.add_subplot(gs[1, 0])
    t_h = np.asarray(ex_h["times_s"])
    t_h = t_h - t_h[0]
    ax_c.plot(t_h, ex_h["y_true_deg"], color="black", lw=1.8, label="Electrogoniometer GT")
    ax_c.plot(
        t_h, ex_h["y_pred_tcn_deg"], color=PALETTE["teal"], lw=1.5, alpha=0.92,
        label=f"Causal DS-TCN (r={ex_h['tcn_metrics']['pearson_r']:.3f}, RMSE={ex_h['tcn_metrics']['rmse_deg']:.1f}°)"
    )
    ax_c.plot(
        t_h, ex_h["y_pred_ridge_deg"], color=PALETTE["orange"], lw=1.1, ls="--", alpha=0.8,
        label=f"Causal Ridge (r={ex_h['ridge_metrics']['pearson_r']:.3f}, RMSE={ex_h['ridge_metrics']['rmse_deg']:.1f}°)"
    )
    ax_c.set_ylim(min(ex_h["y_pred_ridge_deg"]) - 8, max(ex_h["y_true_deg"]) + 34)
    ax_c.set_xlabel("Time (s)")
    ax_c.set_ylabel("Knee Flexion Angle (°)")
    ax_c.set_title(f"C. Unseen Healthy Subject ({ex_h['subject_id']} — Seated Leg Extension)")
    ax_c.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.0)

    # Panel D (bottom-right): Unseen Knee-Pathology Subject Trajectory
    ex_p = bench["example_trajectories"]["pathology_pie"]
    ax_d = fig.add_subplot(gs[1, 1])
    t_p = np.asarray(ex_p["times_s"])
    t_p = t_p - t_p[0]
    ax_d.plot(t_p, ex_p["y_true_deg"], color="black", lw=1.8, label="Electrogoniometer GT")
    ax_d.plot(
        t_p, ex_p["y_pred_tcn_deg"], color=PALETTE["crimson"], lw=1.5, alpha=0.92,
        label=f"Causal DS-TCN (r={ex_p['tcn_metrics']['pearson_r']:.3f}, RMSE={ex_p['tcn_metrics']['rmse_deg']:.1f}°)"
    )
    ax_d.plot(
        t_p, ex_p["y_pred_ridge_deg"], color=PALETTE["orange"], lw=1.1, ls="--", alpha=0.8,
        label=f"Causal Ridge (r={ex_p['ridge_metrics']['pearson_r']:.3f}, RMSE={ex_p['ridge_metrics']['rmse_deg']:.1f}°)"
    )
    ax_d.set_ylim(-6, max(max(ex_p["y_true_deg"]), max(ex_p["y_pred_tcn_deg"])) + 36)
    ax_d.set_xlabel("Time (s)")
    ax_d.set_ylabel("Knee Flexion Angle (°)")
    ax_d.set_title(f"D. Unseen Knee-Pathology Subject ({ex_p['subject_id']} — Standing Flexion)")
    ax_d.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.0)

    fig.suptitle(
        "UCI #278 Lower-Limb sEMG Forensic Audit & Zero-Calibration Continuous Knee-Angle Tracking",
        fontsize=12.2, fontweight="bold", y=0.985,
    )
    out_path = os.path.join(out_dir, "figures", "fig1_uci278_audit_and_trajectories.png")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_fig2_models_and_ablations(out_dir: str) -> str:
    bench = load_json(os.path.join(out_dir, "results", "knee_regression_benchmark.json"))
    ab = load_json(os.path.join(out_dir, "results", "knee_ablations.json"))

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.8))
    plt.subplots_adjust(hspace=0.40, wspace=0.34)

    # Panel A: 5-Model Cross-Subject Comparison (RMSE bars + Pearson r secondary markers)
    ax = axes[0, 0]
    order = ["Ridge", "RandomForest", "Simple1DCNN", "CausalDepthwiseSepTCN", "BiGRU"]
    short_names = ["Ridge\n(Causal)", "RF\n(Causal)", "1D-CNN\n(Non-Causal)", "Causal\nDS-TCN", "BiGRU\n(Non-Causal)"]
    rmses = [bench["models"][m]["rmse_mean"] for m in order]
    rmse_stds = [bench["models"][m]["rmse_std"] for m in order]
    rs = [bench["models"][m]["pearson_r_mean"] for m in order]
    colors = [PALETTE["slate"], PALETTE["purple"], PALETTE["gold"], PALETTE["teal"], PALETTE["navy"]]

    x = np.arange(len(order))
    bars = ax.bar(x, rmses, yerr=rmse_stds, capsize=4, width=0.56, color=colors, alpha=0.88, edgecolor="black", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.3)
    ax.set_ylabel("Cross-Subject RMSE (°)  [Lower = Better]")
    ax.set_ylim(0, max(rmses) + max(rmse_stds) + 7.5)
    ax.set_title("A. 22-Subject 5-Fold GroupKFold Model Comparison")
    for b, rv, r_val in zip(bars, rmses, rs):
        ax.text(
            b.get_x() + b.get_width() / 2.0, rv + 2.8,
            f"{rv:.1f}°\n(r={r_val:.2f})",
            ha="center", va="bottom", fontsize=7.8, fontweight="bold",
        )

    # Panel B: Causal Window Length Ablation (250 vs 500 vs 1000 ms)
    ax = axes[0, 1]
    win_keys = ["250ms", "500ms", "1000ms"]
    win_vals = [250, 500, 1000]
    tcn_rmse = [ab["causal_window_ablation"][k]["CausalDepthwiseSepTCN"]["rmse_mean"] for k in win_keys]
    tcn_std = [ab["causal_window_ablation"][k]["CausalDepthwiseSepTCN"]["rmse_std"] for k in win_keys]
    tcn_r = [ab["causal_window_ablation"][k]["CausalDepthwiseSepTCN"]["pearson_r_mean"] for k in win_keys]
    rdg_rmse = [ab["causal_window_ablation"][k]["Ridge"]["rmse_mean"] for k in win_keys]
    rdg_r = [ab["causal_window_ablation"][k]["Ridge"]["pearson_r_mean"] for k in win_keys]

    ax.errorbar(win_vals, tcn_rmse, yerr=tcn_std, marker="o", ms=7, lw=2.0, capsize=4, color=PALETTE["teal"], label="Causal DS-TCN RMSE (°)")
    ax.plot(win_vals, rdg_rmse, marker="s", ms=6, lw=1.6, ls="--", color=PALETTE["orange"], label="Causal Ridge RMSE (°)")
    for wv, rm, sd, rv in zip(win_vals, tcn_rmse, tcn_std, tcn_r):
        ax.text(
            wv, rm - sd - 0.35, f"{rm:.1f}° (r={rv:.2f})",
            ha="center", va="top", fontsize=8.0, color=PALETTE["teal"], fontweight="bold",
        )
    ax.set_xticks(win_vals)
    ax.set_xticklabels(["250 ms\n(25 frames)", "500 ms\n(50 frames)", "1000 ms\n(100 frames)"])
    ax.set_xlim(140, 1130)
    ax.set_xlabel("Causal Sliding Window Length (Aligned Targets)")
    ax.set_ylabel("Cross-Subject RMSE (°)")
    ax.set_ylim(min(rm - sd for rm, sd in zip(tcn_rmse, tcn_std)) - 2.0, max(rdg_rmse) + 3.2)
    ax.set_title("B. Causal Window Length Ablation (Zero Lookahead)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95)

    # Panel C: Muscle Channel Dropout Ablation (4 -> 2 -> 1 ch)
    ax = axes[1, 0]
    ch_keys = [
        "4ch_RF_BF_VM_ST",
        "2ch_RF_BF_AgonistAntagonist",
        "2ch_RF_VM_QuadOnly",
        "1ch_RF_Only",
        "1ch_BF_Only",
    ]
    ch_labels = [
        "4-ch Full\n(RF+BF+VM+ST)",
        "2-ch Agonist/Antag\n(RF+BF)",
        "2-ch Quad Only\n(RF+VM)",
        "1-ch Quad\n(RF)",
        "1-ch Hamstring\n(BF)",
    ]
    ch_rmse = [ab["channel_dropout_ablation"][k]["rmse_mean"] for k in ch_keys]
    ch_r = [ab["channel_dropout_ablation"][k]["pearson_r_mean"] for k in ch_keys]
    y_pos = np.arange(len(ch_keys))
    bar_cols = [PALETTE["teal"], PALETTE["green"], PALETTE["gold"], PALETTE["orange"], PALETTE["crimson"]]
    bars_c = ax.barh(y_pos, ch_rmse, height=0.58, color=bar_cols, alpha=0.88, edgecolor="black", lw=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ch_labels, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlabel("Cross-Subject RMSE (°)  [Lower = Better]")
    ax.set_xlim(0, max(ch_rmse) + 11.0)
    ax.set_title("C. Lower-Limb sEMG Channel Dropout (Causal DS-TCN)")
    for b, rm, rv in zip(bars_c, ch_rmse, ch_r):
        ax.text(rm + 0.6, b.get_y() + b.get_height() / 2.0, f"{rm:.1f}° (r={rv:.2f})", va="center", fontsize=8.0, fontweight="bold")

    # Panel D: Clinical Domain Shift 2x2 Heatmap (Healthy N=11 <-> Pathology A=11)
    ax = axes[1, 1]
    ds = ab["healthy_vs_pathology_domain_shift"]["CausalDepthwiseSepTCN"]
    mat_rmse = np.array([
        [ds["Healthy_to_Healthy"]["rmse_deg"], ds["Healthy_to_Pathology"]["rmse_deg"]],
        [ds["Pathology_to_Healthy"]["rmse_deg"], ds["Pathology_to_Pathology"]["rmse_deg"]],
    ])
    mat_r = np.array([
        [ds["Healthy_to_Healthy"]["pearson_r"], ds["Healthy_to_Pathology"]["pearson_r"]],
        [ds["Pathology_to_Healthy"]["pearson_r"], ds["Pathology_to_Pathology"]["pearson_r"]],
    ])
    im = ax.imshow(mat_rmse, cmap="YlOrRd", vmin=min(mat_rmse.min() - 2, 16), vmax=mat_rmse.max() + 2, aspect="auto")
    ax.grid(False)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Test: Healthy\n(N=11)", "Test: Knee Pathology\n(A=11)"], fontsize=8.8)
    ax.set_yticklabels(["Train: Healthy\n(N=11)", "Train: Pathology\n(A=11)"], fontsize=8.8)
    ax.set_title("D. Clinical Domain Shift Matrix (Causal DS-TCN)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("RMSE (°)", fontsize=8.5)
    mid_val = 0.5 * (mat_rmse.min() + mat_rmse.max())
    for i in range(2):
        for j in range(2):
            txt_col = "white" if mat_rmse[i, j] > mid_val else "black"
            ax.text(
                j, i,
                f"RMSE: {mat_rmse[i, j]:.2f}°\nr = {mat_r[i, j]:.3f}",
                ha="center", va="center", color=txt_col, fontsize=9.5, fontweight="bold",
            )

    fig.suptitle(
        "Continuous Knee Joint Angle Regression & Clinical Generalization Ablations (UCI #278, 22 Real Subjects)",
        fontsize=12.0, fontweight="bold", y=0.985,
    )
    out_path = os.path.join(out_dir, "figures", "fig2_knee_model_and_ablations.png")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_fig3_hugadb_sparse_imu(out_dir: str) -> str:
    data = load_json(os.path.join(out_dir, "results", "sparse_imu_ablation.json"))
    pl = data["placement_ablation"]
    so3 = data["so3_misalignment_2imu_rt_rs"]
    yaw = data["ferromagnetic_yaw_disturbance"]

    fig, axes = plt.subplots(1, 3, figsize=(16.6, 5.1))
    plt.subplots_adjust(wspace=0.34, bottom=0.17, top=0.83)

    # Panel A: Sparse IMU Placement Ablation
    ax = axes[0]
    keys = [
        "6_IMU_Bilateral_Full",
        "3_IMU_Unilateral_RightLeg",
        "2_IMU_Plus_2_EMG",
        "2_IMU_Knee_Thigh_Shank",
        "1_IMU_Shank_Only",
        "1_IMU_Thigh_Only",
        "1_IMU_Foot_Only",
    ]
    labels = [
        "6 IMUs\n(Bilateral)",
        "3 IMUs\n(Right Leg)",
        "2 IMUs + 2 EMG\n(RT+RS+Quad)",
        "2 IMUs Knee\n(RT+RS)",
        "1 IMU Shank\n(RS Only)",
        "1 IMU Thigh\n(RT Only)",
        "1 IMU Foot\n(RF Only)",
    ]
    f1s = [pl[k]["macro_f1_mean"] * 100.0 for k in keys]
    f1_stds = [pl[k]["macro_f1_std"] * 100.0 for k in keys]
    y_pos = np.arange(len(keys))
    cols = [PALETTE["navy"], PALETTE["teal"], PALETTE["green"], "#2A9D8F", PALETTE["orange"], PALETTE["gold"], PALETTE["crimson"]]
    bars = ax.barh(y_pos, f1s, xerr=f1_stds, height=0.60, capsize=3, color=cols, alpha=0.88, edgecolor="black", lw=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlabel("Cross-Subject Macro-F1 (%)  [6-Fold, 18 Subj]")
    ax.set_xlim(50, 108)
    ax.set_title("A. Sparse IMU Sensor Placement Ablation")
    for b, f1v, sd in zip(bars, f1s, f1_stds):
        ax.text(f1v + sd + 0.8, b.get_y() + b.get_height() / 2.0, f"{f1v:.1f}%", va="center", fontsize=8.0, fontweight="bold")

    # Panel B: 3D SO(3) Mounting Misalignment Robustness (2-IMU Knee RT+RS)
    ax = axes[1]
    style_map = [
        ("Raw_3Axis_Baseline", "Raw 3-Axis (No Aug)", PALETTE["crimson"], "o", "--"),
        ("Raw_3Axis_SO3_Aug", "Raw 3-Axis + SO(3) Aug (±15°)", PALETTE["orange"], "s", "-."),
        ("Gravity_Invariant_6Axis", "Gravity-Projected SO(3)-Invariant 6-Axis", PALETTE["teal"], "^", "-"),
        ("Hybrid_SO3_Aug_6Axis", "Hybrid SO(3)-Aug (3-Axis + Invariant)", PALETTE["navy"], "D", "-"),
    ]
    all_vals = []
    for st_key, lbl, col, mk, ls in style_map:
        pts = so3["strategies"][st_key]
        angs = [p["angle_deg"] for p in pts]
        vals = [p["oof_macro_f1"] * 100.0 for p in pts]
        all_vals.extend(vals)
        ax.plot(angs, vals, color=col, marker=mk, ls=ls, lw=2.0, ms=6, label=lbl)
    ax.set_xlabel("Unseen Test 3D SO(3) Mounting Misalignment (°)")
    ax.set_ylabel("OOF Macro-F1 (%)  [8 Locomotion Classes]")
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_ylim(max(40, min(all_vals) - 6), min(100, max(all_vals) + 6))
    ax.set_title("B. 3D SO(3) Mounting Misalignment (2-IMU RT+RS)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.6)

    # Panel C: Indoor Ferromagnetic Yaw Disturbance (0°..180°)
    ax = axes[2]
    yaws = yaw["yaw_angles_deg"]
    f1_9ax = [p["oof_macro_f1"] * 100.0 for p in yaw["Heading_Dependent_9Axis_Proxy"]]
    f1_6ax = [p["oof_macro_f1"] * 100.0 for p in yaw["Magnetometer_Free_6Axis"]]
    ax.plot(yaws, f1_9ax, color=PALETTE["crimson"], marker="o", ls="--", lw=2.1, ms=6, label="Heading-Dependent 9-Axis Proxy")
    ax.plot(yaws, f1_6ax, color=PALETTE["teal"], marker="^", ls="-", lw=2.2, ms=6.5, label="Magnetometer-Free 6-Axis (Exact Invariant)")
    ax.fill_between(yaws, f1_9ax, f1_6ax, where=[a >= b for a, b in zip(f1_6ax, f1_9ax)], color=PALETTE["teal"], alpha=0.10)
    ax.annotate(
        f"Exact 0.00% drop\n({f1_6ax[-1]:.1f}% across 0–180°)",
        xy=(125, f1_6ax[-1] - 0.3), xytext=(95, 83.5),
        fontsize=8.0, fontweight="bold", color=PALETTE["teal"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.2),
    )
    ax.annotate(
        f"Δ = {f1_9ax[-1] - f1_9ax[0]:+.1f}% at 180°",
        xy=(180, f1_9ax[-1]), xytext=(110, 64.5),
        fontsize=8.0, fontweight="bold", color=PALETTE["crimson"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.2),
    )
    ax.set_xlabel("Indoor Ferromagnetic Yaw Error Δψ (°)")
    ax.set_ylabel("OOF Macro-F1 (%)  [8 Locomotion Classes]")
    ax.set_xticks([0, 30, 60, 90, 120, 150, 180])
    ax.set_ylim(58, 100)
    ax.set_title("C. Magnetometer-Free 6-Axis vs Yaw Disturbance")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.6)

    fig.suptitle(
        "HuGaDB v2 (18 Real Subjects, 35,429 Windows): Sparse Lower-Limb IMU Placement, SO(3) Misalignment & Yaw Invariance",
        fontsize=11.8, fontweight="bold", y=0.96,
    )
    out_path = os.path.join(out_dir, "figures", "fig3_hugadb_sparse_imu_and_misalignment.png")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_fig4_quantization_and_causality(out_dir: str) -> str:
    rep = load_json(os.path.join(out_dir, "exported_models", "onnx_parity_report.json"))
    caus = rep["causality_verification"]
    samp = rep["plot_samples"]
    prof = rep["analytical_mcu_profile"]

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.7))
    plt.subplots_adjust(wspace=0.30, bottom=0.17, top=0.83)

    # Panel A: Strict Causal Impulse Response (proves zero future leakage)
    ax = axes[0]
    imp = np.asarray(caus["impulse_response_curve"])
    t_ms = np.arange(len(imp)) * 10.0
    t_pulse_ms = caus["impulse_t_pulse"] * 10.0
    ax.axvspan(0, t_pulse_ms, color=PALETTE["green"], alpha=0.10, label="Strictly Causal Pre-Pulse (= 0.0 exact)")
    ax.axvline(t_pulse_ms, color=PALETTE["crimson"], ls="--", lw=1.4, label=f"Unit Impulse at t = {t_pulse_ms:.0f} ms")
    ax.plot(t_ms, imp, color=PALETTE["navy"], lw=1.9, marker="o", ms=2.8, label="Causal DS-TCN Output Δy(t)")
    ax.axhline(0.0, color="black", lw=0.7, alpha=0.5)
    ax.set_ylim(min(imp) - 0.35, max(imp) + 1.35)
    ax.set_xlabel("Time (ms)  [100 Hz Control Loop]")
    ax.set_ylabel("Impulse Response Δy(t) (°)")
    ax.set_title("A. Strict Causality Proof (Zero Future Leakage)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.6)

    # Panel B: FP32 vs Static INT8 QDQ ONNX Parity Scatter (Unseen Fold-0 Subjects)
    ax = axes[1]
    p32 = np.asarray(samp["pred_fp32_deg"])
    p8 = np.asarray(samp["pred_int8_deg"])
    qerr = np.asarray(samp["quant_err_deg"])
    lo = min(p32.min(), p8.min()) - 4
    hi = max(p32.max(), p8.max()) + 4
    ax.scatter(p32, p8, s=14, alpha=0.55, color=PALETTE["teal"], edgecolors="none", label="Unseen Fold-0 Windows")
    ax.plot([lo, hi], [lo, hi], color=PALETTE["crimson"], ls="--", lw=1.5, label="Exact Identity (y = x)")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("ONNX FP32 Prediction (°)")
    ax.set_ylabel("ONNX Static INT8 QDQ Prediction (°)")
    ax.set_title("B. FP32 vs Static INT8 QDQ Numerical Parity")
    stats_txt = (
        f"Pearson r = {rep['onnx_int8_qdq']['fp32_vs_int8_pearson_r']:.5f}\n"
        f"Mean |Δ| = {rep['onnx_int8_qdq']['fp32_vs_int8_mean_abs_diff_deg']:.3f}°\n"
        f"P95  |Δ| = {rep['onnx_int8_qdq']['fp32_vs_int8_p95_abs_diff_deg']:.3f}°\n"
        f"ΔRMSE   = {rep['onnx_int8_qdq']['delta_rmse_vs_fp32_deg']:+.3f}°"
    )
    ax.text(
        0.04, 0.95, stats_txt, transform=ax.transAxes, va="top", ha="left",
        fontsize=8.0, family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=PALETTE["slate"], alpha=0.92),
    )
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.8)

    # Panel C: Footprint & Latency Comparison (FP32 vs Static INT8 QDQ)
    ax = axes[2]
    categories = ["Analytical\nWeights (KB)", "ONNX File\nSize (KB)", "Peak Act.\nSRAM (KB)", "Host ORT\nLatency (μs)"]
    fp32_vals = [
        prof["analytical_fp32_weights_kb"],
        rep["onnx_fp32"]["file_size_kb"],
        prof["peak_act_fp32_kb"],
        rep["onnx_fp32"]["host_ort_latency_ms"]["mean_ms"] * 1000.0,
    ]
    int8_vals = [
        prof["analytical_int8_weights_kb"],
        rep["onnx_int8_qdq"]["file_size_kb"],
        prof["peak_act_int8_kb"],
        rep["onnx_int8_qdq"]["host_ort_latency_ms"]["mean_ms"] * 1000.0,
    ]
    x = np.arange(len(categories))
    w = 0.36
    b1 = ax.bar(x - w / 2, fp32_vals, width=w, color=PALETTE["navy"], alpha=0.88, edgecolor="black", lw=0.5, label="BN-Fused FP32")
    b2 = ax.bar(x + w / 2, int8_vals, width=w, color=PALETTE["teal"], alpha=0.88, edgecolor="black", lw=0.5, label="Static INT8 QDQ")
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=8.0)
    ax.set_ylabel("Memory (KB)  /  Latency (μs)")
    ax.set_ylim(0, max(fp32_vals) * 1.28)
    ax.set_title(f"C. Edge Footprint ({prof['trainable_params']:,} Params, {prof['analytical_macs']/1e3:.0f}k MACs)")
    for b, v in zip(b1, fp32_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, color=PALETTE["navy"], fontweight="bold")
    for b, v in zip(b2, int8_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, color=PALETTE["teal"], fontweight="bold")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.8)

    fig.suptitle(
        "Causal DepthwiseSepTCN Edge Deployment Verification: Strict Causality, Static INT8 QDQ Parity & MCU Footprint",
        fontsize=11.8, fontweight="bold", y=0.96,
    )
    out_path = os.path.join(out_dir, "figures", "fig4_causal_tcn_quantization_and_latency.png")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all 4 publication-grade figures for Module 05.")
    parser.add_argument("--out-dir", type=str, default=".")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=os.environ.get("GAIT_DATA_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")),
    )
    args = parser.parse_args()
    os.makedirs(os.path.join(args.out_dir, "figures"), exist_ok=True)

    p1 = plot_fig1_audit_and_trajectories(args.out_dir, args.data_dir)
    p2 = plot_fig2_models_and_ablations(args.out_dir)
    p3 = plot_fig3_hugadb_sparse_imu(args.out_dir)
    p4 = plot_fig4_quantization_and_causality(args.out_dir)
    for p in (p1, p2, p3, p4):
        print(f"[plot] Generated {p} ({os.path.getsize(p)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
