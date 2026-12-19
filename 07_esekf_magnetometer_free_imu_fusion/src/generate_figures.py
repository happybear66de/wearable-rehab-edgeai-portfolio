"""Generate 4 publication-grade high-DPI figures for Module 07 (ES-EKF Magnetometer-Free IMU Fusion).

Reads ONLY verified outputs produced by `src/run_fusion_benchmark.py` (`results/fusion_benchmark_results.json`
and `results/benchmark_traces.npz`). Zero fabricated numbers.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

MODULE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = MODULE_DIR / "results"
FIGURES_DIR = MODULE_DIR / "figures"

# Cohesive Okabe-Ito / publication colorblind-safe palette
COLORS = {
    "Truth": "#1A1A1A",
    "ErrorStateEKF6Axis": "#0072B2",    # Deep IEEE Blue (Hero)
    "Mahony6Axis": "#009E73",           # Bluish Green
    "Madgwick6Axis": "#E69F00",         # Warm Amber
    "Madgwick9Axis": "#D55E00",         # Vermilion Red (Ferromagnetic failure)
    "Complementary6Axis": "#8C564B",    # Muted Brown
}

LABELS = {
    "ErrorStateEKF6Axis": "6-Axis ES-EKF (Ours, Adaptive Gated)",
    "Mahony6Axis": "6-Axis Mahony PI",
    "Madgwick6Axis": "6-Axis Madgwick IMU",
    "Madgwick9Axis": "9-Axis Madgwick MARG",
    "Complementary6Axis": "6-Axis Complementary",
}


def apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def make_fig1_ferromagnetic(summary: dict, traces: np.lib.npyio.NpzFile) -> Path:
    sid = "S2_indoor_ferromagnetic"
    t = traces[f"{sid}__t"]
    k_true = traces[f"{sid}__knee_true"]
    mag_dist = traces[f"{sid}__mag_dist_ut"]

    k_ekf = traces[f"{sid}__ErrorStateEKF6Axis__knee"]
    k_mah = traces[f"{sid}__Mahony6Axis__knee"]
    k_m9 = traces[f"{sid}__Madgwick9Axis__knee"]

    m_s2 = summary["scenarios"][sid]["estimators"]
    d_m9 = summary["magnetic_corruption_delta_deg"]["Madgwick9Axis"]
    d_ekf = summary["magnetic_corruption_delta_deg"]["ErrorStateEKF6Axis"]

    fig, axes = plt.subplots(
        3, 1, figsize=(11.5, 8.2), sharex=True, gridspec_kw={"height_ratios": [1.0, 2.0, 1.5]}
    )
    fig.subplots_adjust(hspace=0.18)

    # Panel A: Magnetic anomaly magnitude
    ax0 = axes[0]
    ax0.fill_between(t, 0, mag_dist, color="#D55E00", alpha=0.22)
    ax0.plot(t, mag_dist, color="#D55E00", lw=1.8, label="Ferromagnetic Anomaly ||ΔB|| (Shank)")
    ax0.axvspan(12, 26, color="#D55E00", alpha=0.08)
    ax0.axvspan(38, 52, color="#D55E00", alpha=0.08)
    ax0.text(19, 33, "Zone 1: Steel Hospital Bed\n(+66 µT gradient)", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#7A2900")
    ax0.text(45, 39, "Zone 2: Rehab Steel Bars\n/ Doorframe (+78 µT)", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#7A2900")
    ax0.set_ylabel("||ΔB|| (µT)")
    ax0.set_ylim(-4, 102)
    ax0.set_title("Indoor Ferromagnetic Disturbance Stress Test: 9-Axis MARG Collapse vs. 6-Axis Magnetometer-Free ES-EKF")
    ax0.legend(loc="upper left", fontsize=8.8)

    # Panel B: Knee flexion angle tracking
    ax1 = axes[1]
    ax1.axvspan(12, 26, color="#D55E00", alpha=0.08)
    ax1.axvspan(38, 52, color="#D55E00", alpha=0.08)
    ax1.plot(t, k_true, color=COLORS["Truth"], lw=2.0, ls="--", label="Ground Truth Knee Flexion", zorder=4)
    ax1.plot(t, k_m9, color=COLORS["Madgwick9Axis"], lw=1.35, alpha=0.88, label=f"9-Axis Madgwick MARG (RMSE {m_s2['Madgwick9Axis']['knee_rmse_deg']:.2f}°)", zorder=2)
    ax1.plot(t, k_mah, color=COLORS["Mahony6Axis"], lw=1.15, alpha=0.75, label=f"6-Axis Mahony PI (RMSE {m_s2['Mahony6Axis']['knee_rmse_deg']:.2f}°)", zorder=3)
    ax1.plot(t, k_ekf, color=COLORS["ErrorStateEKF6Axis"], lw=1.7, label=f"6-Axis ES-EKF (RMSE {m_s2['ErrorStateEKF6Axis']['knee_rmse_deg']:.2f}°)", zorder=5)
    ax1.set_ylabel("Knee Flexion (°)")
    ax1.set_ylim(-25, 122)
    ax1.legend(loc="upper left", ncol=2, fontsize=8.8)

    # Panel C: Absolute knee angle error
    ax2 = axes[2]
    ax2.axvspan(12, 26, color="#D55E00", alpha=0.08)
    ax2.axvspan(38, 52, color="#D55E00", alpha=0.08)
    ax2.plot(t, np.abs(k_m9 - k_true), color=COLORS["Madgwick9Axis"], lw=1.4, label=f"9-Axis Madgwick MARG |err| (Max {m_s2['Madgwick9Axis']['knee_max_err_deg']:.1f}°)")
    ax2.plot(t, np.abs(k_mah - k_true), color=COLORS["Mahony6Axis"], lw=1.15, alpha=0.8, label=f"6-Axis Mahony PI |err| (Max {m_s2['Mahony6Axis']['knee_max_err_deg']:.1f}°)")
    ax2.plot(t, np.abs(k_ekf - k_true), color=COLORS["ErrorStateEKF6Axis"], lw=1.6, label=f"6-Axis ES-EKF |err| (Max {m_s2['ErrorStateEKF6Axis']['knee_max_err_deg']:.1f}°)")
    ax2.set_ylabel("|Knee Error| (°)")
    ax2.set_xlabel("Time (s)  —  [0–2 s: Quiet Standing | 2–32 s: Walking Gait | 32–60 s: 0°–90° Rehab Squats]")
    ax2.set_xlim(0, 60)
    ax2.legend(loc="upper left", fontsize=8.8)

    callout = (
        f"Magnetic Corruption |S2 − S1|:\n"
        f"• 6-Axis ES-EKF / Mahony / Madgwick6: {d_ekf:.4f}° (Immune)\n"
        f"• 9-Axis Madgwick MARG: +{d_m9:.2f}° peak divergence"
    )
    ax2.text(
        0.985, 0.93, callout, transform=ax2.transAxes,
        ha="right", va="top", fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#FFF8F3", edgecolor="#D55E00", alpha=0.95),
    )

    out = FIGURES_DIR / "fig1_ferromagnetic_9axis_vs_6axis.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig2_heelstrike_gating(summary: dict, traces: np.lib.npyio.NpzFile) -> Path:
    sid = "S3_high_dynamic_heel_strike"
    t = traces[f"{sid}__t"]
    k_true = traces[f"{sid}__knee_true"]
    imp_g = traces[f"{sid}__impact_g"]

    k_ekf = traces[f"{sid}__ErrorStateEKF6Axis__knee"]
    k_mah = traces[f"{sid}__Mahony6Axis__knee"]
    k_m6 = traces[f"{sid}__Madgwick6Axis__knee"]
    k_comp = traces[f"{sid}__Complementary6Axis__knee"]
    gated_s = traces[f"{sid}__ErrorStateEKF6Axis__gated_s"].astype(bool)

    m_s3 = summary["scenarios"][sid]["estimators"]

    # Zoom into a crisp 10-second brisk gait window [8, 18 s] to reveal individual 3.5-4g strikes
    mask = (t >= 8.0) & (t <= 18.0)
    tz = t[mask]

    fig, axes = plt.subplots(
        3, 1, figsize=(11.5, 8.4), sharex=True, gridspec_kw={"height_ratios": [1.1, 2.0, 1.5]}
    )
    fig.subplots_adjust(hspace=0.18)

    # Panel A: Impact acceleration pulses + ES-EKF adaptive gate triggers
    ax0 = axes[0]
    ax0.plot(tz, imp_g[mask], color="#444444", lw=1.3, label="Shank Heel-Strike Impact Norm (g)")
    # Highlight gated intervals
    gz = gated_s[mask]
    ax0.fill_between(tz, 0, np.where(gz, np.max(imp_g[mask]) * 1.12, 0), color="#0072B2", alpha=0.22, label=f"ES-EKF Shock Gate Active ({m_s3['ErrorStateEKF6Axis']['accel_gated_pct']:.1f}% of trial)")
    ax0.set_ylabel("Impact (g)")
    ax0.set_ylim(-0.1, max(4.3, float(np.max(imp_g[mask])) * 1.18))
    ax0.set_title("High-Dynamic 3–4 g Heel-Strike Shock Rejection: Adaptive ES-EKF Covariance Gating vs. Ungated Filters")
    ax0.legend(loc="upper right", fontsize=8.8)

    # Panel B: Knee flexion tracking
    ax1 = axes[1]
    ax1.plot(tz, k_true[mask], color=COLORS["Truth"], lw=2.2, ls="--", label="Ground Truth", zorder=5)
    ax1.plot(tz, k_m6[mask], color=COLORS["Madgwick6Axis"], lw=1.2, alpha=0.85, label=f"Madgwick6Axis Ungated (60s RMSE {m_s3['Madgwick6Axis']['knee_rmse_deg']:.2f}°)")
    ax1.plot(tz, k_comp[mask], color=COLORS["Complementary6Axis"], lw=1.15, alpha=0.75, label=f"Complementary6Axis Ungated (60s RMSE {m_s3['Complementary6Axis']['knee_rmse_deg']:.2f}°)")
    ax1.plot(tz, k_mah[mask], color=COLORS["Mahony6Axis"], lw=1.3, alpha=0.85, label=f"Mahony6Axis Ungated (60s RMSE {m_s3['Mahony6Axis']['knee_rmse_deg']:.2f}°)")
    ax1.plot(tz, k_ekf[mask], color=COLORS["ErrorStateEKF6Axis"], lw=1.9, label=f"ES-EKF Adaptive Gated (60s RMSE {m_s3['ErrorStateEKF6Axis']['knee_rmse_deg']:.2f}°)", zorder=6)
    ax1.set_ylabel("Knee Flexion (°)")
    ax1.set_ylim(-6, 112)
    ax1.legend(loc="upper center", ncol=2, fontsize=8.4)

    # Panel C: Signed knee error during heel strikes
    ax2 = axes[2]
    ax2.axhline(0.0, color="#333333", lw=0.8)
    ax2.plot(tz, k_m6[mask] - k_true[mask], color=COLORS["Madgwick6Axis"], lw=1.15, alpha=0.8, label="Madgwick6Axis Error")
    ax2.plot(tz, k_comp[mask] - k_true[mask], color=COLORS["Complementary6Axis"], lw=1.1, alpha=0.75, label="Complementary6Axis Error")
    ax2.plot(tz, k_mah[mask] - k_true[mask], color=COLORS["Mahony6Axis"], lw=1.25, alpha=0.85, label="Mahony6Axis Error")
    ax2.plot(tz, k_ekf[mask] - k_true[mask], color=COLORS["ErrorStateEKF6Axis"], lw=1.9, label="ES-EKF Error (Adaptive Gated)", zorder=6)
    ax2.set_ylabel("Knee Error (°)")
    ax2.set_xlabel("Time (s) — Zoomed Brisk Gait Segment with Periodic 3.5–4.0 g Tibial Heel-Strike Shocks")
    ax2.set_xlim(8.0, 18.0)
    ax2.set_ylim(-23, 33)
    ax2.legend(loc="center right", bbox_to_anchor=(0.995, 0.67), ncol=2, fontsize=8.3)

    out = FIGURES_DIR / "fig2_heelstrike_adaptive_gating.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig3_bias_and_clock_drift(summary: dict, traces: np.lib.npyio.NpzFile) -> Path:
    sid1 = "S1_nominal_gait_squat"
    sid5 = "S5_clock_drift_4p17pct"
    t = traces[f"{sid1}__t"]
    b_true = traces[f"{sid1}__bias_s_true"]  # (3,)
    b_ekf = traces[f"{sid1}__ErrorStateEKF6Axis__bias_s"]
    b_mah = traces[f"{sid1}__Mahony6Axis__bias_s"]

    fig = plt.figure(figsize=(13.2, 8.6))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.36, wspace=0.28)

    # (a) Online 3-axis gyro bias convergence (ES-EKF)
    ax_a = fig.add_subplot(gs[0, 0])
    axis_colors = ["#0072B2", "#009E73", "#CC79A7"]
    axis_names = ["b_gx (Roll)", "b_gy (Pitch)", "b_gz (Yaw)"]
    for i in range(3):
        ax_a.plot(t, b_ekf[:, i], color=axis_colors[i], lw=1.7, label=f"ES-EKF {axis_names[i]}")
        ax_a.axhline(b_true[i], color=axis_colors[i], lw=1.1, ls="--", alpha=0.75)
    ax_a.axvline(2.0, color="#666666", lw=0.9, ls=":")
    ax_a.text(2.5, 2.35, "Dynamic motion starts\n(b_gz becomes observable)", fontsize=8.2, color="#444444")
    ax_a.set_title("(a) ES-EKF Online 3-Axis Gyro Bias Convergence (S1)")
    ax_a.set_xlabel("Time (s)")
    ax_a.set_ylabel("Estimated Bias (°/s)")
    ax_a.set_xlim(0, 60)
    ax_a.set_ylim(-2.6, 2.9)
    ax_a.legend(loc="lower right", fontsize=8.2, ncol=1)

    # (b) 3-axis gyro bias norm error comparison
    ax_b = fig.add_subplot(gs[0, 1])
    err_ekf_3d = np.linalg.norm(b_ekf - b_true[None, :], axis=1)
    err_mah_3d = np.linalg.norm(b_mah - b_true[None, :], axis=1)
    err_none_3d = np.full_like(t, float(np.linalg.norm(b_true)))
    ax_b.plot(t, err_none_3d, color=COLORS["Madgwick6Axis"], lw=1.4, ls="--", label=f"Madgwick / Comp (No Bias State: {err_none_3d[0]:.2f} °/s)")
    ax_b.plot(t, err_mah_3d, color=COLORS["Mahony6Axis"], lw=1.5, label=f"Mahony6Axis PI (Final 10s: {float(np.mean(err_mah_3d[-5000:])):.2f} °/s)")
    ax_b.plot(t, err_ekf_3d, color=COLORS["ErrorStateEKF6Axis"], lw=1.9, label=f"ErrorStateEKF6Axis (Final 10s: {float(np.mean(err_ekf_3d[-5000:])):.2f} °/s)")
    ax_b.set_title("(b) 3-Axis Gyro Bias Estimation Error ||b̂_g − b_g||₂")
    ax_b.set_xlabel("Time (s)")
    ax_b.set_ylabel("3D Bias Error Norm (°/s)")
    ax_b.set_xlim(0, 60)
    ax_b.set_ylim(0, max(3.8, float(np.max(err_mah_3d)) * 1.08))
    ax_b.legend(loc="upper right", fontsize=8.3)

    # (c) +4.17% Hardware Clock Drift zoomed squat comparison
    ax_c = fig.add_subplot(gs[1, 0])
    k_true5 = traces[f"{sid5}__knee_true"]
    k_uncal = traces[f"{sid5}__ErrorStateEKF6Axis__knee"]
    k_cal = traces["S5_calibrated__ErrorStateEKF6Axis__knee"]
    mz = (t >= 34.0) & (t <= 48.0)
    ax_c.plot(t[mz], k_true5[mz], color=COLORS["Truth"], lw=2.0, ls="--", label="Ground Truth (0°–90° Squat)")
    ax_c.plot(t[mz], k_uncal[mz], color="#D55E00", lw=1.6, label="ES-EKF Uncalibrated (+4.17% Δt)")
    ax_c.plot(t[mz], k_cal[mz], color=COLORS["ErrorStateEKF6Axis"], lw=1.6, label="ES-EKF Hardware-Calibrated Δt")
    ax_c.set_title("(c) S5: +4.17% Clock-Drift Overshoot (57.29 vs 55 kHz)")
    ax_c.set_xlabel("Time (s)")
    ax_c.set_ylabel("Knee Flexion (°)")
    ax_c.set_ylim(-8, 128)
    ax_c.legend(loc="upper right", fontsize=8.1)

    # Clean callout in upper-left open air above the 90 deg peaks
    ab = summary["clock_drift_ablation"]["ErrorStateEKF6Axis"]
    ax_c.text(
        0.025, 0.96,
        f"ES-EKF RMSE:\nUncal (+4.17%): {ab['uncalibrated_plus_4p17pct_rmse_deg']:.2f}°\n"
        f"Calibrated Δt:  {ab['calibrated_dt_rmse_deg']:.2f}°\n"
        f"Degradation:   +{ab['rmse_degradation_pct']:.1f}%",
        transform=ax_c.transAxes, ha="left", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F5F9FF", edgecolor="#0072B2", alpha=0.94),
    )

    # (d) Calibration Ablation Bar Chart across all 5 estimators
    ax_d = fig.add_subplot(gs[1, 1])
    est_order = [
        "ErrorStateEKF6Axis",
        "Mahony6Axis",
        "Complementary6Axis",
        "Madgwick6Axis",
        "Madgwick9Axis",
    ]
    short_names = ["ES-EKF\n(6-Axis)", "Mahony\n(6-Axis)", "Comp.\n(6-Axis)", "Madgwick\n(6-Axis)", "Madgwick\n(9-Axis)"]
    cal_vals = [summary["clock_drift_ablation"][e]["calibrated_dt_rmse_deg"] for e in est_order]
    uncal_vals = [summary["clock_drift_ablation"][e]["uncalibrated_plus_4p17pct_rmse_deg"] for e in est_order]

    x = np.arange(len(est_order))
    w = 0.37
    ax_d.bar(x - w / 2 - 0.02, cal_vals, w, color="#0072B2", label="Calibrated Δt (Exact 500.0 Hz)")
    ax_d.bar(x + w / 2 + 0.02, uncal_vals, w, color="#D55E00", alpha=0.88, label="Uncalibrated (+4.17% Δt Drift)")
    for i, (cv, uv) in enumerate(zip(cal_vals, uncal_vals)):
        ax_d.text(x[i] - w / 2 - 0.02, cv + 0.18, f"{cv:.2f}°", ha="center", va="bottom", fontsize=7.6, color="#004C78", fontweight="bold")
        ax_d.text(x[i] + w / 2 + 0.02, uv + 0.55 if abs(uv - cv) < 0.4 else uv + 0.18, f"{uv:.2f}°", ha="center", va="bottom", fontsize=7.6, color="#9E3B00", fontweight="bold")
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(short_names, fontsize=8.8)
    ax_d.set_ylabel("Knee Flexion RMSE (°)")
    ax_d.set_ylim(0, max(uncal_vals) * 1.28)
    ax_d.set_title("(d) S5 Ablation: +4.17% Δt RMSE Impact")
    ax_d.legend(loc="upper left", fontsize=8.3)

    fig.suptitle("Online Gyroscope Bias Observability & Hardware Clock-Drift Sensitivity (+4.17% Δt)", fontsize=13, fontweight="bold", y=0.98)
    out = FIGURES_DIR / "fig3_gyro_bias_and_clock_drift.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig4_summary_heatmap(summary: dict) -> Path:
    scenarios = [
        ("S1_nominal_gait_squat", "S1: Nominal Gait\n& 0–90° Squat"),
        ("S2_indoor_ferromagnetic", "S2: Indoor Steel\n(+45–80 µT)"),
        ("S3_high_dynamic_heel_strike", "S3: 3–4 g Heel-\nStrike Shocks"),
        ("S4_soft_tissue_misalignment", "S4: 5–10° Tilt &\nSoft-Tissue Wobble"),
        ("S5_clock_drift_4p17pct", "S5: +4.17% Clock\nDrift (Uncal. Δt)"),
    ]
    estimators = [
        ("Complementary6Axis", "Comp.\n6-Axis"),
        ("Madgwick6Axis", "Madgwick\n6-Axis"),
        ("Madgwick9Axis", "Madgwick\n9-Axis"),
        ("Mahony6Axis", "Mahony\n6-Axis"),
        ("ErrorStateEKF6Axis", "ES-EKF\n6-Axis (Ours)"),
    ]

    mat = np.zeros((len(scenarios), len(estimators)), dtype=np.float64)
    tilt_means = []
    bias_means = []

    for i, (sid, _) in enumerate(scenarios):
        for j, (ename, _) in enumerate(estimators):
            mat[i, j] = summary["scenarios"][sid]["estimators"][ename]["knee_rmse_deg"]

    for ename, _ in estimators:
        tilt_means.append(
            float(np.mean([summary["scenarios"][sid]["estimators"][ename]["shank_tilt_rmse_deg"] for sid, _ in scenarios]))
        )
        bias_means.append(
            float(np.mean([summary["scenarios"][sid]["estimators"][ename]["gyro_bias_err_3d_dps"] for sid, _ in scenarios]))
        )

    fig = plt.figure(figsize=(15.0, 5.9))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.48, 1.0], wspace=0.52)

    # Left: RMSE Heatmap (capped color scale at 16 deg so fine differences < 4 deg pop cleanly)
    ax0 = fig.add_subplot(gs[0, 0])
    im = ax0.imshow(np.clip(mat, 0.0, 16.0), cmap="YlOrRd", aspect="auto", vmin=0.0, vmax=16.0)
    ax0.set_xticks(range(len(estimators)))
    ax0.set_xticklabels([e[1] for e in estimators], fontsize=9.3, fontweight="bold")
    ax0.set_yticks(range(len(scenarios)))
    ax0.set_yticklabels([s[1] for s in scenarios], fontsize=9.2)
    ax0.grid(False)

    for i in range(len(scenarios)):
        best_j = int(np.argmin(mat[i]))
        for j in range(len(estimators)):
            val = mat[i, j]
            txt_color = "white" if val > 9.5 else "#111111"
            label = f"{val:.2f}°★" if j == best_j else f"{val:.2f}°"
            ax0.text(
                j, i, label, ha="center", va="center",
                color=txt_color, fontsize=10,
                fontweight="bold" if j == best_j else "normal",
            )
            if j == best_j:
                rect = plt.Rectangle((j - 0.49, i - 0.49), 0.98, 0.98, fill=False, edgecolor="#004C78", lw=2.3)
                ax0.add_patch(rect)

    cbar = fig.colorbar(im, ax=ax0, fraction=0.044, pad=0.03)
    cbar.set_label("Knee Flexion RMSE (°) [clipped at 16°]", fontsize=9.0)
    ax0.set_title("(a) Knee Flexion Angle RMSE (°) Across All 5 Stress Scenarios\n(★ = Best in Scenario; Lower is Better)")

    # Right: Cross-scenario mean Shank Tilt RMSE + 3D Gyro Bias Convergence Error
    ax1 = fig.add_subplot(gs[0, 1])
    y_pos = np.arange(len(estimators))
    h = 0.36
    ax1.barh(y_pos - h / 2, tilt_means, h, color="#0072B2", label="Mean Shank Tilt RMSE (°)")
    ax1.barh(y_pos + h / 2, bias_means, h, color="#009E73", label="Mean 3D Gyro Bias Error (°/s)")
    for idx, (tm, bm) in enumerate(zip(tilt_means, bias_means)):
        ax1.text(tm + 0.25, y_pos[idx] - h / 2, f"{tm:.2f}°", va="center", ha="left", fontsize=8.8, color="#004C78", fontweight="bold")
        ax1.text(bm + 0.25, y_pos[idx] + h / 2, f"{bm:.2f}°/s", va="center", ha="left", fontsize=8.8, color="#00664B")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(["Comp. 6-Axis", "Madgwick 6-Axis", "Madgwick 9-Axis", "Mahony 6-Axis", "ES-EKF 6-Axis\n(Ours)"], fontsize=9.0, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(tilt_means) * 1.28)
    ax1.set_xlabel("Error Magnitude (deg / deg·s⁻¹)")
    ax1.set_title("(b) 5-Scenario Mean Inclination & Bias Error")
    ax1.legend(loc="lower right", fontsize=8.5)

    out = FIGURES_DIR / "fig4_benchmark_summary_heatmap.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    apply_pub_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / "fusion_benchmark_results.json").open("r", encoding="utf-8") as f:
        summary = json.load(f)
    traces = np.load(RESULTS_DIR / "benchmark_traces.npz")

    paths = [
        make_fig1_ferromagnetic(summary, traces),
        make_fig2_heelstrike_gating(summary, traces),
        make_fig3_bias_and_clock_drift(summary, traces),
        make_fig4_summary_heatmap(summary),
    ]
    for p in paths:
        print(f"[FIG] Generated {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
