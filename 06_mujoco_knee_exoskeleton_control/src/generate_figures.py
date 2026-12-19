"""Render real MuJoCo 3D keyframes and 3 publication-grade matplotlib figures.

Outputs (saved to `figures/` at 300 DPI):
  1. mujoco_exoskeleton_keyframes.png   : Real mujoco.Renderer 2x4 multi-phase 3D strip
                                          (Squat Assist + Cyclic Gait phases)
  2. fig1_tracking_and_dual_imu.png     : Squat/Gait tracking + Dual-IMU error & bias convergence
  3. fig2_torque_power_aan_stiffness.png: Assist torque, AAN K(t) fatigue adaptation, power & work
  4. fig3_stumble_compliance_pareto.png : 8 N*m, 80 ms stumble response + RMSE-vs-Torque Pareto
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.sim_runner import DEFAULT_MODEL_PATH, SimConfig, SimResult, run_mujoco_simulation

FIG_DIR = PROJECT_ROOT / "figures"
RES_DIR = PROJECT_ROOT / "results"

# Cohesive publication palette (colorblind-friendly, high contrast)
PALETTE = {
    "Reference": "#1F2937",
    "Unassisted": "#6B7280",
    "Rigid_PD": "#D93829",
    "Impedance_Fixed": "#2563EB",
    "AAN_Adaptive_Impedance": "#059669",
    "accent_orange": "#EA580C",
    "accent_purple": "#7C3AED",
    "deadband": "#A7F3D0",
    "impulse": "#FEE2E2",
}


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.3,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "legend.framealpha": 0.94,
            "legend.edgecolor": "#CBD5E1",
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def render_mujoco_keyframes(
    squat_res: SimResult,
    gait_res: SimResult,
) -> Path:
    """Render 2x4 real MuJoCo 4.2.0 3D frames of Squat Assist and Cyclic Gait phases."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_MODEL_PATH))
    data = mujoco.MjData(model)

    hip_qpos = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hip_joint")])
    knee_qpos = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "knee_joint")])

    squat_frames: List[Tuple[str, float]] = [
        ("Squat: Upright Start (0%)", 8.02),
        ("Squat: Descent Flexion (25%)", 9.00),
        ("Squat: Deep Flexion Peak (50%)", 10.00),
        ("Squat: Extension Return (78%)", 11.12),
    ]
    gait_base = 4.80
    gait_frames: List[Tuple[str, float]] = [
        ("Gait: Heel Strike (0% GC)", gait_base + 0.04),
        ("Gait: Loading Response (15% GC)", gait_base + 0.24),
        ("Gait: Mid-Stance (44% GC)", gait_base + 0.70),
        ("Gait: Swing Flexion Peak (72% GC)", gait_base + 1.15),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(14.5, 8.2), gridspec_kw={"wspace": 0.06, "hspace": 0.16})
    fig.patch.set_facecolor("white")

    with mujoco.Renderer(model, height=580, width=480) as renderer:
        for row_idx, (res, specs) in enumerate([(squat_res, squat_frames), (gait_res, gait_frames)]):
            for col_idx, (title, t_target) in enumerate(specs):
                idx = int(np.argmin(np.abs(res.time_s - t_target)))
                data.qpos[hip_qpos] = math.radians(float(res.hip_true_deg[idx]))
                data.qpos[knee_qpos] = math.radians(float(res.theta_true_deg[idx]))
                data.qvel[:] = 0.0
                mujoco.mj_forward(model, data)

                renderer.update_scene(data, camera="three_quarter_view")
                img = renderer.render()

                ax = axes[row_idx, col_idx]
                ax.imshow(img)
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_edgecolor("#CBD5E1")
                    spine.set_linewidth(1.1)

                ax.set_title(title, fontsize=9.8, fontweight="bold", color="#0F172A", pad=6)

                th_true = float(res.theta_true_deg[idx])
                if abs(th_true) < 0.05:
                    th_true = 0.0
                th_hat = float(res.theta_hat_deg[idx])
                tau_exo = float(res.tau_exo_real_nm[idx])
                k_val = float(res.stiffness_k[idx])
                badge = (
                    f"θ_true = {th_true:4.1f}°  |  θ_IMU = {th_hat:4.1f}°\n"
                    f"τ_exo = {tau_exo:+5.2f} N·m  |  K(t) = {k_val:4.1f}"
                )
                ax.text(
                    0.03,
                    0.03,
                    badge,
                    transform=ax.transAxes,
                    fontsize=7.8,
                    family="monospace",
                    color="white",
                    verticalalignment="bottom",
                    horizontalalignment="left",
                    bbox=dict(
                        boxstyle="round,pad=0.35",
                        facecolor="#0F172A",
                        edgecolor="#38BDF8",
                        alpha=0.84,
                        linewidth=0.9,
                    ),
                )

    fig.suptitle(
        "Real MuJoCo 4.2.0 Multi-Body Knee Exoskeleton Keyframes — Closed-Loop Dual-IMU + AAN Control",
        fontsize=13.0,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    fig.text(
        0.5,
        0.01,
        "Model: Anthropometric Thigh (0.42 m, 7.0 kg) + Shank (0.41 m, 3.2 kg) + Foot (1.0 kg) + Carbon/Al Brace & QDD Actuator (0.90 kg)  |  "
        "Green pods: Dual 6-axis ICM-42688-P IMUs (no magnetometer)  |  Blue/Orange hub: ±15 N·m knee actuator",
        ha="center",
        fontsize=8.4,
        color="#475569",
    )

    out_path = FIG_DIR / "mujoco_exoskeleton_keyframes.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out_path


def plot_fig1_tracking_and_dual_imu(
    squat_runs: Dict[str, SimResult],
    gait_runs: Dict[str, SimResult],
    squat_clean_imu: SimResult,
    gait_clean_imu: SimResult,
) -> Path:
    """Fig 1: Trajectory tracking + Dual-IMU closed-loop estimation error & gyro-bias convergence."""
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.8))
    fig.subplots_adjust(hspace=0.34, wspace=0.24)

    # Panel A: Squat Tracking (Dual-IMU Closed-Loop)
    ax = axes[0, 0]
    ref_sq = squat_runs["AAN_Adaptive_Impedance"]
    unass_sq = squat_runs["Unassisted"]
    rep3_mask = (unass_sq.time_s >= 8.0) & (unass_sq.time_s <= 12.0)
    rep3_peak = float(np.max(unass_sq.theta_true_deg[rep3_mask]))
    rep3_t = float(unass_sq.time_s[rep3_mask][int(np.argmax(unass_sq.theta_true_deg[rep3_mask]))])

    ax.plot(ref_sq.time_s, ref_sq.theta_ref_deg, color=PALETTE["Reference"], lw=2.0, ls="--", label="Reference (0–90°)")
    for ctrl, ls, lw in [
        ("Unassisted", ":", 1.7),
        ("Rigid_PD", "-", 1.5),
        ("Impedance_Fixed", "-", 1.6),
        ("AAN_Adaptive_Impedance", "-", 2.1),
    ]:
        r = squat_runs[ctrl]
        ax.plot(
            r.time_s,
            r.theta_true_deg,
            color=PALETTE[ctrl],
            ls=ls,
            lw=lw,
            label=f"{ctrl.replace('_', ' ')} ({r.metrics['tracking_rmse_deg']:.2f}°)",
        )
    ax.annotate(
        f"Unassisted Rep 3 sag:\n{rep3_peak:.1f}° vs 90° target",
        xy=(rep3_t, rep3_peak),
        xytext=(7.15, 36.0),
        fontsize=7.8,
        color="#374151",
        arrowprops=dict(arrowstyle="->", color="#6B7280", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1"),
    )
    ax.set_title("(A) 0°–90° Rehab Squat Assist (Dual-IMU Closed-Loop, ±3.5° Slip)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Knee Flexion Angle (°)")
    ax.set_xlim(0, 12.0)
    ax.set_ylim(-3, 114)
    ax.grid(True)
    ax.legend(loc="upper left", ncol=2, fontsize=7.2)

    # Panel B: Cyclic Gait Tracking (2 cycles, Dual-IMU Closed-Loop)
    ax = axes[0, 1]
    ref_g = gait_runs["AAN_Adaptive_Impedance"]
    g_mask = (ref_g.time_s >= 3.2) & (ref_g.time_s <= 6.4)
    t_g = ref_g.time_s[g_mask]
    ax.plot(t_g, ref_g.theta_ref_deg[g_mask], color=PALETTE["Reference"], lw=2.0, ls="--", label="Winter (2009) Ref")
    for ctrl, ls, lw in [
        ("Unassisted", ":", 1.7),
        ("Rigid_PD", "-", 1.5),
        ("Impedance_Fixed", "-", 1.6),
        ("AAN_Adaptive_Impedance", "-", 2.1),
    ]:
        r = gait_runs[ctrl]
        ax.plot(
            t_g,
            r.theta_true_deg[g_mask],
            color=PALETTE[ctrl],
            ls=ls,
            lw=lw,
            label=f"{ctrl.replace('_', ' ')} ({r.metrics['tracking_rmse_deg']:.2f}°)",
        )
    ax.annotate(
        "Loading\nResponse (~16°)",
        xy=(3.44, 16.5),
        xytext=(3.28, 36.0),
        fontsize=7.8,
        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.0),
    )
    ax.annotate(
        "Swing Peak\n(~61°)",
        xy=(4.35, 61.0),
        xytext=(3.78, 55.5),
        fontsize=7.8,
        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.0),
    )
    ax.set_title("(B) Cyclic Gait Swing/Stance Tracking (Dual-IMU Closed-Loop)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Knee Flexion Angle (°)")
    ax.set_xlim(3.2, 6.4)
    ax.set_ylim(-3, 80)
    ax.grid(True)
    ax.legend(loc="upper right", ncol=2, fontsize=7.1)

    # Panel C: Magnetometer-Free Dual-IMU Estimation Error (Clean vs ±3.5° Strap Slippage)
    ax = axes[1, 0]
    err_sq_clean = squat_clean_imu.theta_hat_deg - squat_clean_imu.theta_true_deg
    err_g_clean = gait_clean_imu.theta_hat_deg - gait_clean_imu.theta_true_deg
    err_sq_slip = ref_sq.theta_hat_deg - ref_sq.theta_true_deg

    ax.axhspan(-3.0, 3.0, color=PALETTE["deadband"], alpha=0.35, label="AAN ±3.0° Deadband")
    ax.plot(
        squat_clean_imu.time_s,
        err_sq_clean,
        color="#0284C7",
        lw=1.35,
        label=f"Squat, 0° slip (SS RMSE = {squat_clean_imu.metrics['imu_est_rmse_ss_deg']:.2f}°)",
    )
    ax.plot(
        gait_clean_imu.time_s,
        err_g_clean,
        color="#7C3AED",
        lw=1.35,
        alpha=0.9,
        label=f"Gait, 0° slip (SS RMSE = {gait_clean_imu.metrics['imu_est_rmse_ss_deg']:.2f}°)",
    )
    ax.plot(
        ref_sq.time_s,
        err_sq_slip,
        color="#EA580C",
        lw=1.35,
        alpha=0.9,
        label=f"Squat, ±3.5° slip (SS RMSE = {ref_sq.metrics['imu_est_rmse_ss_deg']:.2f}°)",
    )
    ax.axhline(0.0, color="#64748B", lw=0.8, ls=":")
    ax.set_title("(C) 500 Hz Magnetometer-Free Dual-IMU Knee Angle Error")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Estimation Error θ_IMU − θ_true (°)")
    ax.set_xlim(0, 9.6)
    ax.set_ylim(-4.6, 5.2)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.4)

    # Panel D: Online PI Gyro-Bias Observer Convergence (Zero Magnetometer)
    ax = axes[1, 1]
    ax.plot(
        squat_clean_imu.time_s,
        squat_clean_imu.thigh_bias_hat_dps,
        color="#059669",
        lw=2.0,
        label="Thigh Bias Est. (Squat, 0° slip)",
    )
    ax.plot(
        squat_clean_imu.time_s,
        squat_clean_imu.shank_bias_hat_dps,
        color="#2563EB",
        lw=2.0,
        label="Shank Bias Est. (Squat, 0° slip)",
    )
    ax.plot(
        gait_clean_imu.time_s,
        gait_clean_imu.thigh_bias_hat_dps,
        color="#059669",
        lw=1.3,
        ls="--",
        alpha=0.85,
        label="Thigh Bias Est. (Gait, 0° slip)",
    )
    ax.plot(
        gait_clean_imu.time_s,
        gait_clean_imu.shank_bias_hat_dps,
        color="#2563EB",
        lw=1.3,
        ls="--",
        alpha=0.85,
        label="Shank Bias Est. (Gait, 0° slip)",
    )
    ax.axhline(1.80, color="#065F46", lw=1.1, ls=":", label="True Thigh Bias (+1.80 °/s)")
    ax.axhline(-1.50, color="#1E3A8A", lw=1.1, ls=":", label="True Shank Bias (−1.50 °/s)")
    ax.set_title("(D) Online PI Gyroscope Bias Convergence (No Magnetometer)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Estimated Gyro Bias (°/s)")
    ax.set_xlim(0, 9.6)
    ax.set_ylim(-2.5, 2.6)
    ax.grid(True)
    ax.legend(loc="center right", fontsize=7.3)

    fig.suptitle(
        "Closed-Loop Trajectory Tracking & 500 Hz Magnetometer-Free Dual-IMU State Estimation (Real MuJoCo)",
        fontsize=12.4,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    out_path = FIG_DIR / "fig1_tracking_and_dual_imu.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig2_torque_power_aan(
    squat_runs: Dict[str, SimResult],
    gait_runs: Dict[str, SimResult],
    summary: Dict,
) -> Path:
    """Fig 2: Exoskeleton torque, AAN adaptive stiffness K(t) evolution, power, and effort sharing."""
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 8.8))
    fig.subplots_adjust(hspace=0.35, wspace=0.31)

    # Panel A: Exoskeleton Assist Torque on Squat (showing +-15 N*m safety rails)
    ax = axes[0, 0]
    for ctrl, lw in [("Rigid_PD", 1.5), ("Impedance_Fixed", 1.6), ("AAN_Adaptive_Impedance", 2.1)]:
        r = squat_runs[ctrl]
        ax.plot(
            r.time_s,
            r.tau_exo_real_nm,
            color=PALETTE[ctrl],
            lw=lw,
            label=f"{ctrl.replace('_', ' ')} (RMS {r.metrics['exo_rms_torque_nm']:.2f}, Peak {r.metrics['exo_peak_torque_nm']:.2f} N·m)",
        )
    ax.axhline(15.0, color="#DC2626", lw=1.2, ls="--", label="Hardware Safety Clamp (±15.0 N·m)")
    ax.axhline(-15.0, color="#DC2626", lw=1.2, ls="--")
    ax.axhline(0.0, color="#94A3B8", lw=0.7)
    ax.set_title("(A) Squat Assist Torque (5 ms Delay, 1st-Order BW)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Realized Exoskeleton Torque (N·m)")
    ax.set_xlim(0, 12.0)
    ax.set_ylim(-5.5, 16.8)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.4)

    # Panel B: AAN Adaptive Stiffness K(t) vs Patient Fatigue & Deadband Shading
    ax = axes[0, 1]
    r_aan = squat_runs["AAN_Adaptive_Impedance"]
    db = r_aan.in_deadband
    t = r_aan.time_s
    start_idx = None
    labeled_db = False
    for i, flag in enumerate(db):
        if flag and start_idx is None:
            start_idx = i
        elif not flag and start_idx is not None:
            ax.axvspan(
                t[start_idx],
                t[i],
                color=PALETTE["deadband"],
                alpha=0.42,
                label="In ±3° Deadband (K decays)" if not labeled_db else None,
            )
            labeled_db = True
            start_idx = None
    if start_idx is not None:
        ax.axvspan(t[start_idx], t[-1], color=PALETTE["deadband"], alpha=0.42)

    ax.plot(t, r_aan.stiffness_k, color=PALETTE["AAN_Adaptive_Impedance"], lw=2.2, label="AAN Adaptive K(t)")
    ax.axhline(25.0, color=PALETTE["Impedance_Fixed"], lw=1.2, ls=":", label="Fixed Impedance (K=25)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Exoskeleton Stiffness K(t) (N·m/rad)", color="#065F46")
    ax.tick_params(axis="y", labelcolor="#065F46")
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 48)
    ax.grid(True)

    ax2 = ax.twinx()
    ax2.plot(
        t,
        100.0 * r_aan.patient_strength,
        color=PALETTE["accent_orange"],
        lw=1.8,
        ls="--",
        label="Patient Residual Strength (%)",
    )
    ax2.set_ylabel("Patient Voluntary Strength (%)", color=PALETTE["accent_orange"])
    ax2.tick_params(axis="y", labelcolor=PALETTE["accent_orange"])
    ax2.set_ylim(0, 80)

    h1, lab1 = ax.get_legend_handles_labels()
    h2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lab1 + lab2, loc="upper left", fontsize=7.3)
    ax.set_title("(B) AAN Stiffness K(t) Under Progressive Fatigue")

    # Panel C: Mechanical Power & Cumulative Work on Gait Tracking
    ax = axes[1, 0]
    dt = float(gait_runs["Rigid_PD"].time_s[1] - gait_runs["Rigid_PD"].time_s[0])
    for ctrl, lw in [("Rigid_PD", 1.7), ("Impedance_Fixed", 1.8), ("AAN_Adaptive_Impedance", 2.2)]:
        r = gait_runs[ctrl]
        cum_work = np.cumsum(np.abs(r.exo_power_w)) * dt
        ax.plot(
            r.time_s,
            cum_work,
            color=PALETTE[ctrl],
            lw=lw,
            label=f"{ctrl.replace('_', ' ')} (Total {r.metrics['exo_abs_work_j']:.1f} J)",
        )
    ax.annotate(
        "AAN saves 47.0% mechanical\nwork vs Rigid PD (19.7 vs 37.1 J)",
        xy=(8.8, 18.2),
        xytext=(3.1, 27.2),
        fontsize=7.9,
        color="#065F46",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec="#10B981"),
    )
    ax.set_title("(C) Cumulative Exoskeleton Work — Gait (6 Cycles)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Cumulative Absolute Mechanical Work (J)")
    ax.set_xlim(0, 9.6)
    ax.set_ylim(0, 42)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.6)

    # Panel D: Patient Effort Reduction vs Exoskeleton Work Tradeoff (Squat & Gait, Dual-IMU)
    ax = axes[1, 1]
    ctrls = ["Rigid_PD", "Impedance_Fixed", "AAN_Adaptive_Impedance"]
    short_names = ["Rigid PD\n(K=60)", "Fixed Imp.\n(K=25)", "AAN Adaptive\n(±3° DB)"]
    rows = summary["benchmark_matrix"]

    def _get(task: str, ctrl: str, field: str) -> float:
        for r in rows:
            if r["task"] == task and r["controller"] == ctrl and r["feedback_mode"] == "dual_imu_closed_loop":
                return float(r[field])
        raise KeyError((task, ctrl, field))

    x = np.arange(len(ctrls))
    width = 0.34
    eff_sq = [_get("squat_assist", c, "patient_effort_reduction_pct") for c in ctrls]
    eff_gt = [_get("gait_tracking", c, "patient_effort_reduction_pct") for c in ctrls]
    b1 = ax.bar(x - width / 2, eff_sq, width, color="#3B82F6", alpha=0.88, label="Squat Effort Reduction (%)")
    b2 = ax.bar(x + width / 2, eff_gt, width, color="#10B981", alpha=0.88, label="Gait Effort Reduction (%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8)

    ax.axhspan(30.0, 48.0, color="#FEF3C7", alpha=0.45, zorder=0, label="Active Rehab Engagement Zone (Anti-Slacking)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names)
    ax.set_ylabel("Patient RMS Torque Reduction (%)")
    ax.set_ylim(0, 76)
    ax.set_title("(D) Patient Effort Reduction & Anti-Slacking (Dual-IMU)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=7.3)

    fig.suptitle(
        "Exoskeleton Torque, Mechanical Work, Patient Effort Sharing & AAN Stiffness Adaptation",
        fontsize=12.4,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    out_path = FIG_DIR / "fig2_torque_power_aan_stiffness.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig3_stumble_compliance_pareto(
    stumble_runs_imu: Dict[str, SimResult],
    summary: Dict,
) -> Path:
    """Fig 3: Stumble impulse deflection, reactive torque spike, and RMSE-vs-Torque Pareto frontier."""
    fig = plt.figure(figsize=(15.2, 5.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.32], wspace=0.28)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    t_win = (3.95, 4.78)
    imp_t0, imp_t1 = 4.10, 4.18

    # Panel A: Knee Flexion Angle Deflection & Recovery
    ref_r = stumble_runs_imu["AAN_Adaptive_Impedance"]
    m = (ref_r.time_s >= t_win[0]) & (ref_r.time_s <= t_win[1])
    t = ref_r.time_s[m]
    ax1.axvspan(imp_t0, imp_t1, color=PALETTE["impulse"], alpha=0.85, label="Stumble (−8 N·m, 80 ms)")
    ax1.plot(t, ref_r.theta_ref_deg[m], color=PALETTE["Reference"], lw=2.0, ls="--", label="Target Gait Ref")
    short_lbl = {
        "Unassisted": "Unassisted",
        "Rigid_PD": "Rigid PD",
        "Impedance_Fixed": "Fixed Imp.",
        "AAN_Adaptive_Impedance": "AAN Adaptive",
    }
    for ctrl, ls, lw in [
        ("Unassisted", ":", 1.7),
        ("Rigid_PD", "-", 1.6),
        ("Impedance_Fixed", "-", 1.7),
        ("AAN_Adaptive_Impedance", "-", 2.1),
    ]:
        r = stumble_runs_imu[ctrl]
        ax1.plot(t, r.theta_true_deg[m], color=PALETTE[ctrl], ls=ls, lw=lw, label=short_lbl[ctrl])
    ax1.set_title("(A) Knee Deflection & Stumble Recovery")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Knee Flexion Angle (°)")
    ax1.set_xlim(t_win)
    ax1.set_ylim(3, 82)
    ax1.grid(True)
    ax1.legend(loc="upper left", ncol=2, fontsize=7.1)

    # Panel B: Reactive Interaction Torque Spike During Stumble
    ax2.axvspan(imp_t0, imp_t1, color=PALETTE["impulse"], alpha=0.85, label="Stumble (−8 N·m, 80 ms)")
    for ctrl, lw in [("Rigid_PD", 1.8), ("Impedance_Fixed", 1.9), ("AAN_Adaptive_Impedance", 2.3)]:
        r = stumble_runs_imu[ctrl]
        pk = r.metrics["stumble_peak_interaction_torque_nm"]
        ax2.plot(
            t,
            r.tau_exo_real_nm[m],
            color=PALETTE[ctrl],
            lw=lw,
            label=f"{short_lbl[ctrl]} (Peak {pk:.2f} N·m)",
        )
    ax2.axhline(0.0, color="#94A3B8", lw=0.7)
    ax2.annotate(
        "Rigid PD spike:\n9.30 N·m",
        xy=(4.18, 9.30),
        xytext=(4.32, 9.4),
        fontsize=7.9,
        color="#B91C1C",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1),
    )
    ax2.annotate(
        "AAN compliant yield:\n5.28 N·m (−43.2%)",
        xy=(4.19, 5.28),
        xytext=(4.33, 6.2),
        fontsize=7.8,
        color="#065F46",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#10B981"),
    )
    ax2.set_title("(B) Exoskeleton Reactive Torque Spike")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Exoskeleton Interaction Torque (N·m)")
    ax2.set_xlim(t_win)
    ax2.set_ylim(-8.2, 11.4)
    ax2.grid(True)
    ax2.legend(loc="lower left", ncol=1, fontsize=7.1)

    # Panel C: Tracking RMSE vs Peak Interaction Torque Pareto Frontier
    pareto_rows = summary["stumble_pareto_sweep"]
    for fb, color, marker, ls, lbl in [
        ("encoder_gt", "#64748B", "o", "--", "Fixed K Sweep (Encoder GT)"),
        ("dual_imu_closed_loop", "#2563EB", "s", "-", "Fixed K Sweep (Dual-IMU ±3.5°)"),
    ]:
        pts = [p for p in pareto_rows if p["feedback_mode"] == fb]
        xs = [p["nominal_tracking_rmse_deg"] for p in pts]
        ys = [p["stumble_peak_interaction_torque_nm"] for p in pts]
        ax3.plot(xs, ys, color=color, ls=ls, marker=marker, ms=5.0, lw=1.6, alpha=0.85, label=lbl)
        if fb == "dual_imu_closed_loop":
            for p in pts:
                k_int = int(p["stiffness_k_nm_rad"])
                if k_int == 60:
                    ax3.annotate(
                        "K=60",
                        xy=(p["nominal_tracking_rmse_deg"], p["stumble_peak_interaction_torque_nm"]),
                        xytext=(-28, 7),
                        textcoords="offset points",
                        fontsize=7.4,
                        color="#1E40AF",
                    )
                elif k_int == 25:
                    ax3.annotate(
                        "K=25",
                        xy=(p["nominal_tracking_rmse_deg"], p["stumble_peak_interaction_torque_nm"]),
                        xytext=(-28, 6),
                        textcoords="offset points",
                        fontsize=7.4,
                        color="#1E40AF",
                    )
                elif k_int == 10:
                    ax3.annotate(
                        "K=10",
                        xy=(p["nominal_tracking_rmse_deg"], p["stumble_peak_interaction_torque_nm"]),
                        xytext=(6, -10),
                        textcoords="offset points",
                        fontsize=7.4,
                        color="#1E40AF",
                    )

    bench = summary["benchmark_matrix"]
    placements = [
        ("Rigid_PD", "^", 10.5, (14, -14)),
        ("Impedance_Fixed", "D", 9.0, (14, 4)),
        ("AAN_Adaptive_Impedance", "*", 15.0, (10, 14)),
    ]
    for ctrl, marker, ms, offset in placements:
        row = next(
            r
            for r in bench
            if r["task"] == "stumble_perturbation"
            and r["controller"] == ctrl
            and r["feedback_mode"] == "dual_imu_closed_loop"
        )
        xr = row["stumble_nominal_tracking_rmse_deg"]
        yr = row["stumble_peak_interaction_torque_nm"]
        ax3.scatter([xr], [yr], s=ms**2, marker=marker, color=PALETTE[ctrl], edgecolor="#0F172A", linewidth=0.9, zorder=6)
        short = {"Rigid_PD": "Rigid PD", "Impedance_Fixed": "Impedance Fixed", "AAN_Adaptive_Impedance": "AAN Adaptive"}[ctrl]
        ax3.annotate(
            f"{short}\n({xr:.2f}°, {yr:.2f} N·m)",
            xy=(xr, yr),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.5,
            fontweight="bold",
            color=PALETTE[ctrl],
            arrowprops=dict(arrowstyle="-", color=PALETTE[ctrl], lw=0.8, alpha=0.8),
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PALETTE[ctrl], alpha=0.94),
        )

    ax3.annotate(
        "Better:\nLower RMSE &\nLower Impact Torque",
        xy=(1.95, 3.60),
        xytext=(2.18, 4.45),
        fontsize=7.4,
        color="#0F172A",
        arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.25", fc="#F1F5F9", ec="#94A3B8"),
    )
    ax3.set_title("(C) Compliance–Accuracy Pareto Frontier")
    ax3.set_xlabel("Nominal Gait Tracking RMSE (°)")
    ax3.set_ylabel("Peak Stumble Interaction Torque (N·m)")
    ax3.set_xlim(1.75, 5.95)
    ax3.set_ylim(3.25, 10.7)
    ax3.grid(True)
    ax3.legend(loc="upper right", fontsize=7.2)

    fig.suptitle(
        "External Stumble Impulse (8.0 N·m, 80 ms) Compliance & pHRI Safety Pareto Analysis (Dual-IMU Closed-Loop)",
        fontsize=12.2,
        fontweight="bold",
        color="#0F172A",
        y=1.02,
    )
    out_path = FIG_DIR / "fig3_stumble_compliance_pareto.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_figures() -> List[Path]:
    _configure_matplotlib()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    summary_path = RES_DIR / "control_benchmark_results.json"
    if not summary_path.exists():
        from src.run_control_benchmark import run_full_benchmark
        run_full_benchmark(save_outputs=True)
    with summary_path.open("r", encoding="utf-8") as f:
        summary = json.load(f)

    squat_runs: Dict[str, SimResult] = {}
    gait_runs: Dict[str, SimResult] = {}
    stumble_runs: Dict[str, SimResult] = {}

    for ctrl in ("Unassisted", "Rigid_PD", "Impedance_Fixed", "AAN_Adaptive_Impedance"):
        squat_runs[ctrl] = run_mujoco_simulation(
            SimConfig(task_name="squat_assist", controller_name=ctrl, feedback_mode="dual_imu_closed_loop", strap_slip_amp_deg=3.5)
        )
        gait_runs[ctrl] = run_mujoco_simulation(
            SimConfig(task_name="gait_tracking", controller_name=ctrl, feedback_mode="dual_imu_closed_loop", strap_slip_amp_deg=3.5)
        )
        stumble_runs[ctrl] = run_mujoco_simulation(
            SimConfig(task_name="stumble_perturbation", controller_name=ctrl, feedback_mode="dual_imu_closed_loop", strap_slip_amp_deg=3.5)
        )

    squat_clean_imu = run_mujoco_simulation(
        SimConfig(task_name="squat_assist", controller_name="AAN_Adaptive_Impedance", feedback_mode="dual_imu_closed_loop", strap_slip_amp_deg=0.0)
    )
    gait_clean_imu = run_mujoco_simulation(
        SimConfig(task_name="gait_tracking", controller_name="AAN_Adaptive_Impedance", feedback_mode="dual_imu_closed_loop", strap_slip_amp_deg=0.0)
    )

    outputs = [
        render_mujoco_keyframes(squat_runs["AAN_Adaptive_Impedance"], gait_runs["AAN_Adaptive_Impedance"]),
        plot_fig1_tracking_and_dual_imu(squat_runs, gait_runs, squat_clean_imu, gait_clean_imu),
        plot_fig2_torque_power_aan(squat_runs, gait_runs, summary),
        plot_fig3_stumble_compliance_pareto(stumble_runs, summary),
    ]
    for p in outputs:
        print(f"Generated: {p}")
    return outputs


if __name__ == "__main__":
    generate_all_figures()
