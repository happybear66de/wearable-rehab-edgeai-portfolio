"""Full closed-loop MuJoCo knee exoskeleton control & Dual-IMU estimation benchmark.

Executes REAL DeepMind MuJoCo simulations across:
  - 3 biomechanical tasks: squat_assist, gait_tracking, stumble_perturbation
  - 4 control strategies : Unassisted, Rigid_PD, Impedance_Fixed, AAN_Adaptive_Impedance
  - 2 feedback modes     : encoder_gt & dual_imu_closed_loop (ICM-42688-P + gyro bias + strap slip)
  - Strap-slippage robustness sweep (0.0 deg, 3.0 deg, 5.0 deg)
  - Stumble compliance Pareto sweep (K = 10..60 N*m/rad)

Exports exact verified metrics to:
  - results/control_benchmark_results.json
  - results/control_benchmark_results.csv
"""

from __future__ import annotations

import csv
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List

import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.controllers import FixedImpedanceController, MAX_EXO_TORQUE_NM
from src.sim_runner import SimConfig, SimResult, run_mujoco_simulation

TASKS = ("squat_assist", "gait_tracking", "stumble_perturbation")
CONTROLLERS = ("Unassisted", "Rigid_PD", "Impedance_Fixed", "AAN_Adaptive_Impedance")
FEEDBACK_MODES = ("encoder_gt", "dual_imu_closed_loop")
DEFAULT_STRAP_SLIP_DEG = 3.5


def _clean_json(val: Any) -> Any:
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return None
    if isinstance(val, dict):
        return {k: _clean_json(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_clean_json(v) for v in val]
    return val


def run_full_benchmark(save_outputs: bool = True) -> Dict[str, Any]:
    """Execute the complete MuJoCo benchmark suite and optionally save JSON/CSV."""
    records: List[Dict[str, Any]] = []
    rollouts: Dict[str, SimResult] = {}

    # 1. Core 3 tasks x 4 controllers x 2 feedback modes = 24 real MuJoCo rollouts
    unassisted_human_rms: Dict[str, float] = {}
    unassisted_human_work: Dict[str, float] = {}

    for task in TASKS:
        for fb in FEEDBACK_MODES:
            for ctrl in CONTROLLERS:
                cfg = SimConfig(
                    task_name=task,
                    controller_name=ctrl,
                    feedback_mode=fb,
                    strap_slip_amp_deg=DEFAULT_STRAP_SLIP_DEG,
                    seed=42,
                )
                res = run_mujoco_simulation(cfg)
                key = f"{task}__{ctrl}__{fb}"
                rollouts[key] = res

                # Verify strict hardware torque safety constraint on every single rollout
                assert res.metrics["exo_peak_torque_nm"] <= MAX_EXO_TORQUE_NM + 1e-6, (
                    f"Torque safety violation on {key}: {res.metrics['exo_peak_torque_nm']}"
                )

                if ctrl == "Unassisted":
                    unassisted_human_rms[f"{task}__{fb}"] = res.metrics["human_rms_torque_nm"]
                    unassisted_human_work[f"{task}__{fb}"] = res.metrics["human_abs_work_j"]

    for task in TASKS:
        for fb in FEEDBACK_MODES:
            base_rms = unassisted_human_rms[f"{task}__{fb}"]
            base_work = unassisted_human_work[f"{task}__{fb}"]
            for ctrl in CONTROLLERS:
                key = f"{task}__{ctrl}__{fb}"
                res = rollouts[key]
                effort_red_rms = (
                    100.0 * (1.0 - res.metrics["human_rms_torque_nm"] / max(base_rms, 1e-9))
                )
                effort_red_work = (
                    100.0 * (1.0 - res.metrics["human_abs_work_j"] / max(base_work, 1e-9))
                )
                res.metrics["patient_effort_reduction_pct"] = round(effort_red_rms, 2)
                res.metrics["patient_work_reduction_pct"] = round(effort_red_work, 2)

                row: Dict[str, Any] = {
                    "task": task,
                    "controller": ctrl,
                    "feedback_mode": fb,
                    "strap_slip_amp_deg": DEFAULT_STRAP_SLIP_DEG,
                    **res.metrics,
                }
                records.append(row)

    # 2. Strap-slippage robustness sweep (0.0 deg, 3.0 deg, 5.0 deg) on Squat & Gait
    slip_sweep: List[Dict[str, Any]] = []
    for task in ("squat_assist", "gait_tracking"):
        for slip_deg in (0.0, 3.0, 5.0):
            for ctrl in ("Rigid_PD", "Impedance_Fixed", "AAN_Adaptive_Impedance"):
                cfg = SimConfig(
                    task_name=task,
                    controller_name=ctrl,
                    feedback_mode="dual_imu_closed_loop",
                    strap_slip_amp_deg=slip_deg,
                    seed=42,
                )
                res = run_mujoco_simulation(cfg)
                slip_sweep.append(
                    {
                        "task": task,
                        "controller": ctrl,
                        "strap_slip_amp_deg": slip_deg,
                        "tracking_rmse_deg": res.metrics["tracking_rmse_deg"],
                        "imu_est_rmse_deg": res.metrics["imu_est_rmse_deg"],
                        "imu_est_rmse_ss_deg": res.metrics["imu_est_rmse_ss_deg"],
                        "exo_rms_torque_nm": res.metrics["exo_rms_torque_nm"],
                        "exo_peak_torque_nm": res.metrics["exo_peak_torque_nm"],
                    }
                )

    # 3. Stumble perturbation compliance Pareto sweep (Fixed Impedance K = 10..60 N*m/rad)
    pareto_sweep: List[Dict[str, Any]] = []
    for fb in FEEDBACK_MODES:
        for k_val in (10.0, 15.0, 20.0, 25.0, 35.0, 45.0, 60.0):
            b_val = round(0.55 * math.sqrt(k_val), 3)
            cfg = SimConfig(
                task_name="stumble_perturbation",
                controller_name="Impedance_Fixed",
                feedback_mode=fb,
                strap_slip_amp_deg=DEFAULT_STRAP_SLIP_DEG,
                seed=42,
            )
            custom_ctrl = FixedImpedanceController(stiffness_k=k_val, damping_b=b_val)
            res = run_mujoco_simulation(cfg, controller_override=custom_ctrl)
            pareto_sweep.append(
                {
                    "feedback_mode": fb,
                    "stiffness_k_nm_rad": k_val,
                    "damping_b_nms_rad": b_val,
                    "tracking_rmse_deg": res.metrics["tracking_rmse_deg"],
                    "nominal_tracking_rmse_deg": res.metrics["stumble_nominal_tracking_rmse_deg"],
                    "stumble_peak_interaction_torque_nm": res.metrics[
                        "stumble_peak_interaction_torque_nm"
                    ],
                    "stumble_peak_deflection_deg": res.metrics["stumble_peak_deflection_deg"],
                    "stumble_recovery_time_s": res.metrics["stumble_recovery_time_s"],
                }
            )

    summary = {
        "metadata": {
            "physics_engine": f"MuJoCo {mujoco.__version__}",
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "physics_rate_hz": 1000,
            "control_imu_rate_hz": 500,
            "actuator_delay_ms": 5.0,
            "actuator_tau_ms": 15.0,
            "max_exo_torque_nm": MAX_EXO_TORQUE_NM,
            "default_strap_slip_amp_deg": DEFAULT_STRAP_SLIP_DEG,
            "imu_gyro_bias_dps": {"thigh": 1.8, "shank": -1.5},
            "honesty_note": (
                "All telemetry and metrics are generated via real DeepMind MuJoCo multi-body "
                "physics simulation (RK4 1 kHz) with synthetic ICM-42688-P sensor noise, gyro "
                "bias drift, and strap-slippage modeling — pending physical exoskeleton bench testing."
            ),
        },
        "benchmark_matrix": records,
        "strap_slippage_sweep": slip_sweep,
        "stumble_pareto_sweep": pareto_sweep,
    }

    if save_outputs:
        results_dir = PROJECT_ROOT / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        json_path = results_dir / "control_benchmark_results.json"
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(_clean_json(summary), f, indent=2)

        csv_path = results_dir / "control_benchmark_results.csv"
        fieldnames = list(records[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in records:
                writer.writerow(_clean_json(r))

    return {"summary": summary, "rollouts": rollouts}


def _print_table(records: List[Dict[str, Any]]) -> None:
    hdr = (
        f"{'Task':<20} {'Feedback':<20} {'Controller':<22} "
        f"{'RMSE(°)':>8} {'MaxE(°)':>8} {'IMU_SS(°)':>9} "
        f"{'Peakτ':>7} {'RMSτ':>7} {'Work(J)':>8} {'EffRed%':>8} {'Stmbτ':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in records:
        stmb = r["stumble_peak_interaction_torque_nm"]
        stmb_str = f"{stmb:7.2f}" if (stmb is not None and not math.isnan(stmb)) else "    N/A"
        print(
            f"{r['task']:<20} {r['feedback_mode']:<20} {r['controller']:<22} "
            f"{r['tracking_rmse_deg']:8.2f} {r['tracking_max_err_deg']:8.2f} "
            f"{r['imu_est_rmse_ss_deg']:9.2f} "
            f"{r['exo_peak_torque_nm']:7.2f} {r['exo_rms_torque_nm']:7.2f} "
            f"{r['exo_abs_work_j']:8.2f} {r['patient_effort_reduction_pct']:8.1f} {stmb_str}"
        )


if __name__ == "__main__":
    out = run_full_benchmark(save_outputs=True)
    print("\n=== REAL MUJOCO KNEE EXOSKELETON CONTROL BENCHMARK ===")
    _print_table(out["summary"]["benchmark_matrix"])
    print("\n=== STRAP SLIPPAGE ROBUSTNESS SWEEP (CLOSED-LOOP DUAL-IMU) ===")
    for row in out["summary"]["strap_slippage_sweep"]:
        print(
            f"  {row['task']:<14} slip=±{row['strap_slip_amp_deg']:.1f}°  "
            f"{row['controller']:<22} track_RMSE={row['tracking_rmse_deg']:5.2f}°  "
            f"imu_SS_RMSE={row['imu_est_rmse_ss_deg']:4.2f}°  exo_RMS={row['exo_rms_torque_nm']:5.2f} N·m"
        )
