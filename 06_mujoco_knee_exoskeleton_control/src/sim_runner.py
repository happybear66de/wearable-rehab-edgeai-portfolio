"""Real MuJoCo 4.2.0 closed-loop simulation engine for wearable knee exoskeleton control."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import mujoco
import numpy as np

from src.controllers import (
    ActuatorDynamics,
    BaseExoController,
    MAX_EXO_TORQUE_NM,
    WeakenedPatientModel,
    make_controller,
)
from src.dual_imu_estimator import (
    DualImuKneeEstimator,
    ImuNoiseConfig,
    WearableDualImuSensorModel,
)
from src.trajectories import get_task_spec

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "knee_exoskeleton.xml"


@dataclass
class SimConfig:
    """Configuration for a single MuJoCo closed-loop control rollout."""

    task_name: str = "squat_assist"
    controller_name: str = "AAN_Adaptive_Impedance"
    feedback_mode: str = "dual_imu_closed_loop"  # "encoder_gt" or "dual_imu_closed_loop"
    strap_slip_amp_deg: float = 3.5
    enable_lever_arm_comp: bool = True
    controller_kwargs: Dict[str, float] = field(default_factory=dict)
    imu_noise_config: Optional[ImuNoiseConfig] = None
    ctrl_freq_hz: float = 500.0
    actuator_delay_s: float = 0.005
    actuator_tau_s: float = 0.015
    max_exo_torque_nm: float = MAX_EXO_TORQUE_NM
    seed: int = 42
    model_path: Path = DEFAULT_MODEL_PATH


@dataclass
class SimResult:
    """Full telemetry arrays (at 500 Hz) and summary metrics from a MuJoCo rollout."""

    config: SimConfig
    time_s: np.ndarray
    theta_ref_deg: np.ndarray
    dtheta_ref_dps: np.ndarray
    theta_true_deg: np.ndarray
    dtheta_true_dps: np.ndarray
    theta_hat_deg: np.ndarray
    dtheta_hat_dps: np.ndarray
    hip_true_deg: np.ndarray
    hip_ref_deg: np.ndarray
    tau_exo_cmd_nm: np.ndarray
    tau_exo_real_nm: np.ndarray
    tau_human_nm: np.ndarray
    tau_ext_nm: np.ndarray
    exo_power_w: np.ndarray
    human_power_w: np.ndarray
    stiffness_k: np.ndarray
    damping_b: np.ndarray
    in_deadband: np.ndarray
    patient_strength: np.ndarray
    thigh_bias_hat_dps: np.ndarray
    shank_bias_hat_dps: np.ndarray
    net_strap_slip_deg: np.ndarray
    accel_trust_weight: np.ndarray
    metrics: Dict[str, float]


def run_mujoco_simulation(
    cfg: SimConfig,
    controller_override: Optional[BaseExoController] = None,
) -> SimResult:
    """Run a deterministic real MuJoCo 4.2.0 simulation at 1 kHz physics / 500 Hz control."""
    if cfg.feedback_mode not in ("encoder_gt", "dual_imu_closed_loop"):
        raise ValueError(f"Unsupported feedback_mode: {cfg.feedback_mode!r}")

    task = get_task_spec(cfg.task_name)
    model = mujoco.MjModel.from_xml_path(str(cfg.model_path))
    data = mujoco.MjData(model)

    dt_phys = float(model.opt.timestep)  # 0.001 s (1 kHz)
    dt_ctrl = 1.0 / float(cfg.ctrl_freq_hz)  # 0.002 s (500 Hz)
    ctrl_decim = max(1, int(round(dt_ctrl / dt_phys)))
    dt_ctrl_exact = ctrl_decim * dt_phys

    # Resolve MuJoCo joint/actuator/sensor indices
    hip_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hip_joint")
    knee_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "knee_joint")
    hip_qpos_adr = int(model.jnt_qposadr[hip_jnt_id])
    knee_qpos_adr = int(model.jnt_qposadr[knee_jnt_id])
    hip_dof_adr = int(model.jnt_dofadr[hip_jnt_id])
    knee_dof_adr = int(model.jnt_dofadr[knee_jnt_id])

    hip_act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "hip_drive_torque")
    human_act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "human_muscle_torque")
    exo_act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "exo_assist_torque")

    # Initialize posture smoothly to match reference at t=0
    ref0 = task["ref_fn"](0.0)
    data.qpos[hip_qpos_adr] = ref0.hip_pos_rad
    data.qpos[knee_qpos_adr] = ref0.knee_pos_rad
    data.qvel[hip_dof_adr] = ref0.hip_vel_rad_s
    data.qvel[knee_dof_adr] = ref0.knee_vel_rad_s

    # Initialize forward dynamics with static gravity-hold balance so t=0 accelerometers
    # reflect realistic quasi-static initial posture rather than unactuated free-fall.
    mujoco.mj_forward(model, data)
    data.ctrl[hip_act_id] = float(np.clip(data.qfrc_bias[hip_dof_adr], -90.0, 90.0))
    data.ctrl[human_act_id] = float(
        np.clip(data.qfrc_bias[knee_dof_adr] - data.qfrc_passive[knee_dof_adr], -12.0, 12.0)
    )
    data.ctrl[exo_act_id] = 0.0
    mujoco.mj_forward(model, data)

    # Instantiate patient, controller, actuator, and wearable Dual-IMU pipeline
    patient = WeakenedPatientModel(
        dt_ctrl=dt_ctrl_exact,
        duration_s=task["duration_s"],
        strength_start=task["patient_strength_start"],
        strength_end=task["patient_strength_end"],
        seed=cfg.seed + 100,
    )
    controller = (
        controller_override
        if controller_override is not None
        else make_controller(cfg.controller_name, **cfg.controller_kwargs)
    )
    controller.reset()

    actuator = ActuatorDynamics(
        dt_physics=dt_phys,
        delay_s=cfg.actuator_delay_s,
        time_constant_s=cfg.actuator_tau_s,
        max_torque_nm=cfg.max_exo_torque_nm,
    )

    noise_cfg = (
        cfg.imu_noise_config
        if cfg.imu_noise_config is not None
        else ImuNoiseConfig(strap_slip_amp_deg=cfg.strap_slip_amp_deg, seed=cfg.seed)
    )
    imu_sensor_model = WearableDualImuSensorModel(noise_cfg)
    imu_estimator = DualImuKneeEstimator(
        dt=dt_ctrl_exact,
        enable_lever_arm_comp=cfg.enable_lever_arm_comp,
    )

    # Pre-allocate 500 Hz telemetry buffers
    n_ctrl_steps = int(round(task["duration_s"] / dt_ctrl_exact))
    time_s = np.zeros(n_ctrl_steps, dtype=np.float64)
    theta_ref_deg = np.zeros(n_ctrl_steps, dtype=np.float64)
    dtheta_ref_dps = np.zeros(n_ctrl_steps, dtype=np.float64)
    theta_true_deg = np.zeros(n_ctrl_steps, dtype=np.float64)
    dtheta_true_dps = np.zeros(n_ctrl_steps, dtype=np.float64)
    theta_hat_deg = np.zeros(n_ctrl_steps, dtype=np.float64)
    dtheta_hat_dps = np.zeros(n_ctrl_steps, dtype=np.float64)
    hip_true_deg = np.zeros(n_ctrl_steps, dtype=np.float64)
    hip_ref_deg = np.zeros(n_ctrl_steps, dtype=np.float64)
    tau_exo_cmd_nm = np.zeros(n_ctrl_steps, dtype=np.float64)
    tau_exo_real_nm = np.zeros(n_ctrl_steps, dtype=np.float64)
    tau_human_nm = np.zeros(n_ctrl_steps, dtype=np.float64)
    tau_ext_nm = np.zeros(n_ctrl_steps, dtype=np.float64)
    exo_power_w = np.zeros(n_ctrl_steps, dtype=np.float64)
    human_power_w = np.zeros(n_ctrl_steps, dtype=np.float64)
    stiffness_k = np.zeros(n_ctrl_steps, dtype=np.float64)
    damping_b = np.zeros(n_ctrl_steps, dtype=np.float64)
    in_deadband = np.zeros(n_ctrl_steps, dtype=bool)
    patient_strength = np.zeros(n_ctrl_steps, dtype=np.float64)
    thigh_bias_hat_dps = np.zeros(n_ctrl_steps, dtype=np.float64)
    shank_bias_hat_dps = np.zeros(n_ctrl_steps, dtype=np.float64)
    net_strap_slip_deg = np.zeros(n_ctrl_steps, dtype=np.float64)
    accel_trust_weight = np.zeros(n_ctrl_steps, dtype=np.float64)

    last_exo_real = 0.0

    for k in range(n_ctrl_steps):
        t = k * dt_ctrl_exact
        ref = task["ref_fn"](t)

        # Ground-truth MuJoCo joint states
        q_hip = float(data.qpos[hip_qpos_adr])
        dq_hip = float(data.qvel[hip_dof_adr])
        q_knee = float(data.qpos[knee_qpos_adr])
        dq_knee = float(data.qvel[knee_dof_adr])

        # Read REAL MuJoCo on-body <accelerometer> and <gyro> sensor vectors
        t_acc_clean = data.sensor("thigh_accel").data.copy()
        t_gyro_clean = data.sensor("thigh_gyro").data.copy()
        s_acc_clean = data.sensor("shank_accel").data.copy()
        s_gyro_clean = data.sensor("shank_gyro").data.copy()

        # Corrupt with ICM-42688-P noise + gyro bias drift + configurable strap slippage
        t_acc_m, t_gyro_m, s_acc_m, s_gyro_m, slip_deg = imu_sensor_model.corrupt(
            t=t,
            dt=dt_ctrl_exact,
            thigh_acc_clean=t_acc_clean,
            thigh_gyro_clean=t_gyro_clean,
            shank_acc_clean=s_acc_clean,
            shank_gyro_clean=s_gyro_clean,
            exo_torque_nm=last_exo_real,
        )

        # Update 500 Hz magnetometer-free Dual-IMU estimator (always logged even in encoder_gt mode)
        est = imu_estimator.update(t_acc_m, t_gyro_m, s_acc_m, s_gyro_m)

        # Select feedback signal feeding the exoskeleton controller
        if cfg.feedback_mode == "encoder_gt":
            theta_fb = q_knee
            dtheta_fb = dq_knee
        else:
            theta_fb = est.knee_angle_rad
            dtheta_fb = est.knee_vel_rad_s

        # Exoskeleton controller command at 500 Hz
        ctrl_info = controller.compute(
            dt=dt_ctrl_exact,
            theta_ref=ref.knee_pos_rad,
            dtheta_ref=ref.knee_vel_rad_s,
            theta_meas=theta_fb,
            dtheta_meas=dtheta_fb,
        )

        # Weakened human voluntary muscle torque (uses true proprioception w/ physiological delay)
        phi_shank_world = q_hip + q_knee
        tau_human = patient.compute_torque(
            t=t,
            theta_ref=ref.knee_pos_rad,
            dtheta_ref=ref.knee_vel_rad_s,
            theta_true=q_knee,
            dtheta_true=dq_knee,
            phi_shank_world=phi_shank_world,
        )

        # Log 500 Hz state before stepping physics
        time_s[k] = t
        theta_ref_deg[k] = math.degrees(ref.knee_pos_rad)
        dtheta_ref_dps[k] = math.degrees(ref.knee_vel_rad_s)
        theta_true_deg[k] = math.degrees(q_knee)
        dtheta_true_dps[k] = math.degrees(dq_knee)
        theta_hat_deg[k] = math.degrees(est.knee_angle_rad)
        dtheta_hat_dps[k] = math.degrees(est.knee_vel_rad_s)
        hip_true_deg[k] = math.degrees(q_hip)
        hip_ref_deg[k] = math.degrees(ref.hip_pos_rad)
        tau_exo_cmd_nm[k] = ctrl_info.cmd_torque_nm
        tau_human_nm[k] = tau_human
        tau_ext_nm[k] = ref.ext_disturbance_nm
        stiffness_k[k] = ctrl_info.stiffness_nm_rad
        damping_b[k] = ctrl_info.damping_nms_rad
        in_deadband[k] = ctrl_info.in_deadband
        patient_strength[k] = patient.strength_at(t)
        thigh_bias_hat_dps[k] = est.thigh_bias_dps
        shank_bias_hat_dps[k] = est.shank_bias_dps
        net_strap_slip_deg[k] = slip_deg
        accel_trust_weight[k] = est.accel_trust_weight

        # Advance real MuJoCo physics for ctrl_decim steps (2 steps @ 1 kHz = 2 ms)
        exo_real_step = last_exo_real
        for sub in range(ctrl_decim):
            t_sub = t + sub * dt_phys
            ref_sub = task["ref_fn"](t_sub)

            # BWS rig / intact hip servo with gravity compensation
            qh_s = float(data.qpos[hip_qpos_adr])
            dqh_s = float(data.qvel[hip_dof_adr])
            tau_hip = (
                float(data.qfrc_bias[hip_dof_adr])
                + 240.0 * (ref_sub.hip_pos_rad - qh_s)
                + 24.0 * (ref_sub.hip_vel_rad_s - dqh_s)
            )
            tau_hip = float(np.clip(tau_hip, -90.0, 90.0))

            # Advance realistic 5 ms delayed, 1st-order lagged, +-15 N*m clamped exoskeleton actuator
            exo_real_step = actuator.step(ctrl_info.cmd_torque_nm)

            data.ctrl[hip_act_id] = tau_hip
            data.ctrl[human_act_id] = tau_human
            data.ctrl[exo_act_id] = exo_real_step
            data.qfrc_applied[:] = 0.0
            data.qfrc_applied[knee_dof_adr] = ref_sub.ext_disturbance_nm

            mujoco.mj_step(model, data)

        last_exo_real = exo_real_step
        tau_exo_real_nm[k] = exo_real_step
        dq_knee_end = float(data.qvel[knee_dof_adr])
        exo_power_w[k] = exo_real_step * dq_knee_end
        human_power_w[k] = tau_human * dq_knee_end

    # Compute exact engineering metrics
    track_err_deg = theta_ref_deg - theta_true_deg
    imu_err_deg = theta_hat_deg - theta_true_deg
    imu_vel_err_dps = dtheta_hat_dps - dtheta_true_dps

    ss_mask = time_s >= 2.0
    tracking_rmse_deg = float(np.sqrt(np.mean(track_err_deg**2)))
    tracking_max_err_deg = float(np.max(np.abs(track_err_deg)))
    rom_achieved_deg = float(np.max(theta_true_deg) - np.min(theta_true_deg))
    rom_target_deg = float(np.max(theta_ref_deg) - np.min(theta_ref_deg))

    imu_est_rmse_deg = float(np.sqrt(np.mean(imu_err_deg**2)))
    imu_est_rmse_ss_deg = (
        float(np.sqrt(np.mean(imu_err_deg[ss_mask] ** 2)))
        if np.any(ss_mask)
        else imu_est_rmse_deg
    )
    imu_vel_rmse_dps = float(np.sqrt(np.mean(imu_vel_err_dps**2)))

    exo_peak_torque_nm = float(np.max(np.abs(tau_exo_real_nm)))
    exo_rms_torque_nm = float(np.sqrt(np.mean(tau_exo_real_nm**2)))
    exo_abs_work_j = float(np.sum(np.abs(exo_power_w)) * dt_ctrl_exact)
    exo_pos_work_j = float(np.sum(np.maximum(exo_power_w, 0.0)) * dt_ctrl_exact)
    exo_net_work_j = float(np.sum(exo_power_w) * dt_ctrl_exact)

    human_peak_torque_nm = float(np.max(np.abs(tau_human_nm)))
    human_rms_torque_nm = float(np.sqrt(np.mean(tau_human_nm**2)))
    human_abs_work_j = float(np.sum(np.abs(human_power_w)) * dt_ctrl_exact)

    metrics: Dict[str, float] = {
        "tracking_rmse_deg": round(tracking_rmse_deg, 4),
        "tracking_max_err_deg": round(tracking_max_err_deg, 4),
        "rom_target_deg": round(rom_target_deg, 3),
        "rom_achieved_deg": round(rom_achieved_deg, 3),
        "imu_est_rmse_deg": round(imu_est_rmse_deg, 4),
        "imu_est_rmse_ss_deg": round(imu_est_rmse_ss_deg, 4),
        "imu_vel_rmse_dps": round(imu_vel_rmse_dps, 3),
        "imu_final_thigh_bias_dps": round(float(thigh_bias_hat_dps[-1]), 3),
        "imu_final_shank_bias_dps": round(float(shank_bias_hat_dps[-1]), 3),
        "exo_peak_torque_nm": round(exo_peak_torque_nm, 4),
        "exo_rms_torque_nm": round(exo_rms_torque_nm, 4),
        "exo_abs_work_j": round(exo_abs_work_j, 4),
        "exo_pos_work_j": round(exo_pos_work_j, 4),
        "exo_net_work_j": round(exo_net_work_j, 4),
        "human_peak_torque_nm": round(human_peak_torque_nm, 4),
        "human_rms_torque_nm": round(human_rms_torque_nm, 4),
        "human_abs_work_j": round(human_abs_work_j, 4),
        "aan_mean_stiffness_nm_rad": round(float(np.mean(stiffness_k)), 3),
        "aan_min_stiffness_nm_rad": round(float(np.min(stiffness_k)), 3),
        "aan_max_stiffness_nm_rad": round(float(np.max(stiffness_k)), 3),
        "aan_deadband_fraction_pct": round(100.0 * float(np.mean(in_deadband)), 2),
    }

    # Stumble impulse-specific compliance & recovery metrics
    if task["impulse_window_s"] is not None:
        t0, t1 = task["impulse_window_s"]
        pre_mask = (time_s >= t0 - 0.10) & (time_s < t0)
        imp_mask = (time_s >= t0) & (time_s <= t1 + 0.25)
        post_mask = time_s >= t1

        pre_tau_rms = float(np.sqrt(np.mean(tau_exo_real_nm[pre_mask] ** 2)))
        peak_inter_torque = float(np.max(np.abs(tau_exo_real_nm[imp_mask])))
        peak_deflection_deg = float(np.max(np.abs(track_err_deg[imp_mask])))

        # Recovery time: time after impulse end (t1) until |track_err| stays <= 6.0 deg for 0.10 s
        post_t = time_s[post_mask]
        post_err = np.abs(track_err_deg[post_mask])
        hold_steps = int(round(0.10 / dt_ctrl_exact))
        recovery_s = float(post_t[-1] - t1)
        for idx in range(len(post_err) - hold_steps):
            if np.all(post_err[idx : idx + hold_steps] <= 6.0):
                recovery_s = float(post_t[idx] - t1)
                break

        # Non-stumble tracking RMSE (excluding the 0.45 s impact/recovery transient)
        clean_mask = (time_s < t0) | (time_s > t1 + 0.45)
        nominal_rmse_deg = float(np.sqrt(np.mean(track_err_deg[clean_mask] ** 2)))

        metrics["stumble_peak_interaction_torque_nm"] = round(peak_inter_torque, 4)
        metrics["stumble_pre_torque_rms_nm"] = round(pre_tau_rms, 4)
        metrics["stumble_peak_deflection_deg"] = round(peak_deflection_deg, 4)
        metrics["stumble_recovery_time_s"] = round(recovery_s, 4)
        metrics["stumble_nominal_tracking_rmse_deg"] = round(nominal_rmse_deg, 4)
    else:
        metrics["stumble_peak_interaction_torque_nm"] = float("nan")
        metrics["stumble_pre_torque_rms_nm"] = float("nan")
        metrics["stumble_peak_deflection_deg"] = float("nan")
        metrics["stumble_recovery_time_s"] = float("nan")
        metrics["stumble_nominal_tracking_rmse_deg"] = float("nan")

    return SimResult(
        config=cfg,
        time_s=time_s,
        theta_ref_deg=theta_ref_deg,
        dtheta_ref_dps=dtheta_ref_dps,
        theta_true_deg=theta_true_deg,
        dtheta_true_dps=dtheta_true_dps,
        theta_hat_deg=theta_hat_deg,
        dtheta_hat_dps=dtheta_hat_dps,
        hip_true_deg=hip_true_deg,
        hip_ref_deg=hip_ref_deg,
        tau_exo_cmd_nm=tau_exo_cmd_nm,
        tau_exo_real_nm=tau_exo_real_nm,
        tau_human_nm=tau_human_nm,
        tau_ext_nm=tau_ext_nm,
        exo_power_w=exo_power_w,
        human_power_w=human_power_w,
        stiffness_k=stiffness_k,
        damping_b=damping_b,
        in_deadband=in_deadband,
        patient_strength=patient_strength,
        thigh_bias_hat_dps=thigh_bias_hat_dps,
        shank_bias_hat_dps=shank_bias_hat_dps,
        net_strap_slip_deg=net_strap_slip_deg,
        accel_trust_weight=accel_trust_weight,
        metrics=metrics,
    )
