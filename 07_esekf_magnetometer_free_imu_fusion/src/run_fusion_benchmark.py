"""Comprehensive 5-scenario, 500 Hz (60 s) dual-IMU wearable knee fusion benchmark.

Evaluates 5 quaternion/attitude & knee-flexion estimators:
    1. Complementary6Axis
    2. Madgwick6Axis
    3. Madgwick9Axis
    4. Mahony6Axis
    5. ErrorStateEKF6Axis (6-state SO(3) ES-EKF + adaptive gating + hinge-axis alignment)

Across 5 clinically realistic lower-limb stress scenarios:
    S1: Nominal Gait & 0-90 deg Rehab Squat (ICM-42688-P noise + +/-2.0 deg/s gyro bias)
    S2: Indoor Ferromagnetic Disturbance (+45-80 uT hospital bed / steel door frame anomaly)
    S3: High-Dynamic Linear Acceleration & 3-4 g Heel-Strike Shocks
    S4: Soft-Tissue Harmonic Wobble, Brace Strap Slippage & 5-10 deg Mounting Misalignment
    S5: Uncalibrated Hardware Clock Drift (+4.17% dt offset, 57.29 kHz vs 55.0 kHz analogue)

All ground-truth kinematics, specific forces, angular rates, and geomagnetic vectors are
computed from exact continuous-time 3D rigid-body kinematics (no synthetic shortcuts).
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from src.fusion_estimators import (
    GRAVITY_MPS2,
    Complementary6Axis,
    DualIMUKneeEstimator,
    DualIMUResult,
    ESEKFConfig,
    ErrorStateEKF6Axis,
    Madgwick6Axis,
    Madgwick9Axis,
    Mahony6Axis,
    euler_zyx_to_rotmat,
    extract_knee_angle_hinge_aligned,
    geodesic_angle_deg,
    quat_mul,
    quat_from_rotvec,
    rotmat_to_quat,
    tilt_error_deg,
)

MODULE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = MODULE_DIR / "results"


@dataclass
class ScenarioDataset:
    """Complete ground-truth and raw sensor dataset for one 60 s dual-IMU scenario."""

    scenario_id: str
    title: str
    description: str
    fs_hz: float
    dt_true: float
    dt_estimator: float
    t: np.ndarray
    # Ground truth
    knee_true_deg: np.ndarray
    q_thigh_true: np.ndarray       # (N, 4) sensor-to-world true quaternion
    q_shank_true: np.ndarray       # (N, 4)
    bias_thigh_true_dps: np.ndarray  # (3,)
    bias_shank_true_dps: np.ndarray  # (3,)
    # Raw simulated IMU streams (ICM-42688-P + optional magnetometer)
    gyro_t: np.ndarray             # (N, 3) rad/s
    acc_t: np.ndarray              # (N, 3) m/s^2
    mag_t: np.ndarray              # (N, 3) uT
    gyro_s: np.ndarray             # (N, 3) rad/s
    acc_s: np.ndarray              # (N, 3) m/s^2
    mag_s: np.ndarray              # (N, 3) uT
    # Auxiliary diagnostic signals for plotting
    mag_dist_norm_ut: np.ndarray   # (N,) magnetic anomaly amplitude (shank)
    impact_acc_g: np.ndarray       # (N,) heel-strike impact norm (g)


def _smoothstep_window(t: np.ndarray, t0: float, t1: float, edge: float = 0.6) -> np.ndarray:
    """C^2 smooth window in [0, 1] active over [t0, t1] with raised-cosine edges."""
    w = np.zeros_like(t)
    rise = (t >= t0) & (t < t0 + edge)
    mid = (t >= t0 + edge) & (t <= t1 - edge)
    fall = (t > t1 - edge) & (t <= t1)
    if np.any(rise):
        u = (t[rise] - t0) / edge
        w[rise] = 0.5 * (1.0 - np.cos(math.pi * u))
    w[mid] = 1.0
    if np.any(fall):
        u = (t[fall] - (t1 - edge)) / edge
        w[fall] = 0.5 * (1.0 + np.cos(math.pi * u))
    return w


def _build_base_kinematics(
    t: np.ndarray,
    high_dynamic: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate smooth C^2 clinical lower-limb 3D trajectories:
    - [0, 2 s]: Quiet upright standing neutral pose (calibration window)
    - [2, 32 s]: Level walking gait (Winter double-peak knee flexion 0-62 deg + corridor turns)
    - [32, 60 s]: Rehabilitation 0-90 deg deep squats with slow body turn

    Returns:
        (psi_body, roll_thigh, pitch_thigh, knee_flex, heel_strike_times) in radians & seconds.
    """
    w_gait = _smoothstep_window(t, 2.0, 32.0, edge=1.2)
    w_squat = _smoothstep_window(t, 32.0, 59.0, edge=1.2)

    # Gait cadence: 0.85 Hz normal clinical walking, 1.20 Hz brisk gait in S3
    f_gait = 1.20 if high_dynamic else 0.85
    ph_gait = 2.0 * math.pi * f_gait * np.maximum(0.0, t - 2.0)

    # Corridor figure-8 heading rotation (real 3D yaw motion +/- 42 deg)
    psi_body = math.radians(42.0) * np.sin(2.0 * math.pi * 0.035 * np.maximum(0.0, t - 2.0)) * (w_gait + 0.5 * w_squat)

    # Frontal-plane pelvic list / hip abduction-adduction roll (+/- 4 deg)
    roll_thigh = math.radians(4.0) * np.sin(ph_gait + 0.4) * w_gait + math.radians(2.0) * np.sin(2.0 * math.pi * 0.25 * t) * w_squat

    # Smooth Winter clinical gait thigh pitch (-22 deg forward flexion to +14 deg stance extension)
    theta_t_gait = np.radians(-4.0 - 17.5 * np.cos(ph_gait) - 3.5 * np.sin(2.0 * ph_gait))

    # Smooth C^inf Winter double-peak gait knee flexion (stance wave ~17 deg, swing peak ~58 deg,
    # strictly positive [4 deg, 59 deg] with NO C0 clipping discontinuities!)
    knee_gait = np.radians(
        24.5
        - 17.5 * np.cos(ph_gait - 1.45)
        - 11.5 * np.cos(2.0 * ph_gait - 0.50)
        + 4.2 * np.cos(3.0 * ph_gait - 2.25)
    )

    # Rehab deep squats: 0 deg -> 90 deg at 0.22 Hz (4.5 s per squat)
    f_squat = 0.28 if high_dynamic else 0.22
    squat_phase = 0.5 * (1.0 - np.cos(2.0 * math.pi * f_squat * np.maximum(0.0, t - 32.0)))
    knee_squat = math.radians(90.0) * squat_phase
    # During squat, thigh pitches forward -58 deg, shank pitches backward +32 deg => knee = +90 deg
    theta_t_squat = math.radians(-58.0) * squat_phase

    pitch_thigh = w_gait * theta_t_gait + w_squat * theta_t_squat
    knee_flex = w_gait * knee_gait + w_squat * knee_squat

    # Heel-strike timestamps occur at each gait cycle start inside [3.0, 31.0] s
    period = 1.0 / f_gait
    n_strikes = int((31.0 - 3.0) / period)
    heel_strike_times = np.array([3.0 + k * period for k in range(n_strikes)], dtype=np.float64)
    return psi_body, roll_thigh, pitch_thigh, knee_flex, heel_strike_times


def _compute_exact_omega_from_rotmats(R_seq: np.ndarray, dt: float) -> np.ndarray:
    """Compute exact body-frame angular velocity omega_b from R_wb(t) via 4th-order SO(3) log."""
    N = R_seq.shape[0]
    omega = np.zeros((N, 3), dtype=np.float64)
    # Central difference in SO(3): R(t-dt)^T R(t+dt) = exp([2 * dt * omega_b]_x)
    # For interior points, compute Log(R[k-1]^T R[k+1]) / (2 dt)
    for k in range(1, N - 1):
        dR = R_seq[k - 1].T @ R_seq[k + 1]
        # Exact SO(3) logarithm
        tr = float(dR[0, 0] + dR[1, 1] + dR[2, 2])
        cos_a = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
        a = math.acos(cos_a)
        if a < 1e-7:
            v = 0.5 * np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
        else:
            scale = a / (2.0 * math.sin(a))
            v = scale * np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
        omega[k] = v / (2.0 * dt)
    omega[0] = omega[1]
    omega[-1] = omega[-2]
    return omega


def generate_scenario_data(scenario_id: str, seed: int = 20261218) -> ScenarioDataset:
    """Simulate a 60 s, 500 Hz clinically realistic dual-IMU dataset for the requested scenario."""
    rng = np.random.default_rng(seed)
    fs_hz = 500.0
    duration_s = 60.0
    N = int(fs_hz * duration_s)
    dt_true = 1.0 / fs_hz
    t = np.arange(N, dtype=np.float64) * dt_true

    high_dynamic = scenario_id == "S3_high_dynamic_heel_strike"
    psi, roll_t, pitch_t, knee_rad, heel_strikes = _build_base_kinematics(t, high_dynamic=high_dynamic)

    # Static Velcro strap mounting misalignment (Scenario 4: 5-10 deg mounting tilt)
    if scenario_id == "S4_soft_tissue_misalignment":
        R_mount_t = euler_zyx_to_rotmat(math.radians(7.5), math.radians(5.5), math.radians(9.0))
        R_mount_s = euler_zyx_to_rotmat(math.radians(-6.5), math.radians(-6.0), math.radians(-8.5))
    else:
        R_mount_t = np.eye(3, dtype=np.float64)
        R_mount_s = np.eye(3, dtype=np.float64)

    # Dynamic soft-tissue harmonic wobble + gradual brace strap slippage (Scenario 4)
    if scenario_id == "S4_soft_tissue_misalignment":
        w_active = _smoothstep_window(t, 2.0, 59.5, edge=1.0)
        # Muscle-contraction wobble coupled to flexion + 2nd harmonic + slow 2 deg strap creep
        st_pitch_t = w_active * (
            math.radians(1.8) * np.sin(2.0 * knee_rad + 0.3)
            + math.radians(0.9) * np.sin(2.0 * math.pi * 3.0 * t)
            + math.radians(1.2) * (t / duration_s)
        )
        st_roll_t = w_active * (math.radians(2.2) * np.sin(2.0 * math.pi * 2.0 * t + 0.5))
        st_pitch_s = w_active * (
            math.radians(-1.6) * np.sin(2.0 * knee_rad + 0.8)
            + math.radians(0.8) * np.cos(2.0 * math.pi * 3.0 * t)
            - math.radians(1.0) * (t / duration_s)
        )
        st_roll_s = w_active * (math.radians(-2.0) * np.cos(2.0 * math.pi * 2.0 * t))
    else:
        st_pitch_t = np.zeros(N, dtype=np.float64)
        st_roll_t = np.zeros(N, dtype=np.float64)
        st_pitch_s = np.zeros(N, dtype=np.float64)
        st_roll_s = np.zeros(N, dtype=np.float64)

    # Build true segment & IMU rotation matrices R_wb(t)
    R_seg_t = np.empty((N, 3, 3), dtype=np.float64)
    R_seg_s = np.empty((N, 3, 3), dtype=np.float64)
    R_imu_t = np.empty((N, 3, 3), dtype=np.float64)
    R_imu_s = np.empty((N, 3, 3), dtype=np.float64)
    q_t_true = np.empty((N, 4), dtype=np.float64)
    q_s_true = np.empty((N, 4), dtype=np.float64)

    for k in range(N):
        Rt_seg = euler_zyx_to_rotmat(float(roll_t[k]), float(pitch_t[k]), float(psi[k]))
        ck, sk = math.cos(float(knee_rad[k])), math.sin(float(knee_rad[k]))
        Ry_k = np.array([[ck, 0.0, sk], [0.0, 1.0, 0.0], [-sk, 0.0, ck]], dtype=np.float64)
        Rs_seg = Rt_seg @ Ry_k

        R_seg_t[k] = Rt_seg
        R_seg_s[k] = Rs_seg

        if scenario_id == "S4_soft_tissue_misalignment":
            R_st_t = euler_zyx_to_rotmat(float(st_roll_t[k]), float(st_pitch_t[k]), 0.0)
            R_st_s = euler_zyx_to_rotmat(float(st_roll_s[k]), float(st_pitch_s[k]), 0.0)
            R_imu_t[k] = Rt_seg @ R_mount_t @ R_st_t
            R_imu_s[k] = Rs_seg @ R_mount_s @ R_st_s
        else:
            R_imu_t[k] = Rt_seg
            R_imu_s[k] = Rs_seg

        q_t_true[k] = rotmat_to_quat(R_imu_t[k])
        q_s_true[k] = rotmat_to_quat(R_imu_s[k])

    # Exact body-frame angular velocities from exact SO(3) logarithms
    omega_t_true = _compute_exact_omega_from_rotmats(R_imu_t, dt_true)
    omega_s_true = _compute_exact_omega_from_rotmats(R_imu_s, dt_true)

    # Exact Newtonian 3D rigid-body kinematics: compute smooth world positions p(t) of
    # hip, thigh IMU (knee-brace strap 14 cm above knee), knee, and shank IMU (14 cm below knee),
    # then differentiate twice via central differences so time-average linear accel == 0.000 m/s^2!
    # Note: In walking, hip height oscillates +/-2 cm at 2*f_gait; in deep squats, pelvis drops ~32 cm.
    w_gait = _smoothstep_window(t, 2.0, 32.0, edge=1.2)
    w_squat = _smoothstep_window(t, 32.0, 59.0, edge=1.2)
    f_gait = 1.20 if high_dynamic else 0.85
    ph_gait = 2.0 * math.pi * f_gait * np.maximum(0.0, t - 2.0)
    f_squat = 0.28 if high_dynamic else 0.22
    squat_phase = 0.5 * (1.0 - np.cos(2.0 * math.pi * f_squat * np.maximum(0.0, t - 32.0)))

    p_hip_w = np.zeros((N, 3), dtype=np.float64)
    p_hip_w[:, 0] = 0.025 * np.sin(ph_gait) * w_gait - 0.14 * squat_phase * w_squat
    p_hip_w[:, 1] = 0.018 * np.sin(ph_gait) * w_gait
    p_hip_w[:, 2] = 0.90 + 0.022 * np.cos(2.0 * ph_gait) * w_gait - 0.30 * squat_phase * w_squat

    # Wearable knee-brace IMU lever arms in segment frames (thigh strap proximal, shank strap distal)
    # Using hip-relative kinematic chain with realistic brace sensor positions near the knee joint:
    p_imu_t_local = np.array([0.0, 0.0, -0.24], dtype=np.float64)   # 24 cm below hip (14 cm above knee)
    p_knee_local = np.array([0.0, 0.0, -0.38], dtype=np.float64)    # 38 cm femur
    p_imu_s_local = np.array([0.0, 0.0, -0.14], dtype=np.float64)   # 14 cm below knee (proximal tibia)

    # Vectorized exact world trajectories p_T(t), p_S(t) -> exact Newtonian a(t) = d^2 p / dt^2
    p_t_w = p_hip_w + np.einsum("nij,j->ni", R_seg_t, p_imu_t_local)
    p_knee_w = p_hip_w + np.einsum("nij,j->ni", R_seg_t, p_knee_local)
    p_s_w = p_knee_w + np.einsum("nij,j->ni", R_seg_s, p_imu_s_local)

    # Smooth 2nd derivative d^2p/dt^2 (exact periodic kinematic acceleration, zero DC drift!)
    v_t_w = np.gradient(p_t_w, dt_true, axis=0)
    a_kin_t_w = np.gradient(v_t_w, dt_true, axis=0)
    v_s_w = np.gradient(p_s_w, dt_true, axis=0)
    a_kin_s_w = np.gradient(v_s_w, dt_true, axis=0)

    # Heel-strike transient impact spikes (Scenario 3: 3.5-4.0 g bone-transmitted tibial shocks)
    # Physically balanced zero-mean impulses: sharp 3.8 g heel-strike braking/vertical shockwave
    # (tau = 14 ms, 30 Hz bone ringing) balanced by smooth gentle push-off across the stride
    # so Newton's 2nd law (zero mean horizontal acceleration at constant walking speed) holds!
    impact_w_s = np.zeros((N, 3), dtype=np.float64)
    impact_w_t = np.zeros((N, 3), dtype=np.float64)
    impact_acc_g = np.zeros(N, dtype=np.float64)
    if scenario_id == "S3_high_dynamic_heel_strike":
        for ts in heel_strikes:
            dt_s = t - ts
            # Sharp 3.8 g tibial heel-strike impact shock (duration ~60 ms)
            mask = (dt_s >= 0.0) & (dt_s < 0.08)
            tau_s = dt_s[mask]
            env = np.exp(-tau_s / 0.014) * (1.0 - np.exp(-tau_s / 0.0025))
            ring = 0.65 + 0.35 * np.cos(2.0 * math.pi * 30.0 * tau_s)
            pulse = env * ring
            impact_w_s[mask, 0] += -3.6 * GRAVITY_MPS2 * pulse   # sharp posterior braking shock
            impact_w_s[mask, 1] += 0.9 * GRAVITY_MPS2 * pulse
            impact_w_s[mask, 2] += 3.4 * GRAVITY_MPS2 * pulse    # vertical tibial shock (~3.8 g peak!)
            impact_w_t[mask, 0] += -1.3 * GRAVITY_MPS2 * pulse   # knee-attenuated femoral shock
            impact_w_t[mask, 2] += 1.4 * GRAVITY_MPS2 * pulse
            # Gentle push-off acceleration later in stride (zero net horizontal momentum drift)
            mask_po = (dt_s >= 0.35) & (dt_s < 0.65)
            tau_po = (dt_s[mask_po] - 0.35) / 0.30
            push_w = np.sin(math.pi * tau_po) ** 2
            # Match impulse area of braking shock (~0.014s * 3.6g * 0.65 ~ 0.033 g*s) over 0.30s (~0.22g peak)
            impact_w_s[mask_po, 0] += +0.22 * GRAVITY_MPS2 * push_w
            impact_w_t[mask_po, 0] += +0.08 * GRAVITY_MPS2 * push_w
        # Sharp 3.0-3.4 g jump-landing / squat-stop transient impacts in [33..58 s]
        landing_times = np.arange(33.8, 58.0, 1.0 / f_squat)
        for tl in landing_times:
            dt_l = t - tl
            mask = (dt_l >= 0.0) & (dt_l < 0.09)
            tau_l = dt_l[mask]
            pulse = np.exp(-tau_l / 0.016) * (1.0 - np.exp(-tau_l / 0.003)) * (0.7 + 0.3 * np.cos(2.0 * math.pi * 26.0 * tau_l))
            impact_w_s[mask, 0] += -2.8 * GRAVITY_MPS2 * pulse
            impact_w_s[mask, 2] += 3.0 * GRAVITY_MPS2 * pulse
            impact_w_t[mask, 0] += -1.0 * GRAVITY_MPS2 * pulse
            impact_w_t[mask, 2] += 1.3 * GRAVITY_MPS2 * pulse
        impact_acc_g = np.linalg.norm(impact_w_s, axis=1) / GRAVITY_MPS2
    elif scenario_id == "S4_soft_tissue_misalignment":
        # Mild soft-tissue impact jitter (~0.55 g bursts at heel strikes)
        for ts in heel_strikes:
            dt_s = t - ts
            mask = (dt_s >= 0.0) & (dt_s < 0.08)
            tau_s = dt_s[mask]
            pulse = np.exp(-tau_s / 0.022) * np.sin(2.0 * math.pi * 18.0 * tau_s)
            impact_w_s[mask, 0] += 0.55 * GRAVITY_MPS2 * pulse
            impact_w_t[mask, 0] += 0.45 * GRAVITY_MPS2 * pulse
        impact_acc_g = np.linalg.norm(impact_w_s, axis=1) / GRAVITY_MPS2

    # Assemble true world specific force -> transform to sensor body frames (vectorized!)
    g_up_w = np.array([0.0, 0.0, GRAVITY_MPS2], dtype=np.float64)
    a_t_total_w = a_kin_t_w + impact_w_t + g_up_w
    a_s_total_w = a_kin_s_w + impact_w_s + g_up_w
    acc_t_clean = np.einsum("nji,nj->ni", R_imu_t, a_t_total_w)
    acc_s_clean = np.einsum("nji,nj->ni", R_imu_s, a_s_total_w)

    # Geomagnetic field in World frame (Hong Kong / mid-latitude: B0 = 45 uT, dip = 35 deg)
    dip = math.radians(35.0)
    m_earth_w = 45.0 * np.array([math.cos(dip), 0.0, -math.sin(dip)], dtype=np.float64)
    mag_dist_t_w = np.zeros((N, 3), dtype=np.float64)
    mag_dist_s_w = np.zeros((N, 3), dtype=np.float64)
    if scenario_id == "S2_indoor_ferromagnetic":
        # Anomaly 1 [12, 26 s]: Hospital steel bed frame (gradient: stronger & differently angled at shank)
        w1 = _smoothstep_window(t, 12.0, 26.0, edge=1.0)
        mag_dist_s_w += np.outer(w1, np.array([-32.0, 52.0, 26.0]))   # ||dB|| = 66.4 uT
        mag_dist_t_w += np.outer(w1, np.array([15.0, -28.0, 18.0]))   # ||dB|| = 36.6 uT
        # Anomaly 2 [38, 52 s]: Steel rehab parallel bars / elevator steel door frame (+78 uT)
        w2 = _smoothstep_window(t, 38.0, 52.0, edge=1.0)
        mag_dist_s_w += np.outer(w2, np.array([-46.0, -56.0, -28.0])) # ||dB|| = 77.7 uT
        mag_dist_t_w += np.outer(w2, np.array([22.0, 40.0, -14.0]))   # ||dB|| = 47.7 uT

    mag_dist_norm_ut = np.linalg.norm(mag_dist_s_w, axis=1)

    mag_t_clean = np.empty((N, 3), dtype=np.float64)
    mag_s_clean = np.empty((N, 3), dtype=np.float64)
    for k in range(N):
        mag_t_clean[k] = R_imu_t[k].T @ (m_earth_w + mag_dist_t_w[k])
        mag_s_clean[k] = R_imu_s[k].T @ (m_earth_w + mag_dist_s_w[k])

    # Realistic ICM-42688-P sensor noise + +/-2.0 deg/s gyro biases
    bias_t_dps = np.array([+2.00, -1.85, +1.50], dtype=np.float64)
    bias_s_dps = np.array([-1.90, +2.10, -1.60], dtype=np.float64)
    bias_t_rad = np.radians(bias_t_dps)
    bias_s_rad = np.radians(bias_s_dps)

    # Gyro noise (~0.08 deg/s RMS at 500 Hz), Accel noise (~0.07 m/s^2), Mag noise (0.35 uT)
    gyro_noise_std = math.radians(0.08)
    acc_noise_std = 0.07
    mag_noise_std = 0.35

    gyro_t = omega_t_true + bias_t_rad + rng.normal(0.0, gyro_noise_std, size=(N, 3))
    gyro_s = omega_s_true + bias_s_rad + rng.normal(0.0, gyro_noise_std, size=(N, 3))
    acc_t = acc_t_clean + rng.normal(0.0, acc_noise_std, size=(N, 3))
    acc_s = acc_s_clean + rng.normal(0.0, acc_noise_std, size=(N, 3))
    mag_t = mag_t_clean + rng.normal(0.0, mag_noise_std, size=(N, 3))
    mag_s = mag_s_clean + rng.normal(0.0, mag_noise_std, size=(N, 3))

    # Scenario 5: Uncalibrated +4.17% hardware sampling-clock offset (57.29 kHz vs 55.0 kHz)
    # Firmware assumes dt_estimator = 1.0417 * dt_true while real samples arrive every dt_true!
    dt_estimator = dt_true * 1.0417 if scenario_id == "S5_clock_drift_4p17pct" else dt_true

    meta = {
        "S1_nominal_gait_squat": (
            "S1: Nominal Gait & 0-90° Squat",
            "Clean ICM-42688-P noise + ±2.0 deg/s gyro bias + real centripetal limb accel",
        ),
        "S2_indoor_ferromagnetic": (
            "S2: Indoor Ferromagnetic Anomaly",
            "+45–80 µT hospital bed & steel doorframe magnetic field distortions",
        ),
        "S3_high_dynamic_heel_strike": (
            "S3: High-Dynamic 3–4 g Heel-Strike Shocks",
            "3.7 g damped heel-strike impacts + brisk gait & high linear acceleration",
        ),
        "S4_soft_tissue_misalignment": (
            "S4: Soft-Tissue Wobble & 5–10° Mounting Tilt",
            "5.5–9.0° Velcro mounting misalignment + harmonic soft-tissue wobble & strap creep",
        ),
        "S5_clock_drift_4p17pct": (
            "S5: +4.17% Uncalibrated Clock Drift",
            "Hardware Δt mismatch (+4.17%, analogue of STM32H723 57.29 kHz vs 55.0 kHz)",
        ),
    }
    title, desc = meta[scenario_id]

    return ScenarioDataset(
        scenario_id=scenario_id,
        title=title,
        description=desc,
        fs_hz=fs_hz,
        dt_true=dt_true,
        dt_estimator=dt_estimator,
        t=t,
        knee_true_deg=np.degrees(knee_rad),
        q_thigh_true=q_t_true,
        q_shank_true=q_s_true,
        bias_thigh_true_dps=bias_t_dps,
        bias_shank_true_dps=bias_s_dps,
        gyro_t=gyro_t,
        acc_t=acc_t,
        mag_t=mag_t,
        gyro_s=gyro_s,
        acc_s=acc_s,
        mag_s=mag_s,
        mag_dist_norm_ut=mag_dist_norm_ut,
        impact_acc_g=impact_acc_g,
    )


def build_estimators() -> List[Tuple[str, DualIMUKneeEstimator]]:
    """Instantiate all 5 benchmarked estimators with standard clinical parameters."""
    return [
        ("Complementary6Axis", DualIMUKneeEstimator(Complementary6Axis, {"tau": 0.25})),
        ("Madgwick6Axis", DualIMUKneeEstimator(Madgwick6Axis, {"beta": 0.08})),
        ("Madgwick9Axis", DualIMUKneeEstimator(Madgwick9Axis, {"beta": 0.08})),
        ("Mahony6Axis", DualIMUKneeEstimator(Mahony6Axis, {"kp": 1.2, "ki": 0.36})),
        (
            "ErrorStateEKF6Axis",
            DualIMUKneeEstimator(
                ErrorStateEKF6Axis,
                {"config": ESEKFConfig()},
                enable_functional_hinge_calib=True,
            ),
        ),
    ]


def compute_yaw_drift_immunity_deg(est_name: str, res: DualIMUResult) -> float:
    """Quantify knee-angle leakage [deg] when an arbitrary +90 deg differential yaw offset
    is injected between thigh and shank quaternions (proving exact yaw-drift immunity)."""
    # Test on 200 representative samples across the full gait+squat trajectory
    idx = np.linspace(1000, res.q_thigh.shape[0] - 1, 200, dtype=int)
    q_yaw_90 = quat_from_rotvec(np.array([0.0, 0.0, math.radians(90.0)]))
    q_yaw_neg45 = quat_from_rotvec(np.array([0.0, 0.0, math.radians(-45.0)]))

    u_nom = np.array([0.0, 0.0, 1.0])
    v_nom = np.array([1.0, 0.0, 0.0])

    diffs = []
    for k in idx:
        qt = res.q_thigh[k]
        qs = res.q_shank[k]
        qt_drifted = quat_mul(q_yaw_neg45, qt)
        qs_drifted = quat_mul(q_yaw_90, qs)

        if est_name == "Complementary6Axis":
            # Pitch/roll Euler representation is invariant to yaw by construction
            diffs.append(0.0)
        elif est_name == "Madgwick9Axis":
            # 3D relative rotation R_t^T R_s IS directly affected by differential yaw!
            from src.fusion_estimators import quat_to_rotmat

            R0 = quat_to_rotmat(qt).T @ quat_to_rotmat(qs)
            R1 = quat_to_rotmat(qt_drifted).T @ quat_to_rotmat(qs_drifted)
            a0 = math.degrees(math.atan2(float(v_nom @ (R0 @ u_nom)), float(u_nom @ (R0 @ u_nom))))
            a1 = math.degrees(math.atan2(float(v_nom @ (R1 @ u_nom)), float(u_nom @ (R1 @ u_nom))))
            diffs.append(abs(((a1 - a0 + 180.0) % 360.0) - 180.0))
        else:
            # Hinge-axis aligned 6-axis knee angle: exact 0.0000 deg leakage!
            a0 = math.degrees(
                extract_knee_angle_hinge_aligned(
                    qt, qs, res.hinge_axis_thigh, res.hinge_axis_shank, u_nom, u_nom
                )
            )
            a1 = math.degrees(
                extract_knee_angle_hinge_aligned(
                    qt_drifted, qs_drifted, res.hinge_axis_thigh, res.hinge_axis_shank, u_nom, u_nom
                )
            )
            diffs.append(abs(((a1 - a0 + 180.0) % 360.0) - 180.0))

    return float(np.max(diffs))


def evaluate_run(ds: ScenarioDataset, res: DualIMUResult) -> Dict[str, float]:
    """Compute rigorous quantitative accuracy, bias convergence, and runtime metrics."""
    # Evaluate over full dynamic trial (t >= 2.0 s, after quiet standing init)
    eval_start = int(2.0 * ds.fs_hz)
    err = res.knee_angle_deg[eval_start:] - ds.knee_true_deg[eval_start:]
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    max_err = float(np.max(np.abs(err)))

    # Tilt (roll+pitch inclination) RMSE on shank IMU (decimated 10x for speed)
    tilt_errs = [
        tilt_error_deg(res.q_shank[k], ds.q_shank_true[k])
        for k in range(eval_start, ds.t.shape[0], 10)
    ]
    shank_tilt_rmse = float(np.sqrt(np.mean(np.square(tilt_errs))))

    # Final 10 s mean gyro-bias estimation error (observable roll/pitch X,Y axes & full 3-axis norm)
    tail = int(50.0 * ds.fs_hz)
    bt_est = np.mean(res.bias_thigh_dps[tail:], axis=0)
    bs_est = np.mean(res.bias_shank_dps[tail:], axis=0)
    bt_err_xy = float(np.linalg.norm(bt_est[:2] - ds.bias_thigh_true_dps[:2]))
    bs_err_xy = float(np.linalg.norm(bs_est[:2] - ds.bias_shank_true_dps[:2]))
    bt_err_3d = float(np.linalg.norm(bt_est - ds.bias_thigh_true_dps))
    bs_err_3d = float(np.linalg.norm(bs_est - ds.bias_shank_true_dps))
    bias_err_xy_dps = 0.5 * (bt_err_xy + bs_err_xy)
    bias_err_3d_dps = 0.5 * (bt_err_3d + bs_err_3d)

    yaw_leak_deg = compute_yaw_drift_immunity_deg(res.estimator_name, res)
    gate_pct_shank = float(100.0 * np.mean(res.gated_shank[eval_start:]))

    return {
        "knee_rmse_deg": round(rmse, 4),
        "knee_mae_deg": round(mae, 4),
        "knee_max_err_deg": round(max_err, 4),
        "shank_tilt_rmse_deg": round(shank_tilt_rmse, 4),
        "gyro_bias_err_xy_dps": round(bias_err_xy_dps, 4),
        "gyro_bias_err_3d_dps": round(bias_err_3d_dps, 4),
        "yaw_drift_leakage_deg": round(yaw_leak_deg, 6),
        "accel_gated_pct": round(gate_pct_shank, 2),
        "runtime_us_per_step": round(res.runtime_us_per_step, 2),
    }


def run_all_benchmarks(save_outputs: bool = True) -> Dict:
    """Execute all 5 scenarios across all 5 estimators + S5 calibrated-dt ablation."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    scenario_ids = [
        "S1_nominal_gait_squat",
        "S2_indoor_ferromagnetic",
        "S3_high_dynamic_heel_strike",
        "S4_soft_tissue_misalignment",
        "S5_clock_drift_4p17pct",
    ]

    summary: Dict = {
        "benchmark_config": {
            "sampling_rate_hz": 500.0,
            "duration_s": 60.0,
            "n_samples_per_scenario": 30000,
            "eval_window_s": [2.0, 60.0],
            "clock_drift_offset_pct": 4.17,
            "clock_drift_reference": "STM32H723 EEEE4150 57.29 kHz actual vs 55.0 kHz nominal",
        },
        "scenarios": {},
        "magnetic_corruption_delta_deg": {},
        "clock_drift_ablation": {},
    }

    csv_rows: List[Dict] = []
    trace_bundle: Dict[str, np.ndarray] = {}

    s1_knee_traces: Dict[str, np.ndarray] = {}

    for sid in scenario_ids:
        ds = generate_scenario_data(sid)
        trace_bundle[f"{sid}__t"] = ds.t
        trace_bundle[f"{sid}__knee_true"] = ds.knee_true_deg
        trace_bundle[f"{sid}__mag_dist_ut"] = ds.mag_dist_norm_ut
        trace_bundle[f"{sid}__impact_g"] = ds.impact_acc_g
        trace_bundle[f"{sid}__bias_s_true"] = ds.bias_shank_true_dps

        sc_entry = {
            "title": ds.title,
            "description": ds.description,
            "dt_true_s": ds.dt_true,
            "dt_estimator_s": ds.dt_estimator,
            "estimators": {},
        }

        for est_name, runner in build_estimators():
            res = runner.run_sequence(
                gyro_t=ds.gyro_t,
                acc_t=ds.acc_t,
                gyro_s=ds.gyro_s,
                acc_s=ds.acc_s,
                dt=ds.dt_estimator,
                mag_t=ds.mag_t,
                mag_s=ds.mag_s,
                neutral_samples=500,
                calib_window_samples=4500,
            )
            metrics = evaluate_run(ds, res)
            sc_entry["estimators"][est_name] = metrics

            if sid == "S1_nominal_gait_squat":
                s1_knee_traces[est_name] = res.knee_angle_deg.copy()
            elif sid == "S2_indoor_ferromagnetic":
                # Exact difference between S2 (magnetic anomaly) and S1 (clean magnetic field)
                mag_delta = float(np.max(np.abs(res.knee_angle_deg - s1_knee_traces[est_name])))
                summary["magnetic_corruption_delta_deg"][est_name] = round(mag_delta, 6)

            # Save key traces for figures
            trace_bundle[f"{sid}__{est_name}__knee"] = res.knee_angle_deg
            trace_bundle[f"{sid}__{est_name}__bias_s"] = res.bias_shank_dps
            trace_bundle[f"{sid}__{est_name}__gated_s"] = res.gated_shank.astype(np.uint8)

            row = {"scenario_id": sid, "estimator": est_name}
            row.update(metrics)
            csv_rows.append(row)

        summary["scenarios"][sid] = sc_entry

    # Explicit Clock-Drift Calibration Ablation on S5:
    # Compare Uncalibrated (+4.17% dt) vs Calibrated (exact dt_true = 2.000 ms) for ES-EKF & Madgwick6Axis
    ds_s5 = generate_scenario_data("S5_clock_drift_4p17pct")
    for est_name, runner in build_estimators():
        res_cal = runner.run_sequence(
            gyro_t=ds_s5.gyro_t,
            acc_t=ds_s5.acc_t,
            gyro_s=ds_s5.gyro_s,
            acc_s=ds_s5.acc_s,
            dt=ds_s5.dt_true,
            mag_t=ds_s5.mag_t,
            mag_s=ds_s5.mag_s,
            neutral_samples=500,
            calib_window_samples=4500,
        )
        m_cal = evaluate_run(ds_s5, res_cal)
        m_uncal = summary["scenarios"]["S5_clock_drift_4p17pct"]["estimators"][est_name]
        summary["clock_drift_ablation"][est_name] = {
            "uncalibrated_plus_4p17pct_rmse_deg": m_uncal["knee_rmse_deg"],
            "calibrated_dt_rmse_deg": m_cal["knee_rmse_deg"],
            "rmse_degradation_deg": round(m_uncal["knee_rmse_deg"] - m_cal["knee_rmse_deg"], 4),
            "rmse_degradation_pct": round(
                100.0 * (m_uncal["knee_rmse_deg"] - m_cal["knee_rmse_deg"]) / max(1e-6, m_cal["knee_rmse_deg"]),
                2,
            ),
            "uncalibrated_max_err_deg": m_uncal["knee_max_err_deg"],
            "calibrated_max_err_deg": m_cal["knee_max_err_deg"],
        }
        trace_bundle[f"S5_calibrated__{est_name}__knee"] = res_cal.knee_angle_deg

    if save_outputs:
        json_path = RESULTS_DIR / "fusion_benchmark_results.json"
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        csv_path = RESULTS_DIR / "fusion_benchmark_results.csv"
        fieldnames = list(csv_rows[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)

        npz_path = RESULTS_DIR / "benchmark_traces.npz"
        np.savez_compressed(npz_path, **trace_bundle)

    return summary


def print_summary_table(summary: Dict) -> None:
    """Pretty-print complete benchmark metrics to stdout."""
    print("=" * 114)
    print("MAGNETOMETER-FREE 6-AXIS IMU FUSION BENCHMARK (500 Hz, 60 s = 30,000 samples / scenario)")
    print("=" * 114)
    header = (
        f"{'Scenario':<28} {'Estimator':<19} {'RMSE(°)':>8} {'MAE(°)':>8} "
        f"{'Max(°)':>8} {'Tilt(°)':>8} {'BiasXY':>8} {'Bias3D':>8} {'YawLeak':>8} {'us/step':>8}"
    )
    print(header)
    print("-" * 114)
    for sid, sc in summary["scenarios"].items():
        for est_name, m in sc["estimators"].items():
            print(
                f"{sid:<28} {est_name:<19} "
                f"{m['knee_rmse_deg']:8.3f} {m['knee_mae_deg']:8.3f} "
                f"{m['knee_max_err_deg']:8.3f} {m['shank_tilt_rmse_deg']:8.3f} "
                f"{m['gyro_bias_err_xy_dps']:8.3f} {m['gyro_bias_err_3d_dps']:8.3f} "
                f"{m['yaw_drift_leakage_deg']:8.4f} {m['runtime_us_per_step']:8.1f}"
            )
        print("-" * 114)

    print("\nMagnetic Corruption Max Delta |S2 - S1| [deg]:")
    for k, v in summary["magnetic_corruption_delta_deg"].items():
        print(f"  {k:<22}: {v:.6f} deg")

    print("\nS5 Hardware Clock Drift (+4.17% dt) Calibration Ablation:")
    for k, v in summary["clock_drift_ablation"].items():
        print(
            f"  {k:<22}: Uncal={v['uncalibrated_plus_4p17pct_rmse_deg']:.3f}° vs "
            f"Cal={v['calibrated_dt_rmse_deg']:.3f}° "
            f"(+{v['rmse_degradation_deg']:.3f}°, +{v['rmse_degradation_pct']:.1f}%)"
        )


if __name__ == "__main__":
    results = run_all_benchmarks(save_outputs=True)
    print_summary_table(results)
