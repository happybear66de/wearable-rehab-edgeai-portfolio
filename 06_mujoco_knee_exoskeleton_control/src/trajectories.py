"""Biomechanical reference trajectories for knee exoskeleton rehabilitation benchmarks.

All angles follow the MJCF sagittal-plane convention:
  - knee_joint (rad): positive = anatomical knee flexion in [0, 130 deg]
  - hip_joint  (rad): negative = anatomical hip flexion (thigh swings forward)

Tasks:
  1. squat_assist         : 0-90 deg periodic rehab squat (T_cycle = 4.0 s, 3 cycles = 12.0 s)
  2. gait_tracking        : Physiological Winter (2009) double-peak gait knee profile
                            (~16 deg loading response + ~61 deg swing flexion,
                             T_cycle = 1.6 s clinical rehab cadence, 6 cycles = 9.6 s)
  3. stumble_perturbation : Cyclic gait tracking (6.4 s) struck by an 8.0 N*m, 80 ms
                            external stumble impulse during mid-swing knee flexion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class TaskReference:
    """Instantaneous kinematic reference for hip and knee joints."""

    knee_pos_rad: float
    knee_vel_rad_s: float
    knee_acc_rad_s2: float
    hip_pos_rad: float
    hip_vel_rad_s: float
    ext_disturbance_nm: float = 0.0


def _fit_periodic_fourier(
    phase_pct: np.ndarray,
    angles_deg: np.ndarray,
    n_harmonics: int = 4,
) -> Tuple[float, Tuple[Tuple[int, float, float], ...]]:
    """Least-squares C-infinity periodic Fourier fit to physiological gait landmarks."""
    theta = 2.0 * np.pi * (phase_pct / 100.0)
    cols = [np.ones_like(theta)]
    for k in range(1, n_harmonics + 1):
        cols.append(np.cos(k * theta))
        cols.append(np.sin(k * theta))
    A = np.column_stack(cols)
    w, *_ = np.linalg.lstsq(A, angles_deg, rcond=None)
    a0 = float(w[0])
    coeffs = tuple(
        (k, float(w[2 * k - 1]), float(w[2 * k])) for k in range(1, n_harmonics + 1)
    )
    return a0, coeffs


def _eval_fourier_deg(
    phase_rad: float,
    omega: float,
    a0: float,
    coeffs: Tuple[Tuple[int, float, float], ...],
) -> Tuple[float, float, float]:
    """Evaluate C-infinity periodic Fourier series and first two time derivatives in radians."""
    val_deg = a0
    vel_deg_s = 0.0
    acc_deg_s2 = 0.0
    for k, ak, bk in coeffs:
        kp = k * phase_rad
        kw = k * omega
        c = math.cos(kp)
        s = math.sin(kp)
        val_deg += ak * c + bk * s
        vel_deg_s += kw * (-ak * s + bk * c)
        acc_deg_s2 += -(kw * kw) * (ak * c + bk * s)
    return (
        math.radians(val_deg),
        math.radians(vel_deg_s),
        math.radians(acc_deg_s2),
    )


# Digitized Winter (2009) physiological normal sagittal gait knee & hip landmarks (0-100% GC):
#   Knee: 0% HS = 6 deg, 14% Loading Response peak = 16.5 deg, 40% Mid-Stance = 6.5 deg,
#         72% Swing Flexion peak = 61.0 deg, 96% Terminal Swing = 6.5 deg.
_GAIT_PHASE_PCT = np.array(
    [0, 5, 10, 15, 20, 28, 36, 42, 48, 55, 62, 68, 73, 78, 84, 90, 95, 100],
    dtype=np.float64,
)
_GAIT_KNEE_LANDMARKS_DEG = np.array(
    [6.5, 10.0, 14.5, 16.5, 15.0, 11.0, 7.5, 6.5, 9.0, 19.0, 38.0, 55.0, 61.0, 54.0, 34.0, 16.0, 8.0, 6.5],
    dtype=np.float64,
)
# Hip (negative = flexion): -24 deg at HS -> +11 deg at push-off (52%) -> -26 deg late swing (86%)
_GAIT_HIP_LANDMARKS_DEG = np.array(
    [-23.0, -22.5, -20.0, -16.0, -11.0, -4.0, 3.0, 7.5, 10.5, 9.0, 1.5, -9.0, -17.5, -23.0, -26.0, -25.5, -24.0, -23.0],
    dtype=np.float64,
)

_GAIT_KNEE_A0, _GAIT_KNEE_COEFFS = _fit_periodic_fourier(
    _GAIT_PHASE_PCT[:-1], _GAIT_KNEE_LANDMARKS_DEG[:-1], n_harmonics=4
)
_GAIT_HIP_A0, _GAIT_HIP_COEFFS = _fit_periodic_fourier(
    _GAIT_PHASE_PCT[:-1], _GAIT_HIP_LANDMARKS_DEG[:-1], n_harmonics=3
)


def squat_reference(t: float, cycle_period_s: float = 4.0) -> TaskReference:
    """Smooth 0-90 deg rehab squat knee trajectory with coordinated 0 to -32 deg hip flexion."""
    omega = 2.0 * math.pi / cycle_period_s
    knee_amp_rad = math.radians(45.0)
    knee_pos = knee_amp_rad * (1.0 - math.cos(omega * t))
    knee_vel = knee_amp_rad * omega * math.sin(omega * t)
    knee_acc = knee_amp_rad * (omega**2) * math.cos(omega * t)

    # Coordinated hip flexion (0 deg -> -32 deg -> 0 deg): realistic coupled thigh-shank squat
    # while keeping substantial gravitational knee flexion load (~9 N*m at 90 deg) and strong
    # common-mode thigh pitch to verify Dual-IMU common-mode rejection.
    hip_ratio = -32.0 / 90.0
    hip_pos = hip_ratio * knee_pos
    hip_vel = hip_ratio * knee_vel
    return TaskReference(
        knee_pos_rad=knee_pos,
        knee_vel_rad_s=knee_vel,
        knee_acc_rad_s2=knee_acc,
        hip_pos_rad=hip_pos,
        hip_vel_rad_s=hip_vel,
        ext_disturbance_nm=0.0,
    )


def gait_reference(t: float, cycle_period_s: float = 1.6) -> TaskReference:
    """Physiological double-peak cyclic gait knee & hip trajectory (Winter 2009 profile)."""
    omega = 2.0 * math.pi / cycle_period_s
    phase = omega * t
    knee_pos, knee_vel, knee_acc = _eval_fourier_deg(
        phase, omega, _GAIT_KNEE_A0, _GAIT_KNEE_COEFFS
    )
    hip_pos, hip_vel, _ = _eval_fourier_deg(
        phase, omega, _GAIT_HIP_A0, _GAIT_HIP_COEFFS
    )
    if knee_pos < math.radians(3.0):
        knee_pos = math.radians(3.0)
    return TaskReference(
        knee_pos_rad=knee_pos,
        knee_vel_rad_s=knee_vel,
        knee_acc_rad_s2=knee_acc,
        hip_pos_rad=hip_pos,
        hip_vel_rad_s=hip_vel,
        ext_disturbance_nm=0.0,
    )


def stumble_reference(
    t: float,
    cycle_period_s: float = 1.6,
    impulse_start_s: float = 4.10,
    impulse_duration_s: float = 0.080,
    impulse_torque_nm: float = -8.0,
) -> TaskReference:
    """Cyclic gait tracking struck by an external 8 N*m, 80 ms stumble impulse during swing flexion.

    At t = 4.10 s (cycle 2, phase = 56.25% -> 61.25%), the knee is actively accelerating
    into swing flexion (~22 deg -> 38 deg, dtheta_ref ~ +180 deg/s), well clear of the
    [0, 130 deg] anatomical stops and after the Dual-IMU gyro bias observer has converged.
    The -8.0 N*m impulse violently opposes active swing flexion for 80 ms, mimicking an
    abrupt obstacle toe-catch stumble.
    """
    ref = gait_reference(t, cycle_period_s=cycle_period_s)
    disturbance = 0.0
    if impulse_start_s <= t < (impulse_start_s + impulse_duration_s):
        tau_edge = 0.004
        local_t = t - impulse_start_s
        if local_t < tau_edge:
            w = 0.5 * (1.0 - math.cos(math.pi * local_t / tau_edge))
        elif local_t > (impulse_duration_s - tau_edge):
            rem = impulse_duration_s - local_t
            w = 0.5 * (1.0 - math.cos(math.pi * rem / tau_edge))
        else:
            w = 1.0
        disturbance = impulse_torque_nm * w

    return TaskReference(
        knee_pos_rad=ref.knee_pos_rad,
        knee_vel_rad_s=ref.knee_vel_rad_s,
        knee_acc_rad_s2=ref.knee_acc_rad_s2,
        hip_pos_rad=ref.hip_pos_rad,
        hip_vel_rad_s=ref.hip_vel_rad_s,
        ext_disturbance_nm=disturbance,
    )


def get_task_spec(task_name: str) -> dict:
    """Return duration, initial state, and reference callable for each benchmark task."""
    if task_name == "squat_assist":
        ref0 = squat_reference(0.0)
        return {
            "name": "squat_assist",
            "label": "0-90 deg Rehab Squat Assist",
            "duration_s": 12.0,
            "cycle_period_s": 4.0,
            "init_knee_rad": ref0.knee_pos_rad,
            "init_hip_rad": ref0.hip_pos_rad,
            "ref_fn": squat_reference,
            "patient_strength_start": 0.62,
            "patient_strength_end": 0.20,  # Realistic progressive rehab fatigue across 3 reps
            "impulse_window_s": None,
        }
    if task_name == "gait_tracking":
        ref0 = gait_reference(0.0)
        return {
            "name": "gait_tracking",
            "label": "Cyclic Gait Swing/Stance Tracking",
            "duration_s": 9.6,
            "cycle_period_s": 1.6,
            "init_knee_rad": ref0.knee_pos_rad,
            "init_hip_rad": ref0.hip_pos_rad,
            "ref_fn": gait_reference,
            "patient_strength_start": 0.42,
            "patient_strength_end": 0.36,
            "impulse_window_s": None,
        }
    if task_name == "stumble_perturbation":
        ref0 = stumble_reference(0.0)
        return {
            "name": "stumble_perturbation",
            "label": "External Stumble Impulse (8 N*m, 80 ms)",
            "duration_s": 6.4,
            "cycle_period_s": 1.6,
            "init_knee_rad": ref0.knee_pos_rad,
            "init_hip_rad": ref0.hip_pos_rad,
            "ref_fn": stumble_reference,
            "patient_strength_start": 0.44,
            "patient_strength_end": 0.42,
            "impulse_window_s": (4.10, 4.18),
        }
    raise ValueError(f"Unknown task_name: {task_name!r}")
