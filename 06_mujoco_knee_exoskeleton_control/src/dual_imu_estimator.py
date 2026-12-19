"""Magnetometer-free 6-axis Dual-IMU sensor model & 500 Hz knee state estimator.

Consumes REAL MuJoCo `<accelerometer>` and `<gyro>` readings mounted on both the
thigh brace cuff (`thigh_imu_site`) and shank brace cuff (`shank_imu_site`).

Sensor Realism (TDK InvenSense ICM-42688-P + Wearable Cuff Artifacts):
  - Accelerometer white noise (sigma_a, m/s^2)
  - Gyroscope white noise (sigma_g, rad/s)
  - Uncalibrated initial gyroscope DC bias (+1.8 deg/s thigh, -1.5 deg/s shank)
    plus slow random-walk bias drift
  - Configurable soft-tissue / strap slippage disturbance (+-3 deg to +-5 deg):
    modeled physically as a time-varying sagittal rotation of the cuff IMU frame
    relative to the underlying bone segment, plus its angular velocity derivative.

Estimator Architecture (500 Hz, ZERO magnetometer):
  - Kinematic lever-arm dynamic acceleration compensation (Seel et al. 2014):
      Subtracts centripetal (omega x (omega x r)) and tangential (alpha x r)
      accelerations at both cuffs (plus knee-joint transport acceleration rotated
      into the shank frame via current knee estimate theta_hat) before extracting
      the gravity inclination vector. This eliminates the rectified dynamic bias
      that plagues naive complementary filters during brisk gait swing!
  - Per-segment adaptive acceleration-gated Mahony-style complementary pitch
    observer with online PI gyroscope bias estimation:
      * Gravity inclinometer: phi_acc = atan2(-g_x, g_z)
      * Dynamic acceleration magnitude gate:
            w_a = 1 / (1 + ((||g_est|| - g) / (g * eps_g))^2)
        Suppresses unmodeled impact/stumble accelerations.
      * 2nd-order PI observer:
            phi_pred = phi + (gy - b_g) * dt
            r        = wrap_pi(phi_acc - phi_pred)
            phi     += kp * w_a * dt * r
            b_g     -= ki * w_a * dt * r
  - Relative knee flexion angle & velocity:
      theta_knee_hat  = phi_shank_hat - phi_thigh_hat
      dtheta_knee_hat = lpf((gy_shank - b_shank) - (gy_thigh - b_thigh))
    Common-mode hip/pelvis pitch cancels identically across both 6-axis IMUs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

GRAVITY_MPS2 = 9.81

# Known wearable knee-brace IMU cuff mounting geometry (from models/knee_exoskeleton.xml)
THIGH_IMU_OFFSET_M = (0.078, 0.0, -0.220)  # relative to hip joint in thigh frame
SHANK_IMU_OFFSET_M = (0.060, 0.0, -0.180)  # relative to knee joint in shank frame
THIGH_LENGTH_M = 0.420  # hip-to-knee segment length


def _wrap_pi(angle_rad: float) -> float:
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


def _rotate_y_transpose(vec: np.ndarray, angle_rad: float) -> np.ndarray:
    """Transform a vector from parent frame into frame rotated by +angle about +Y.

    R_y(delta)^T * [vx, vy, vz]^T = [ c*vx - s*vz, vy, s*vx + c*vz ]
    """
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return np.array(
        [
            c * vec[0] - s * vec[2],
            vec[1],
            s * vec[0] + c * vec[2],
        ],
        dtype=np.float64,
    )


@dataclass
class ImuNoiseConfig:
    """ICM-42688-P noise, gyro bias drift, and soft-tissue / strap slippage parameters."""

    accel_noise_std_mps2: float = 0.25  # ~0.025 g wearable vibration + MEMS noise
    gyro_noise_std_dps: float = 0.45  # ~0.45 deg/s wearable cuff vibration + MEMS noise
    thigh_gyro_bias_dps: float = 1.80  # Uncalibrated DC gyro bias (+1.8 deg/s)
    shank_gyro_bias_dps: float = -1.50  # Uncalibrated DC gyro bias (-1.5 deg/s)
    gyro_bias_rw_dps_sqrt_s: float = 0.02  # Slow bias random walk
    strap_slip_amp_deg: float = 3.5  # Configurable soft-tissue / strap slippage (+-3 to +-5 deg)
    strap_slip_freq_hz: float = 0.35  # Slow cyclic soft-tissue / cuff migration rate
    seed: int = 42


class WearableDualImuSensorModel:
    """Corrupts clean MuJoCo `<accelerometer>` and `<gyro>` outputs with realistic wearable artifacts."""

    def __init__(self, config: ImuNoiseConfig | None = None) -> None:
        self.cfg = config if config is not None else ImuNoiseConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.reset()

    def reset(self) -> None:
        self.rng = np.random.default_rng(self.cfg.seed)
        self.thigh_bias_rad_s = math.radians(self.cfg.thigh_gyro_bias_dps)
        self.shank_bias_rad_s = math.radians(self.cfg.shank_gyro_bias_dps)
        self._prev_slip_thigh = 0.0
        self._prev_slip_shank = 0.0
        self._initialized = False

    def _strap_slip_angles(self, t: float, exo_torque_nm: float) -> Tuple[float, float]:
        """Compute realistic sagittal cuff-to-bone misalignment (rad) for thigh & shank cuffs."""
        amp_rad = math.radians(self.cfg.strap_slip_amp_deg)
        if amp_rad <= 0.0:
            return 0.0, 0.0
        w = 2.0 * math.pi * self.cfg.strap_slip_freq_hz
        torque_norm = float(np.clip(exo_torque_nm / 15.0, -1.0, 1.0))
        # Each cuff undergoes bounded soft-tissue compliance + muscle-contraction shift
        # such that net relative knee-cuff misalignment spans up to +-strap_slip_amp_deg.
        slip_thigh = 0.55 * amp_rad * (
            0.65 * math.sin(w * t + 0.4)
            + 0.20 * math.sin(2.3 * w * t)
            - 0.15 * torque_norm
        )
        slip_shank = 0.55 * amp_rad * (
            -0.55 * math.sin(w * t + 1.0)
            + 0.20 * math.cos(1.9 * w * t)
            + 0.25 * torque_norm
        )
        slip_thigh = float(np.clip(slip_thigh, -amp_rad, amp_rad))
        slip_shank = float(np.clip(slip_shank, -amp_rad, amp_rad))
        return slip_thigh, slip_shank

    def corrupt(
        self,
        t: float,
        dt: float,
        thigh_acc_clean: np.ndarray,
        thigh_gyro_clean: np.ndarray,
        shank_acc_clean: np.ndarray,
        shank_gyro_clean: np.ndarray,
        exo_torque_nm: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Apply strap slippage rotation, gyro bias drift, and ICM-42688-P noise."""
        rw_std = math.radians(self.cfg.gyro_bias_rw_dps_sqrt_s) * math.sqrt(max(dt, 1e-6))
        self.thigh_bias_rad_s += float(self.rng.normal(0.0, rw_std))
        self.shank_bias_rad_s += float(self.rng.normal(0.0, rw_std))

        slip_t, slip_s = self._strap_slip_angles(t, exo_torque_nm)
        if not self._initialized:
            slip_t_dot = 0.0
            slip_s_dot = 0.0
            self._initialized = True
        else:
            slip_t_dot = (slip_t - self._prev_slip_thigh) / max(dt, 1e-6)
            slip_s_dot = (slip_s - self._prev_slip_shank) / max(dt, 1e-6)
        self._prev_slip_thigh = slip_t
        self._prev_slip_shank = slip_s

        t_acc = _rotate_y_transpose(thigh_acc_clean, slip_t)
        s_acc = _rotate_y_transpose(shank_acc_clean, slip_s)
        t_gyro = _rotate_y_transpose(thigh_gyro_clean, slip_t)
        s_gyro = _rotate_y_transpose(shank_gyro_clean, slip_s)

        t_gyro[1] += slip_t_dot + self.thigh_bias_rad_s
        s_gyro[1] += slip_s_dot + self.shank_bias_rad_s

        g_std = math.radians(self.cfg.gyro_noise_std_dps)
        a_std = self.cfg.accel_noise_std_mps2
        t_acc = t_acc + self.rng.normal(0.0, a_std, size=3)
        s_acc = s_acc + self.rng.normal(0.0, a_std, size=3)
        t_gyro = t_gyro + self.rng.normal(0.0, g_std, size=3)
        s_gyro = s_gyro + self.rng.normal(0.0, g_std, size=3)

        net_slip_deg = math.degrees(slip_s - slip_t)
        return t_acc, t_gyro, s_acc, s_gyro, net_slip_deg


class AdaptiveSagittalPitchObserver:
    """Magnetometer-free single-segment adaptive complementary pitch + gyro-bias observer."""

    def __init__(
        self,
        dt: float = 0.002,
        kp: float = 2.8,
        ki_bias: float = 2.0,
        accel_gate_eps: float = 0.06,
        max_bias_dps: float = 25.0,
    ) -> None:
        self.dt = float(dt)
        self.kp = float(kp)
        self.ki_bias = float(ki_bias)
        self.accel_gate_eps = float(accel_gate_eps)
        self.max_bias_rad_s = math.radians(max_bias_dps)
        self.reset()

    def reset(self, init_angle_rad: float | None = None) -> None:
        self.pitch_rad = 0.0 if init_angle_rad is None else float(init_angle_rad)
        self.rate_rad_s = 0.0
        self.gyro_bias_rad_s = 0.0
        self.last_accel_weight = 1.0
        self._initialized = init_angle_rad is not None

    def update(self, grav_est_mps2: np.ndarray, gyro_rad_s: np.ndarray) -> Tuple[float, float]:
        """Update sagittal pitch estimate (rad) using lever-arm compensated gravity vector."""
        gx, gy_a, gz = float(grav_est_mps2[0]), float(grav_est_mps2[1]), float(grav_est_mps2[2])
        gy = float(gyro_rad_s[1])

        acc_pitch = math.atan2(-gx, gz)
        acc_norm = math.sqrt(gx * gx + gy_a * gy_a + gz * gz)
        norm_err = abs(acc_norm - GRAVITY_MPS2) / GRAVITY_MPS2

        # Smooth dynamic-acceleration gate rejects unmodeled shocks / stumble impacts
        w_a = 1.0 / (1.0 + (norm_err / self.accel_gate_eps) ** 2)
        self.last_accel_weight = w_a

        if not self._initialized:
            self.pitch_rad = acc_pitch
            self.rate_rad_s = gy - self.gyro_bias_rad_s
            self._initialized = True
            return self.pitch_rad, self.rate_rad_s

        omega_corr = gy - self.gyro_bias_rad_s
        pred_pitch = self.pitch_rad + omega_corr * self.dt
        innovation = _wrap_pi(acc_pitch - pred_pitch)

        self.pitch_rad = pred_pitch + (self.kp * w_a * self.dt) * innovation
        if self.ki_bias > 0.0:
            self.gyro_bias_rad_s -= (self.ki_bias * w_a * self.dt) * innovation
            self.gyro_bias_rad_s = float(
                np.clip(self.gyro_bias_rad_s, -self.max_bias_rad_s, self.max_bias_rad_s)
            )

        self.rate_rad_s = gy - self.gyro_bias_rad_s
        return self.pitch_rad, self.rate_rad_s


@dataclass
class DualImuEstimate:
    """Output state from the 500 Hz Dual-IMU closed-loop knee estimator."""

    knee_angle_rad: float
    knee_vel_rad_s: float
    thigh_pitch_rad: float
    shank_pitch_rad: float
    thigh_bias_dps: float
    shank_bias_dps: float
    accel_trust_weight: float


class DualImuKneeEstimator:
    """Magnetometer-free 6-axis Dual-IMU knee flexion angle & velocity estimator (500 Hz).

    Combines:
      1. Kinematic lever-arm dynamic acceleration subtraction (centripetal + tangential
         accelerations at thigh cuff, knee joint, and shank cuff) using only the 6-axis gyros.
      2. Adaptive acceleration-gated Mahony-style complementary pitch observers with online
         PI gyro-bias estimation on both segments.
      3. Differential sagittal knee fusion:
           theta_knee_hat  = phi_shank_hat - phi_thigh_hat
           dtheta_knee_hat = lpf(omega_shank_corr - omega_thigh_corr)
    """

    def __init__(
        self,
        dt: float = 0.002,
        kp: float = 2.8,
        ki_bias: float = 2.0,
        accel_gate_eps: float = 0.06,
        vel_lpf_cutoff_hz: float = 25.0,
        alpha_lpf_cutoff_hz: float = 14.0,
        enable_lever_arm_comp: bool = True,
        anatomical_clamp: bool = True,
    ) -> None:
        self.dt = float(dt)
        self.thigh_obs = AdaptiveSagittalPitchObserver(
            dt=dt, kp=kp, ki_bias=ki_bias, accel_gate_eps=accel_gate_eps
        )
        self.shank_obs = AdaptiveSagittalPitchObserver(
            dt=dt, kp=kp, ki_bias=ki_bias, accel_gate_eps=accel_gate_eps
        )
        self.enable_lever_arm_comp = bool(enable_lever_arm_comp)
        self.anatomical_clamp = bool(anatomical_clamp)

        rc_v = 1.0 / (2.0 * math.pi * max(vel_lpf_cutoff_hz, 1.0))
        self._vel_alpha = self.dt / (rc_v + self.dt)

        rc_a = 1.0 / (2.0 * math.pi * max(alpha_lpf_cutoff_hz, 1.0))
        self._acc_alpha = self.dt / (rc_a + self.dt)
        self.reset()

    def reset(
        self,
        init_thigh_pitch_rad: float | None = None,
        init_shank_pitch_rad: float | None = None,
    ) -> None:
        self.thigh_obs.reset(init_thigh_pitch_rad)
        self.shank_obs.reset(init_shank_pitch_rad)
        self._vel_filt_rad_s = 0.0
        self._vel_initialized = False
        self._prev_wt = 0.0
        self._prev_ws = 0.0
        self._alpha_t = 0.0
        self._alpha_s = 0.0
        self._rate_initialized = False
        self._last_knee_rad = (
            0.0
            if (init_thigh_pitch_rad is None or init_shank_pitch_rad is None)
            else float(init_shank_pitch_rad - init_thigh_pitch_rad)
        )

    @staticmethod
    def _rot_linear_accel(omega_y: float, alpha_y: float, offset_xyz: Tuple[float, float, float]) -> np.ndarray:
        """Linear acceleration of a point at `offset_xyz` on a sagittal rotating link.

        a_rot = alpha x r + omega x (omega x r)
              = [ alpha_y * z - omega_y^2 * x, 0, -alpha_y * x - omega_y^2 * z ]
        """
        rx, _, rz = offset_xyz
        w2 = omega_y * omega_y
        return np.array(
            [
                alpha_y * rz - w2 * rx,
                0.0,
                -alpha_y * rx - w2 * rz,
            ],
            dtype=np.float64,
        )

    def update(
        self,
        thigh_acc: np.ndarray,
        thigh_gyro: np.ndarray,
        shank_acc: np.ndarray,
        shank_gyro: np.ndarray,
    ) -> DualImuEstimate:
        """Process one synchronized 12-channel dual-IMU sample at 500 Hz."""
        wt = float(thigh_gyro[1]) - self.thigh_obs.gyro_bias_rad_s
        ws = float(shank_gyro[1]) - self.shank_obs.gyro_bias_rad_s

        # Low-pass filtered sagittal angular accelerations for lever-arm compensation
        if not self._rate_initialized:
            self._prev_wt = wt
            self._prev_ws = ws
            self._alpha_t = 0.0
            self._alpha_s = 0.0
            self._rate_initialized = True
        else:
            raw_at = (wt - self._prev_wt) / self.dt
            raw_as = (ws - self._prev_ws) / self.dt
            self._alpha_t += self._acc_alpha * (raw_at - self._alpha_t)
            self._alpha_s += self._acc_alpha * (raw_as - self._alpha_s)
            self._prev_wt = wt
            self._prev_ws = ws

        if self.enable_lever_arm_comp and self.thigh_obs._initialized:
            # Subtract thigh cuff rotational acceleration from thigh accelerometer
            a_lin_thigh = self._rot_linear_accel(wt, self._alpha_t, THIGH_IMU_OFFSET_M)
            g_thigh = thigh_acc - a_lin_thigh

            # Knee joint acceleration in thigh frame, rotated into shank frame via theta_hat
            a_knee_in_thigh = self._rot_linear_accel(wt, self._alpha_t, (0.0, 0.0, -THIGH_LENGTH_M))
            a_knee_in_shank = _rotate_y_transpose(a_knee_in_thigh, self._last_knee_rad)
            a_lin_shank = a_knee_in_shank + self._rot_linear_accel(ws, self._alpha_s, SHANK_IMU_OFFSET_M)
            g_shank = shank_acc - a_lin_shank
        else:
            g_thigh = thigh_acc
            g_shank = shank_acc

        phi_t, w_t = self.thigh_obs.update(g_thigh, thigh_gyro)
        phi_s, w_s = self.shank_obs.update(g_shank, shank_gyro)

        knee_angle = phi_s - phi_t
        if self.anatomical_clamp:
            knee_angle = float(np.clip(knee_angle, math.radians(-5.0), math.radians(135.0)))
        self._last_knee_rad = knee_angle

        raw_vel = w_s - w_t
        if not self._vel_initialized:
            self._vel_filt_rad_s = raw_vel
            self._vel_initialized = True
        else:
            self._vel_filt_rad_s += self._vel_alpha * (raw_vel - self._vel_filt_rad_s)

        return DualImuEstimate(
            knee_angle_rad=knee_angle,
            knee_vel_rad_s=self._vel_filt_rad_s,
            thigh_pitch_rad=phi_t,
            shank_pitch_rad=phi_s,
            thigh_bias_dps=math.degrees(self.thigh_obs.gyro_bias_rad_s),
            shank_bias_dps=math.degrees(self.shank_obs.gyro_bias_rad_s),
            accel_trust_weight=0.5
            * (self.thigh_obs.last_accel_weight + self.shank_obs.last_accel_weight),
        )
