"""Exoskeleton control strategies, weakened patient neuromotor model, and SEA/BLDC actuator dynamics.

Exoskeleton Actuator Hardware Constraints:
  - Strict safety torque saturation : +-15.0 N*m
  - Pure transport / comms delay    : 5.0 ms (5 steps at 1 kHz physics)
  - 1st-order actuator bandwidth    : tau_act = 0.015 s (~10.6 Hz torque loop)

Control Strategies Benchmarked:
  1. Unassisted              : tau_exo = 0 N*m (weakened patient baseline)
  2. Rigid_PD                : K = 60.0 N*m/rad, B = 4.5 N*m*s/rad (stiff trajectory tracking)
  3. Impedance_Fixed         : K = 25.0 N*m/rad, B = 2.5 N*m*s/rad (compliant pHRI balance)
  4. AAN_Adaptive_Impedance  : Assist-as-Needed adaptive stiffness K(t) in [4.0, 42.0] N*m/rad
                               with +-3.0 deg error deadband, forgetting-factor decay inside
                               deadband, rate-limited ramp outside deadband, and passivity-
                               preserving adaptive damping B(t) = 2*zeta*sqrt(I_eff*K(t)).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Tuple

import numpy as np

MAX_EXO_TORQUE_NM = 15.0
SHANK_FOOT_EFF_INERTIA = 0.365  # Effective rotational inertia of shank+cuff+foot about knee (kg*m^2)


class ActuatorDynamics:
    """Realistic wearable knee-brace actuator: 5 ms delay + 1st-order lag + +-15 N*m clamp."""

    def __init__(
        self,
        dt_physics: float = 0.001,
        delay_s: float = 0.005,
        time_constant_s: float = 0.015,
        max_torque_nm: float = MAX_EXO_TORQUE_NM,
    ) -> None:
        self.dt = float(dt_physics)
        self.delay_steps = max(1, int(round(delay_s / dt_physics)))
        self.tau = max(float(time_constant_s), 1e-4)
        self.max_torque_nm = float(max_torque_nm)
        self.reset()

    def reset(self) -> None:
        self._buffer: deque[float] = deque([0.0] * self.delay_steps, maxlen=self.delay_steps)
        self._torque_nm = 0.0

    def step(self, cmd_torque_nm: float) -> float:
        """Advance actuator by one physics step (1 kHz) and return realized safety-clamped torque."""
        # Command saturation before transport delay
        clamped_cmd = float(np.clip(cmd_torque_nm, -self.max_torque_nm, self.max_torque_nm))
        delayed_cmd = self._buffer[0]
        self._buffer.append(clamped_cmd)

        # Exact discrete exponential 1st-order lag (unconditionally stable)
        alpha = 1.0 - math.exp(-self.dt / self.tau)
        self._torque_nm += alpha * (delayed_cmd - self._torque_nm)

        # Final hard safety clamp: |tau_exo| <= 15.0 N*m guaranteed
        self._torque_nm = float(np.clip(self._torque_nm, -self.max_torque_nm, self.max_torque_nm))
        return self._torque_nm

    @property
    def current_torque_nm(self) -> float:
        return self._torque_nm


class WeakenedPatientModel:
    """Post-stroke / rehabilitation patient voluntary knee muscle controller.

    Models:
      - Reduced voluntary strength (40-60% motor deficit relative to healthy baseline)
      - Progressive muscle fatigue across repetitions (linear strength decay from start -> end)
      - Physiological neuromuscular reflex latency (30 ms) & band-limited tremor noise
      - Voluntary force saturation (weakened peak torque ~7.5-9.5 N*m)
    """

    def __init__(
        self,
        dt_ctrl: float = 0.002,
        duration_s: float = 12.0,
        strength_start: float = 0.50,
        strength_end: float = 0.35,
        base_kp: float = 34.0,
        base_kd: float = 3.0,
        max_healthy_torque_nm: float = 18.0,
        tremor_std_nm: float = 0.14,
        reflex_delay_s: float = 0.040,
        seed: int = 101,
    ) -> None:
        self.dt_ctrl = float(dt_ctrl)
        self.duration_s = max(float(duration_s), 1e-3)
        self.strength_start = float(strength_start)
        self.strength_end = float(strength_end)
        self.base_kp = float(base_kp)
        self.base_kd = float(base_kd)
        self.max_healthy_torque_nm = float(max_healthy_torque_nm)
        self.tremor_std_nm = float(tremor_std_nm)
        self.delay_steps = max(1, int(round(reflex_delay_s / dt_ctrl)))
        self.seed = int(seed)
        self.reset()

    def reset(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self._tremor_state = 0.0
        self._cmd_delay: deque[float] = deque([0.0] * self.delay_steps, maxlen=self.delay_steps)

    def strength_at(self, t: float) -> float:
        frac = float(np.clip(t / self.duration_s, 0.0, 1.0))
        return self.strength_start + frac * (self.strength_end - self.strength_start)

    def compute_torque(
        self,
        t: float,
        theta_ref: float,
        dtheta_ref: float,
        theta_true: float,
        dtheta_true: float,
        phi_shank_world: float,
    ) -> float:
        """Return weakened human muscle torque (N*m) applied to `human_muscle_torque`."""
        s = self.strength_at(t)

        # Partial internal gravity awareness (~45% of actual shank+foot gravity torque scaled by strength)
        # Gravity torque opposing knee flexion: m_s*g*l_s + m_f*g*l_f ~ 9.9 N*m * sin(phi_shank_world)
        ff_grav = 0.50 * s * 9.9 * math.sin(phi_shank_world)

        # Voluntary closed-loop tracking effort scaled by residual neuromuscular strength
        err = theta_ref - theta_true
        derr = dtheta_ref - dtheta_true
        tau_vol = ff_grav + s * (self.base_kp * err + self.base_kd * derr)

        # Band-limited physiological motor-unit firing noise (~8 Hz LPF)
        alpha_n = self.dt_ctrl / (0.020 + self.dt_ctrl)
        raw_noise = float(self.rng.normal(0.0, self.tremor_std_nm / math.sqrt(alpha_n)))
        self._tremor_state += alpha_n * (raw_noise - self._tremor_state)

        vol_cap = s * self.max_healthy_torque_nm
        tau_intended = float(np.clip(tau_vol, -vol_cap, vol_cap)) + self._tremor_state

        # Physiological neuromuscular latency buffer
        out = self._cmd_delay[0]
        self._cmd_delay.append(tau_intended)
        return out


@dataclass
class ControllerStepInfo:
    """Diagnostic output returned on each 500 Hz controller tick."""

    cmd_torque_nm: float
    stiffness_nm_rad: float
    damping_nms_rad: float
    in_deadband: bool


class BaseExoController:
    """Common interface for knee exoskeleton controllers."""

    name: str = "Base"

    def reset(self) -> None:
        pass

    def compute(
        self,
        dt: float,
        theta_ref: float,
        dtheta_ref: float,
        theta_meas: float,
        dtheta_meas: float,
    ) -> ControllerStepInfo:
        raise NotImplementedError


class UnassistedController(BaseExoController):
    """Zero-assistance transparent mode (baseline weakened patient alone)."""

    name = "Unassisted"

    def compute(
        self,
        dt: float,
        theta_ref: float,
        dtheta_ref: float,
        theta_meas: float,
        dtheta_meas: float,
    ) -> ControllerStepInfo:
        return ControllerStepInfo(
            cmd_torque_nm=0.0,
            stiffness_nm_rad=0.0,
            damping_nms_rad=0.0,
            in_deadband=True,
        )


class RigidPDController(BaseExoController):
    """High-stiffness rigid trajectory-tracking PD controller (K=60 N*m/rad)."""

    name = "Rigid_PD"

    def __init__(
        self,
        kp: float = 60.0,
        kd: float = 4.5,
        max_torque_nm: float = MAX_EXO_TORQUE_NM,
    ) -> None:
        self.kp = float(kp)
        self.kd = float(kd)
        self.max_torque_nm = float(max_torque_nm)

    def compute(
        self,
        dt: float,
        theta_ref: float,
        dtheta_ref: float,
        theta_meas: float,
        dtheta_meas: float,
    ) -> ControllerStepInfo:
        err = theta_ref - theta_meas
        derr = dtheta_ref - dtheta_meas
        tau = float(np.clip(self.kp * err + self.kd * derr, -self.max_torque_nm, self.max_torque_nm))
        return ControllerStepInfo(
            cmd_torque_nm=tau,
            stiffness_nm_rad=self.kp,
            damping_nms_rad=self.kd,
            in_deadband=False,
        )


class FixedImpedanceController(BaseExoController):
    """Fixed compliant pHRI impedance controller (K=25 N*m/rad, B=2.5 N*m*s/rad)."""

    name = "Impedance_Fixed"

    def __init__(
        self,
        stiffness_k: float = 25.0,
        damping_b: float = 2.5,
        max_torque_nm: float = MAX_EXO_TORQUE_NM,
    ) -> None:
        self.k = float(stiffness_k)
        self.b = float(damping_b)
        self.max_torque_nm = float(max_torque_nm)

    def compute(
        self,
        dt: float,
        theta_ref: float,
        dtheta_ref: float,
        theta_meas: float,
        dtheta_meas: float,
    ) -> ControllerStepInfo:
        err = theta_ref - theta_meas
        derr = dtheta_ref - dtheta_meas
        tau = float(np.clip(self.k * err + self.b * derr, -self.max_torque_nm, self.max_torque_nm))
        return ControllerStepInfo(
            cmd_torque_nm=tau,
            stiffness_nm_rad=self.k,
            damping_nms_rad=self.b,
            in_deadband=False,
        )


class AANAdaptiveImpedanceController(BaseExoController):
    """Assist-as-Needed (AAN) Adaptive Impedance Controller with +-3 deg deadband & forgetting factor.

    Adaptation Law (Wolbrecht et al., IEEE T-NSRE 2008; Emken et al., 2007):
      - Error deadband: delta_db = 3.0 deg (0.05236 rad).
      - Inside deadband (|e| <= delta_db):
            dK/dt = -lambda_decay * (K - K_min)
        Stiffness decays smoothly via forgetting factor so the patient stays actively engaged
        (anti-slacking) and small wearable strap-slippage residuals do not provoke fighting torque.
      - Outside deadband (|e| > delta_db):
            dK/dt = clip(gamma_ramp * (|e| - delta_db) - lambda_leak * (K - K_min),
                         -rate_down_max, +rate_up_max)
        Rate-limited upward adaptation prevents sudden rigid stiffening during brief (80 ms)
        stumble impulses while smoothly ramping assistance when the patient fatigues or lags.
      - Passivity-preserving adaptive damping:
            B(t) = clip(2 * zeta * sqrt(I_eff * K(t)), B_min, B_max)
      - Torque safety clamp: |tau_cmd| <= 15.0 N*m.
    """

    name = "AAN_Adaptive_Impedance"

    def __init__(
        self,
        deadband_deg: float = 3.0,
        k_min: float = 5.0,
        k_max: float = 44.0,
        k_init: float = 9.0,
        forgetting_rate: float = 1.8,  # s^-1 decay inside deadband (tau ~ 0.56 s)
        ramp_gain: float = 165.0,  # N*m / (rad^2 * s) stiffness adaptation gain outside deadband
        leak_rate: float = 0.14,  # s^-1 mild anti-slacking leak even outside deadband
        max_ramp_up_rate: float = 30.0,  # N*m/(rad*s) rate limit preserves impact compliance
        damping_zeta: float = 0.62,
        b_min: float = 1.0,
        b_max: float = 2.6,
        max_torque_nm: float = MAX_EXO_TORQUE_NM,
    ) -> None:
        self.deadband_rad = math.radians(deadband_deg)
        self.k_min = float(k_min)
        self.k_max = float(k_max)
        self.k_init = float(k_init)
        self.forgetting_rate = float(forgetting_rate)
        self.ramp_gain = float(ramp_gain)
        self.leak_rate = float(leak_rate)
        self.max_ramp_up_rate = float(max_ramp_up_rate)
        self.damping_zeta = float(damping_zeta)
        self.b_min = float(b_min)
        self.b_max = float(b_max)
        self.max_torque_nm = float(max_torque_nm)
        self.reset()

    def reset(self) -> None:
        self.k_current = self.k_init

    def _damping_from_k(self, k_val: float) -> float:
        b_crit = 2.0 * self.damping_zeta * math.sqrt(SHANK_FOOT_EFF_INERTIA * max(k_val, 0.1))
        return float(np.clip(b_crit, self.b_min, self.b_max))

    def compute(
        self,
        dt: float,
        theta_ref: float,
        dtheta_ref: float,
        theta_meas: float,
        dtheta_meas: float,
    ) -> ControllerStepInfo:
        err = theta_ref - theta_meas
        derr = dtheta_ref - dtheta_meas
        abs_err = abs(err)
        in_deadband = abs_err <= self.deadband_rad

        if in_deadband:
            dk_dt = -self.forgetting_rate * (self.k_current - self.k_min)
        else:
            excess = abs_err - self.deadband_rad
            raw_dk_dt = self.ramp_gain * excess - self.leak_rate * (self.k_current - self.k_min)
            dk_dt = float(np.clip(raw_dk_dt, -self.max_ramp_up_rate, self.max_ramp_up_rate))

        self.k_current = float(np.clip(self.k_current + dk_dt * dt, self.k_min, self.k_max))
        b_current = self._damping_from_k(self.k_current)

        # Smooth deadband torque attenuation (transparent inside +-3 deg, zero permanent offset droop)
        blend = float(
            np.clip(
                0.25 + 0.75 * (abs_err - 0.5 * self.deadband_rad) / (1.5 * self.deadband_rad),
                0.25,
                1.0,
            )
        )
        b_eff = (0.65 if in_deadband else 1.0) * b_current
        tau_raw = (blend * self.k_current) * err + b_eff * derr
        tau_cmd = float(np.clip(tau_raw, -self.max_torque_nm, self.max_torque_nm))

        return ControllerStepInfo(
            cmd_torque_nm=tau_cmd,
            stiffness_nm_rad=self.k_current,
            damping_nms_rad=b_eff,
            in_deadband=in_deadband,
        )


def make_controller(name: str, **kwargs) -> BaseExoController:
    """Factory for the 4 benchmark exoskeleton control strategies."""
    if name == "Unassisted":
        return UnassistedController()
    if name == "Rigid_PD":
        return RigidPDController(**kwargs)
    if name == "Impedance_Fixed":
        return FixedImpedanceController(**kwargs)
    if name == "AAN_Adaptive_Impedance":
        return AANAdaptiveImpedanceController(**kwargs)
    raise ValueError(f"Unknown controller: {name!r}")
