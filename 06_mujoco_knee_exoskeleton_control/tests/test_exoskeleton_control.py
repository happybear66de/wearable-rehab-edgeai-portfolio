"""Comprehensive pytest verification suite for Module 06: MuJoCo Knee Exoskeleton Control."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.controllers import (
    AANAdaptiveImpedanceController,
    ActuatorDynamics,
    MAX_EXO_TORQUE_NM,
)
from src.dual_imu_estimator import DualImuKneeEstimator, ImuNoiseConfig, WearableDualImuSensorModel
from src.sim_runner import DEFAULT_MODEL_PATH, SimConfig, run_mujoco_simulation


# ---------------------------------------------------------------------------
# 1. MJCF Model Integrity, Anthropometry, Joint Limits & Energy Physics
# ---------------------------------------------------------------------------


def test_mjcf_model_loads_and_anthropometry_exact() -> None:
    """Verify MJCF compiles cleanly with exact anthropometric masses, limits, actuators & IMUs."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_MODEL_PATH))
    assert math.isclose(float(model.body("thigh").mass[0]), 7.0, rel_tol=1e-6)
    assert math.isclose(float(model.body("shank").mass[0]), 3.2, rel_tol=1e-6)
    assert math.isclose(float(model.body("foot").mass[0]), 1.0, rel_tol=1e-6)

    knee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "knee_joint")
    knee_range_deg = np.rad2deg(model.jnt_range[knee_id])
    assert math.isclose(float(knee_range_deg[0]), 0.0, abs_tol=1e-3)
    assert math.isclose(float(knee_range_deg[1]), 130.0, abs_tol=1e-2)

    # Required dual actuators on knee + dual on-body IMU sensors
    act_names = {model.actuator(i).name for i in range(model.nu)}
    assert {"human_muscle_torque", "exo_assist_torque", "hip_drive_torque"}.issubset(act_names)

    exo_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "exo_assist_torque")
    assert list(model.actuator_ctrlrange[exo_id]) == [-15.0, 15.0]

    sensor_names = {model.sensor(i).name for i in range(model.nsensor)}
    assert {"thigh_accel", "thigh_gyro", "shank_accel", "shank_gyro"}.issubset(sensor_names)


def test_knee_anatomical_joint_limits_enforced() -> None:
    """Verify knee hinge stays anatomically bounded within [0, 130 deg] under strong torque."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_MODEL_PATH))
    data = mujoco.MjData(model)
    knee_qpos = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "knee_joint")])
    human_act = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "human_muscle_torque")

    # Push hard toward hyperextension (< 0 deg)
    data.qpos[knee_qpos] = math.radians(15.0)
    for _ in range(800):
        data.ctrl[human_act] = -30.0
        mujoco.mj_step(model, data)
    assert math.degrees(float(data.qpos[knee_qpos])) > -2.5

    # Push hard toward hyperflexion (> 130 deg)
    mujoco.mj_resetData(model, data)
    data.qpos[knee_qpos] = math.radians(110.0)
    for _ in range(1200):
        data.ctrl[human_act] = 45.0
        mujoco.mj_step(model, data)
    assert math.degrees(float(data.qpos[knee_qpos])) < 133.0


def test_passive_viscoelastic_energy_dissipation_and_stability() -> None:
    """Verify unactuated limb dissipates mechanical energy monotonically and settles stably."""
    # Part A: Exact step-wise passivity (dE/dt <= 0) without soft-limit contact energy exchange
    model_free = mujoco.MjModel.from_xml_path(str(DEFAULT_MODEL_PATH))
    model_free.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
    model_free.jnt_limited[:] = 0
    data_free = mujoco.MjData(model_free)
    hip_qpos = int(model_free.jnt_qposadr[mujoco.mj_name2id(model_free, mujoco.mjtObj.mjOBJ_JOINT, "hip_joint")])
    knee_qpos = int(model_free.jnt_qposadr[mujoco.mj_name2id(model_free, mujoco.mjtObj.mjOBJ_JOINT, "knee_joint")])
    data_free.qpos[hip_qpos] = math.radians(-25.0)
    data_free.qpos[knee_qpos] = math.radians(75.0)
    mujoco.mj_forward(model_free, data_free)

    e_prev = float(data_free.energy[0] + data_free.energy[1])
    e_init = e_prev
    for _ in range(2500):
        data_free.ctrl[:] = 0.0
        mujoco.mj_step(model_free, data_free)
        e_now = float(data_free.energy[0] + data_free.energy[1])
        assert np.isfinite(e_now)
        assert e_now <= e_prev + 1e-5
        e_prev = e_now
    assert e_prev < e_init - 0.5

    # Part B: Full anatomically limited model settles cleanly to resting equilibrium
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_MODEL_PATH))
    data = mujoco.MjData(model)
    data.qpos[hip_qpos] = math.radians(-25.0)
    data.qpos[knee_qpos] = math.radians(75.0)
    for _ in range(18000):
        data.ctrl[:] = 0.0
        mujoco.mj_step(model, data)
    assert np.all(np.isfinite(data.qpos))
    assert float(np.max(np.abs(data.qvel))) < 0.05


def test_zero_damping_energy_conservation_rk4() -> None:
    """Verify MuJoCo RK4 conserves total Hamiltonian energy when damping & limits are disabled."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_MODEL_PATH))
    model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
    model.dof_damping[:] = 0.0
    model.jnt_limited[:] = 0
    data = mujoco.MjData(model)

    hip_qpos = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hip_joint")])
    knee_qpos = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "knee_joint")])
    data.qpos[hip_qpos] = math.radians(-20.0)
    data.qpos[knee_qpos] = math.radians(65.0)
    mujoco.mj_forward(model, data)

    e0 = float(data.energy[0] + data.energy[1])
    energies = [e0]
    for _ in range(2000):
        mujoco.mj_step(model, data)
        energies.append(float(data.energy[0] + data.energy[1]))

    max_drift = max(abs(e - e0) for e in energies)
    assert max_drift < 1e-3, f"RK4 undamped energy drift too large: {max_drift:.6f} J"


def test_mujoco_dual_imu_sign_convention_and_common_mode_rejection() -> None:
    """Verify static Dual-IMU differential pitch recovers exact knee angle across hip poses."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_MODEL_PATH))
    data = mujoco.MjData(model)
    hip_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hip_joint")
    knee_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "knee_joint")
    hip_qpos = int(model.jnt_qposadr[hip_jnt])
    knee_qpos = int(model.jnt_qposadr[knee_jnt])

    for hip_deg, knee_deg in [(-35.0, 70.0), (10.0, 45.0), (-60.0, 90.0)]:
        mujoco.mj_resetData(model, data)
        data.qpos[hip_qpos] = math.radians(hip_deg)
        data.qpos[knee_qpos] = math.radians(knee_deg)
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        # Cancel gravity + passive spring so qacc == 0 (exact quasi-static posture)
        data.qfrc_applied[:] = data.qfrc_bias[:] - data.qfrc_passive[:]
        mujoco.mj_forward(model, data)

        ta = data.sensor("thigh_accel").data
        sa = data.sensor("shank_accel").data
        phi_t = math.degrees(math.atan2(-float(ta[0]), float(ta[2])))
        phi_s = math.degrees(math.atan2(-float(sa[0]), float(sa[2])))
        assert math.isclose(phi_t, hip_deg, abs_tol=0.15)
        assert math.isclose(phi_s - phi_t, knee_deg, abs_tol=0.15)


# ---------------------------------------------------------------------------
# 2. Actuator Dynamics & Hardware Safety Saturation
# ---------------------------------------------------------------------------


def test_actuator_delay_bandwidth_and_hard_torque_saturation() -> None:
    """Verify exact 5 ms delay, 1st-order rise time, and strict +-15 N*m torque saturation."""
    act = ActuatorDynamics(dt_physics=0.001, delay_s=0.005, time_constant_s=0.015, max_torque_nm=15.0)

    # First 5 steps (0..4 ms) must remain 0.0 due to 5 ms pure transport delay
    early = [act.step(10.0) for _ in range(5)]
    assert all(abs(v) < 1e-12 for v in early)

    # Step 6 begins 1st-order response toward 10.0 N*m
    after_tau = [act.step(10.0) for _ in range(15)]
    assert after_tau[0] > 0.0
    # After 1 time constant (15 ms), step response should be ~63.2% of 10 N*m
    assert math.isclose(after_tau[-1], 10.0 * (1.0 - math.exp(-1.0)), abs_tol=0.1)

    # Extreme adversarial spikes must never exceed +-15.0 N*m
    for cmd in (500.0, -500.0, 1e6, -1e6):
        for _ in range(40):
            tau = act.step(cmd)
            assert abs(tau) <= MAX_EXO_TORQUE_NM + 1e-12


# ---------------------------------------------------------------------------
# 3. Magnetometer-Free Dual-IMU Estimator Verification
# ---------------------------------------------------------------------------


def test_dual_imu_gyro_bias_convergence_no_magnetometer() -> None:
    """Verify online PI observer converges +1.8/-1.5 deg/s gyro biases and achieves <0.6 deg SS RMSE."""
    res = run_mujoco_simulation(
        SimConfig(
            task_name="squat_assist",
            controller_name="AAN_Adaptive_Impedance",
            feedback_mode="dual_imu_closed_loop",
            strap_slip_amp_deg=0.0,
            seed=42,
        )
    )
    assert res.metrics["imu_est_rmse_ss_deg"] < 0.60
    assert abs(res.metrics["imu_final_thigh_bias_dps"] - 1.80) < 0.25
    assert abs(res.metrics["imu_final_shank_bias_dps"] - (-1.50)) < 0.25


def test_dual_imu_lever_arm_compensation_improves_gait_accuracy() -> None:
    """Verify kinematic lever-arm compensation achieves <1.0 deg gait RMSE & beats uncompensated."""
    res_comp = run_mujoco_simulation(
        SimConfig(
            task_name="gait_tracking",
            controller_name="Impedance_Fixed",
            feedback_mode="encoder_gt",
            strap_slip_amp_deg=0.0,
            enable_lever_arm_comp=True,
            seed=42,
        )
    )
    res_raw = run_mujoco_simulation(
        SimConfig(
            task_name="gait_tracking",
            controller_name="Impedance_Fixed",
            feedback_mode="encoder_gt",
            strap_slip_amp_deg=0.0,
            enable_lever_arm_comp=False,
            seed=42,
        )
    )
    rmse_comp = res_comp.metrics["imu_est_rmse_ss_deg"]
    rmse_raw = res_raw.metrics["imu_est_rmse_ss_deg"]
    assert rmse_comp < 0.80
    assert rmse_comp < rmse_raw * 0.50


def test_dual_imu_strap_slippage_bounded_error() -> None:
    """Verify estimator remains stable & bounded under +-3.5 deg and +-5.0 deg strap slippage."""
    for slip in (3.5, 5.0):
        res = run_mujoco_simulation(
            SimConfig(
                task_name="gait_tracking",
                controller_name="AAN_Adaptive_Impedance",
                feedback_mode="dual_imu_closed_loop",
                strap_slip_amp_deg=slip,
                seed=42,
            )
        )
        assert np.all(np.isfinite(res.theta_hat_deg))
        assert res.metrics["imu_est_rmse_ss_deg"] < 2.8


# ---------------------------------------------------------------------------
# 4. Assist-as-Needed (AAN) Adaptive Impedance Laws
# ---------------------------------------------------------------------------


def test_aan_stiffness_decays_inside_deadband() -> None:
    """Verify AAN stiffness K(t) decays monotonically via forgetting factor inside +-3 deg deadband."""
    ctrl = AANAdaptiveImpedanceController(deadband_deg=3.0, k_min=5.0, k_max=44.0, k_init=30.0)
    ks = []
    for _ in range(500):  # 1.0 s at 500 Hz with 1.5 deg error (< 3.0 deg deadband)
        info = ctrl.compute(0.002, math.radians(30.0), 0.0, math.radians(28.5), 0.0)
        assert info.in_deadband is True
        ks.append(info.stiffness_nm_rad)
    assert all(ks[i + 1] <= ks[i] + 1e-12 for i in range(len(ks) - 1))
    assert ks[-1] < 12.0
    assert ks[-1] >= ctrl.k_min


def test_aan_stiffness_ramps_outside_deadband_and_rate_limited() -> None:
    """Verify AAN stiffness K(t) ramps smoothly outside +-3 deg deadband while obeying rate limit."""
    ctrl = AANAdaptiveImpedanceController(deadband_deg=3.0, k_min=5.0, k_max=44.0, k_init=8.0, max_ramp_up_rate=30.0)
    dt = 0.002
    ks = [ctrl.k_current]
    for _ in range(750):  # 1.5 s with large 18 deg error
        info = ctrl.compute(dt, math.radians(50.0), 0.0, math.radians(32.0), 0.0)
        assert info.in_deadband is False
        assert abs(info.cmd_torque_nm) <= MAX_EXO_TORQUE_NM
        ks.append(info.stiffness_nm_rad)

    diffs = np.diff(ks) / dt
    assert float(np.max(diffs)) <= ctrl.max_ramp_up_rate + 1e-6
    assert ks[-1] > 35.0
    assert ks[-1] <= ctrl.k_max + 1e-9


# ---------------------------------------------------------------------------
# 5. End-to-End Closed-Loop Control & Safety Benchmarks in Real MuJoCo
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task_name", ["squat_assist", "gait_tracking", "stumble_perturbation"])
@pytest.mark.parametrize("ctrl_name", ["Unassisted", "Rigid_PD", "Impedance_Fixed", "AAN_Adaptive_Impedance"])
def test_closed_loop_torque_safety_bounds_all_controllers_and_tasks(task_name: str, ctrl_name: str) -> None:
    """Strict safety invariant: |tau_exo| <= 15.0 N*m across all tasks and controllers (Dual-IMU)."""
    res = run_mujoco_simulation(
        SimConfig(
            task_name=task_name,
            controller_name=ctrl_name,
            feedback_mode="dual_imu_closed_loop",
            strap_slip_amp_deg=3.5,
            seed=42,
        )
    )
    assert np.all(np.isfinite(res.theta_true_deg))
    assert float(np.max(np.abs(res.tau_exo_real_nm))) <= MAX_EXO_TORQUE_NM + 1e-9
    assert float(np.max(np.abs(res.tau_exo_cmd_nm))) <= MAX_EXO_TORQUE_NM + 1e-9


def test_closed_loop_dual_imu_beats_unassisted_on_squat_and_gait() -> None:
    """Verify all assisted controllers (closed-loop noisy Dual-IMU) strongly beat Unassisted baseline."""
    for task in ("squat_assist", "gait_tracking"):
        base = run_mujoco_simulation(
            SimConfig(task_name=task, controller_name="Unassisted", feedback_mode="dual_imu_closed_loop")
        )
        for ctrl in ("Rigid_PD", "Impedance_Fixed", "AAN_Adaptive_Impedance"):
            res = run_mujoco_simulation(
                SimConfig(task_name=task, controller_name=ctrl, feedback_mode="dual_imu_closed_loop")
            )
            assert res.metrics["tracking_rmse_deg"] < base.metrics["tracking_rmse_deg"] * 0.70
            assert res.metrics["human_rms_torque_nm"] < base.metrics["human_rms_torque_nm"] * 0.75


def test_stumble_compliance_aan_and_impedance_beat_rigid_pd_peak_torque() -> None:
    """Verify AAN & Fixed Impedance sharply reduce stumble peak interaction torque vs Rigid PD."""
    r_pd = run_mujoco_simulation(
        SimConfig(task_name="stumble_perturbation", controller_name="Rigid_PD", feedback_mode="dual_imu_closed_loop")
    )
    r_imp = run_mujoco_simulation(
        SimConfig(task_name="stumble_perturbation", controller_name="Impedance_Fixed", feedback_mode="dual_imu_closed_loop")
    )
    r_aan = run_mujoco_simulation(
        SimConfig(task_name="stumble_perturbation", controller_name="AAN_Adaptive_Impedance", feedback_mode="dual_imu_closed_loop")
    )

    pk_pd = r_pd.metrics["stumble_peak_interaction_torque_nm"]
    pk_imp = r_imp.metrics["stumble_peak_interaction_torque_nm"]
    pk_aan = r_aan.metrics["stumble_peak_interaction_torque_nm"]

    assert pk_aan < pk_imp < pk_pd
    assert pk_aan < pk_pd * 0.70  # >30% lower peak stumble interaction torque vs Rigid PD
    assert r_aan.metrics["stumble_recovery_time_s"] < 0.35


def test_aan_saves_mechanical_work_and_resists_strap_slip_vs_rigid_pd() -> None:
    """Verify AAN saves >35% mechanical work and degrades less under +-5 deg strap slip than Rigid PD."""
    pd_0 = run_mujoco_simulation(
        SimConfig(task_name="gait_tracking", controller_name="Rigid_PD", feedback_mode="dual_imu_closed_loop", strap_slip_amp_deg=0.0)
    )
    pd_5 = run_mujoco_simulation(
        SimConfig(task_name="gait_tracking", controller_name="Rigid_PD", feedback_mode="dual_imu_closed_loop", strap_slip_amp_deg=5.0)
    )
    aan_0 = run_mujoco_simulation(
        SimConfig(task_name="gait_tracking", controller_name="AAN_Adaptive_Impedance", feedback_mode="dual_imu_closed_loop", strap_slip_amp_deg=0.0)
    )
    aan_5 = run_mujoco_simulation(
        SimConfig(task_name="gait_tracking", controller_name="AAN_Adaptive_Impedance", feedback_mode="dual_imu_closed_loop", strap_slip_amp_deg=5.0)
    )

    assert aan_5.metrics["exo_abs_work_j"] < pd_5.metrics["exo_abs_work_j"] * 0.65
    pd_slip_delta = pd_5.metrics["tracking_rmse_deg"] - pd_0.metrics["tracking_rmse_deg"]
    aan_slip_delta = aan_5.metrics["tracking_rmse_deg"] - aan_0.metrics["tracking_rmse_deg"]
    assert aan_slip_delta < pd_slip_delta


def test_mujoco_offscreen_renderer_produces_valid_rgb_frame() -> None:
    """Verify native MuJoCo offscreen Renderer produces a valid non-blank 3D RGB image."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_MODEL_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, height=240, width=320) as renderer:
        renderer.update_scene(data, camera="three_quarter_view")
        rgb = renderer.render()
    assert rgb.shape == (240, 320, 3)
    assert rgb.dtype == np.uint8
    assert float(rgb.std()) > 15.0
