"""Comprehensive pytest verification suite (>=16 tests) for Module 07:
Magnetometer-Free 6-Axis Wearable IMU Fusion (ES-EKF, Mahony, Madgwick, Complementary)
& C++17 / ARM Cortex-M4F Embedded Parity.
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.fusion_estimators import (
    GRAVITY_MPS2,
    Complementary6Axis,
    DualIMUKneeEstimator,
    ESEKFConfig,
    ErrorStateEKF6Axis,
    Madgwick6Axis,
    Madgwick9Axis,
    Mahony6Axis,
    euler_zyx_to_rotmat,
    extract_knee_angle_hinge_aligned,
    geodesic_angle_deg,
    identify_hinge_axes_seel,
    quat_conj,
    quat_from_rotvec,
    quat_mul,
    quat_normalize,
    quat_to_rotmat,
    rotmat_to_quat,
    rotvec_from_quat,
    tilt_error_deg,
)
from src.run_fusion_benchmark import generate_scenario_data

MOD_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = MOD_ROOT / "results"
CPP_HOST_BIN = MOD_ROOT / "cpp_esekf" / "tests" / "build" / "test_esekf_host"
PARITY_S1 = MOD_ROOT / "cpp_esekf" / "tests" / "build" / "parity_S1.bin"
PARITY_S3 = MOD_ROOT / "cpp_esekf" / "tests" / "build" / "parity_S3.bin"


def test_01_quaternion_algebra_invariants() -> None:
    q1 = quat_normalize(np.array([0.8, -0.3, 0.4, 0.2]))
    q2 = quat_normalize(np.array([0.5, 0.6, -0.2, 0.5]))
    q3 = quat_normalize(np.array([0.9, 0.1, 0.3, -0.25]))

    # Associativity
    lhs = quat_mul(quat_mul(q1, q2), q3)
    rhs = quat_mul(q1, quat_mul(q2, q3))
    np.testing.assert_allclose(lhs, rhs, atol=1e-12)

    # Conjugate inverse
    ident = quat_mul(q1, quat_conj(q1))
    np.testing.assert_allclose(ident, np.array([1.0, 0.0, 0.0, 0.0]), atol=1e-12)

    # Rotation matrix SO(3) orthogonality & round-trip
    R = quat_to_rotmat(q1)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert math.isclose(float(np.linalg.det(R)), 1.0, abs_tol=1e-12)
    q_rt = rotmat_to_quat(R)
    assert geodesic_angle_deg(q1, q_rt) < 1e-10


def test_02_so3_exp_log_roundtrip() -> None:
    test_vecs = [
        np.array([1e-8, -2e-8, 3e-8]),
        np.array([0.001, -0.002, 0.003]),
        np.array([0.4, -0.7, 0.5]),
        np.array([1.5, -1.2, 1.1]),  # ~127 deg
    ]
    for v in test_vecs:
        q = quat_from_rotvec(v)
        assert abs(float(np.linalg.norm(q)) - 1.0) < 1e-12
        v_rec = rotvec_from_quat(q)
        np.testing.assert_allclose(v_rec, v, atol=1e-10)


def test_03_all_estimators_unit_norm_invariance() -> None:
    rng = np.random.default_rng(42)
    estimators = [
        Complementary6Axis(),
        Madgwick6Axis(),
        Madgwick9Axis(),
        Mahony6Axis(),
        ErrorStateEKF6Axis(),
    ]
    g0 = np.array([0.0, 0.0, GRAVITY_MPS2])
    m0 = np.array([36.8, 0.0, -25.8])
    for est in estimators:
        est.reset(acc_init=g0, mag_init=m0)
        max_norm_err = 0.0
        for k in range(1500):
            t = k * 0.002
            gyro = np.array([0.3 * math.sin(4 * t), 1.4 * math.cos(3 * t), 0.2 * math.sin(2 * t)])
            acc = g0 + rng.normal(0.0, 0.2, size=3)
            mag = m0 + rng.normal(0.0, 0.5, size=3)
            q = est.update(gyro, acc, 0.002, mag=mag)
            max_norm_err = max(max_norm_err, abs(float(np.linalg.norm(q)) - 1.0))
        assert max_norm_err < 1e-12, f"{est.name} violated unit quaternion norm: {max_norm_err}"


def test_04_zero_yaw_drift_leakage_into_knee_angle() -> None:
    j = np.array([0.0, 1.0, 0.0])
    u = np.array([0.0, 0.0, 1.0])
    for knee_true_deg in [0.0, 18.5, 45.0, 72.3, 95.0, 120.0]:
        R_t = euler_zyx_to_rotmat(math.radians(6.0), math.radians(-38.0), math.radians(22.0))
        R_s = R_t @ euler_zyx_to_rotmat(0.0, math.radians(knee_true_deg), 0.0)
        q_t = rotmat_to_quat(R_t)
        q_s = rotmat_to_quat(R_s)

        for yaw_t_deg, yaw_s_deg in [(0.0, 90.0), (-135.0, 45.0), (179.0, -178.0), (33.0, -112.0)]:
            q_td = quat_mul(quat_from_rotvec(np.array([0.0, 0.0, math.radians(yaw_t_deg)])), q_t)
            q_sd = quat_mul(quat_from_rotvec(np.array([0.0, 0.0, math.radians(yaw_s_deg)])), q_s)
            est_deg = math.degrees(extract_knee_angle_hinge_aligned(q_td, q_sd, j, j, u, u))
            assert abs(est_deg - knee_true_deg) < 1e-10


def test_05_seel_functional_hinge_axis_calibration_accuracy() -> None:
    rng = np.random.default_rng(7)
    N = 2000
    t = np.arange(N) * 0.002
    # 3D thigh angular velocity + dominant knee flexion around Y
    w_t_seg = np.column_stack([0.4 * np.sin(3 * t), 1.5 * np.cos(4 * t), 0.5 * np.sin(2 * t)])
    k_dot = 2.8 * np.sin(5 * t + 0.4)
    w_s_seg = w_t_seg + np.column_stack([np.zeros(N), k_dot, np.zeros(N)])

    # Unknown ~8.5 deg mounting misalignment on both thigh & shank sensors
    R_mt = euler_zyx_to_rotmat(math.radians(7.0), math.radians(5.0), math.radians(8.5))
    R_ms = euler_zyx_to_rotmat(math.radians(-6.5), math.radians(-5.5), math.radians(-8.0))
    j_t_true = R_mt.T @ np.array([0.0, 1.0, 0.0])
    j_s_true = R_ms.T @ np.array([0.0, 1.0, 0.0])

    w_t_imu = (R_mt.T @ w_t_seg.T).T + rng.normal(0.0, 0.002, size=(N, 3))
    w_s_imu = (R_ms.T @ w_s_seg.T).T + rng.normal(0.0, 0.002, size=(N, 3))

    j_t_est, j_s_est = identify_hinge_axes_seel(w_t_imu, w_s_imu)
    err_t_deg = math.degrees(math.acos(min(1.0, abs(float(np.dot(j_t_est, j_t_true))))))
    err_s_deg = math.degrees(math.acos(min(1.0, abs(float(np.dot(j_s_est, j_s_true))))))
    assert err_t_deg < 0.5, f"Thigh hinge axis error too large: {err_t_deg:.3f} deg"
    assert err_s_deg < 0.5, f"Shank hinge axis error too large: {err_s_deg:.3f} deg"


def test_06_static_esekf_gyro_bias_convergence() -> None:
    ekf = ErrorStateEKF6Axis()
    g0 = np.array([0.0, 0.0, GRAVITY_MPS2])
    ekf.reset(acc_init=g0)
    b_true_dps = np.array([+2.0, -1.9, +1.5])
    b_true_rad = np.radians(b_true_dps)

    for _ in range(4000):  # 8 s quiet standing
        ekf.update(b_true_rad, g0, 0.002)

    b_est_dps = np.degrees(ekf.gyro_bias)
    assert abs(b_est_dps[0] - b_true_dps[0]) < 0.05
    assert abs(b_est_dps[1] - b_true_dps[1]) < 0.05
    assert tilt_error_deg(ekf.q, np.array([1.0, 0.0, 0.0, 0.0])) < 0.05


def test_07_dynamic_esekf_3axis_bias_observability() -> None:
    """Prove that under dynamic pitch/roll motion, all 3 gyro bias axes (including Z!) converge."""
    ds = generate_scenario_data("S1_nominal_gait_squat")
    # Pure gravity stream with true 3-axis gyro bias [-1.9, +2.1, -1.6] deg/s
    acc_pure_g = np.array([quat_to_rotmat(ds.q_shank_true[k]).T @ np.array([0.0, 0.0, GRAVITY_MPS2]) for k in range(15000)])
    cfg = ESEKFConfig(sigma_acc_g=0.25, norm_deadzone_g=5.0, norm_hard_g=5.0, env_hard_g=5.0)
    ekf = ErrorStateEKF6Axis(cfg)
    ekf.reset(acc_init=acc_pure_g[0])
    for k in range(15000):  # 30 s
        ekf.update(ds.gyro_s[k], acc_pure_g[k], ds.dt_true)

    b_err_3d = float(np.linalg.norm(np.degrees(ekf.gyro_bias) - ds.bias_shank_true_dps))
    assert b_err_3d < 0.15, f"3-axis bias failed to converge under dynamic motion: {b_err_3d:.3f} deg/s"


def test_08_esekf_covariance_spd_invariance() -> None:
    rng = np.random.default_rng(123)
    ekf = ErrorStateEKF6Axis()
    g0 = np.array([0.0, 0.0, GRAVITY_MPS2])
    ekf.reset(acc_init=g0)

    for k in range(2000):
        gyro = np.array([0.2, 1.5 * math.sin(k * 0.01), -0.1])
        acc = g0 + rng.normal(0.0, 0.3, size=3)
        if 500 <= k < 540:
            acc = acc + np.array([-30.0, 5.0, 28.0])  # ~4 g shock
        ekf.update(gyro, acc, 0.002)
        if k % 200 == 0:
            np.testing.assert_allclose(ekf.P, ekf.P.T, atol=1e-12)
            eigvals = np.linalg.eigvalsh(ekf.P)
            assert float(np.min(eigvals)) > 0.0, f"Non-SPD covariance at step {k}: {eigvals}"


def test_09_esekf_adaptive_shock_gating_rejects_4g_impact() -> None:
    ekf = ErrorStateEKF6Axis()
    mad = Madgwick6Axis(beta=0.08)
    g0 = np.array([0.0, 0.0, GRAVITY_MPS2])
    ekf.reset(acc_init=g0)
    mad.reset(acc_init=g0)

    q_true = np.array([1.0, 0.0, 0.0, 0.0])
    # Warm up quiet stance 2 s
    for _ in range(1000):
        ekf.update(np.zeros(3), g0, 0.002)
        mad.update(np.zeros(3), g0, 0.002)

    # Inject 60 ms lateral+vertical 4 g heel-strike shock while stationary
    shock = np.array([-30.0, 0.0, 28.0])
    gated_hits = 0
    for _ in range(30):
        ekf.update(np.zeros(3), g0 + shock, 0.002)
        mad.update(np.zeros(3), g0 + shock, 0.002)
        gated_hits += int(ekf.last_gated)

    err_ekf = tilt_error_deg(ekf.q, q_true)
    err_mad = tilt_error_deg(mad.q, q_true)
    assert gated_hits == 30, f"Expected all 30 shock samples hard-gated, got {gated_hits}"
    assert err_ekf < 0.05, f"ES-EKF leaked shock into tilt: {err_ekf:.4f} deg"
    assert err_mad > 0.35 and err_ekf < err_mad * 0.1


def test_10_6axis_zero_magnetic_corruption_vs_9axis_collapse() -> None:
    ds1 = generate_scenario_data("S1_nominal_gait_squat")
    ds2 = generate_scenario_data("S2_indoor_ferromagnetic")
    # Slice [0..14000] (28 s) covering Anomaly 1 [12..26 s]
    N = 14000
    for cls, kw in [
        (Complementary6Axis, {"tau": 0.25}),
        (Madgwick6Axis, {"beta": 0.08}),
        (Mahony6Axis, {"kp": 1.2, "ki": 0.36}),
        (ErrorStateEKF6Axis, {}),
    ]:
        r1 = DualIMUKneeEstimator(cls, kw).run_sequence(
            ds1.gyro_t[:N], ds1.acc_t[:N], ds1.gyro_s[:N], ds1.acc_s[:N], ds1.dt_true, ds1.mag_t[:N], ds1.mag_s[:N]
        )
        r2 = DualIMUKneeEstimator(cls, kw).run_sequence(
            ds2.gyro_t[:N], ds2.acc_t[:N], ds2.gyro_s[:N], ds2.acc_s[:N], ds2.dt_true, ds2.mag_t[:N], ds2.mag_s[:N]
        )
        max_delta = float(np.max(np.abs(r2.knee_angle_deg - r1.knee_angle_deg)))
        assert max_delta == 0.0, f"6-axis {cls.name} was affected by magnetic anomaly: {max_delta}"

    # Verify 9-axis MARG suffers large magnetic divergence
    r1_m9 = DualIMUKneeEstimator(Madgwick9Axis, {"beta": 0.08}).run_sequence(
        ds1.gyro_t[:N], ds1.acc_t[:N], ds1.gyro_s[:N], ds1.acc_s[:N], ds1.dt_true, ds1.mag_t[:N], ds1.mag_s[:N]
    )
    r2_m9 = DualIMUKneeEstimator(Madgwick9Axis, {"beta": 0.08}).run_sequence(
        ds2.gyro_t[:N], ds2.acc_t[:N], ds2.gyro_s[:N], ds2.acc_s[:N], ds2.dt_true, ds2.mag_t[:N], ds2.mag_s[:N]
    )
    m9_delta = float(np.max(np.abs(r2_m9.knee_angle_deg - r1_m9.knee_angle_deg)))
    assert m9_delta > 15.0, f"Expected severe 9-axis ferromagnetic corruption, got {m9_delta:.2f} deg"


def test_11_mahony_online_bias_convergence() -> None:
    mah = Mahony6Axis(kp=1.2, ki=0.36)
    g0 = np.array([0.0, 0.0, GRAVITY_MPS2])
    mah.reset(acc_init=g0)
    b_true_dps = np.array([2.0, -2.0, 0.0])
    for _ in range(5000):  # 10 s
        mah.update(np.radians(b_true_dps), g0, 0.002)
    b_est_dps = np.degrees(mah.gyro_bias)
    assert float(np.linalg.norm(b_est_dps[:2] - b_true_dps[:2])) < 0.15


def test_12_madgwick9axis_tracks_clean_geomagnetic_heading() -> None:
    dip = math.radians(35.0)
    m_w = 45.0 * np.array([math.cos(dip), 0.0, -math.sin(dip)])
    g_w = np.array([0.0, 0.0, GRAVITY_MPS2])
    R_true = euler_zyx_to_rotmat(math.radians(12.0), math.radians(-18.0), math.radians(55.0))
    q_true = rotmat_to_quat(R_true)
    acc_b = R_true.T @ g_w
    mag_b = R_true.T @ m_w

    m9 = Madgwick9Axis(beta=0.2)
    m9.reset()  # Start from identity (55 deg yaw + tilt error)
    for _ in range(4000):
        m9.update(np.zeros(3), acc_b, 0.002, mag=mag_b)
    assert geodesic_angle_deg(m9.q, q_true) < 1.0


def test_13_benchmark_results_json_complete_and_esekf_best() -> None:
    json_path = RESULTS_DIR / "fusion_benchmark_results.json"
    assert json_path.exists(), "Run `python3 -m src.run_fusion_benchmark` first"
    data = json.loads(json_path.read_text(encoding="utf-8"))

    assert len(data["scenarios"]) == 5
    for sid, sc in data["scenarios"].items():
        ests = sc["estimators"]
        assert len(ests) == 5
        ekf_rmse = ests["ErrorStateEKF6Axis"]["knee_rmse_deg"]
        for other_name, m in ests.items():
            if other_name != "ErrorStateEKF6Axis":
                assert ekf_rmse <= m["knee_rmse_deg"], (
                    f"ES-EKF ({ekf_rmse}) should beat {other_name} ({m['knee_rmse_deg']}) on {sid}"
                )

    assert data["magnetic_corruption_delta_deg"]["ErrorStateEKF6Axis"] == 0.0
    assert data["magnetic_corruption_delta_deg"]["Madgwick9Axis"] > 20.0


def test_14_clock_drift_4p17pct_ablation_verified() -> None:
    data = json.loads((RESULTS_DIR / "fusion_benchmark_results.json").read_text(encoding="utf-8"))
    ab = data["clock_drift_ablation"]["ErrorStateEKF6Axis"]
    assert ab["uncalibrated_plus_4p17pct_rmse_deg"] > ab["calibrated_dt_rmse_deg"]
    assert ab["rmse_degradation_pct"] > 25.0


def test_15_arm_m4f_footprint_zero_heap_verified() -> None:
    fp_path = RESULTS_DIR / "arm_m4f_esekf_footprint.txt"
    assert fp_path.exists(), "Run ARM Cortex-M4F cross-compile audit first"
    text = fp_path.read_text(encoding="utf-8")
    assert "AUDIT STATUS                      : PASS (0 heap, 0 exceptions, 0 RTTI)" in text
    assert "Forbidden matches in esekf_unit.o : 0" in text
    assert "Forbidden matches in esekf_m4f.elf: 0" in text


def test_16_cpp17_host_asan_parity_under_0p05_deg() -> None:
    assert CPP_HOST_BIN.exists(), "Compile cpp_esekf host ASan/UBSan binary first"
    assert PARITY_S1.exists() and PARITY_S3.exists(), "Export parity vectors first"
    proc = subprocess.run(
        [str(CPP_HOST_BIN), str(PARITY_S1), str(PARITY_S3)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"C++17 host test failed:\n{proc.stdout}\n{proc.stderr}"
    assert "ALL HOST C++17 CHECKS PASSED" in proc.stdout
