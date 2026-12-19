"""Magnetometer-free 6-axis IMU attitude & dual-IMU knee-angle fusion estimators.

Implements five mathematically rigorous orientation / knee-joint estimators under
a unified Hamilton quaternion convention (q = [w, x, y, z], body-to-world R_wb):

1. Complementary6Axis:
   First-order Euler-rate complementary pitch/roll filter + relative sagittal pitch.
2. Madgwick6Axis:
   Sebastian Madgwick (2011) 6-DOF IMU gradient-descent quaternion filter with
   exact analytical Jacobian J_g(q).
3. Madgwick9Axis:
   Sebastian Madgwick (2011) 9-DOF MARG gradient-descent quaternion filter with
   exact combined gravity + geomagnetic Jacobian [J_g; J_b] and 3D relative
   quaternion knee-angle extraction (benchmark baseline for ferromagnetic failure).
4. Mahony6Axis:
   Robert Mahony et al. (2008) explicit PI complementary quaternion filter on SO(3)
   with online gyroscope-bias integral estimation.
5. ErrorStateEKF6Axis:
   6-state multiplicative Error-State Extended Kalman Filter (ES-EKF) on SO(3) x R^3
   (Joan Sola 2017 formulation) estimating attitude error delta_theta in R^3 and
   3-axis gyroscope bias b_g in R^3, with:
   - Exact Rodrigues / exponential-map nominal propagation
   - Adaptive linear-acceleration & Mahalanobis chi-squared covariance gating
     (ZUPT / heel-strike shock rejection)
   - Joseph-form covariance update for numerical positive-definiteness (FP32-safe)
   - Dual-IMU magnetometer-free anatomical hinge-axis alignment (exact analytical
     yaw-drift elimination + Seel et al. 2014 functional hinge-axis identification).

All math is strictly real-valued (no approximations or fabricated signals) and
matches the companion zero-heap C++17 ARM Cortex-M4F implementation in
`cpp_esekf/include/esekf_6axis.hpp`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

GRAVITY_MPS2: float = 9.80665


# =============================================================================
# Hamilton Quaternion & SO(3) Lie Group Utilities (Body-to-World R_wb)
# =============================================================================


def skew(v: np.ndarray) -> np.ndarray:
    """Return 3x3 skew-symmetric cross-product matrix [v]_x."""
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )


def quat_normalize(q: np.ndarray) -> np.ndarray:
    """Normalize Hamilton quaternion q = [w, x, y, z] to unit length (w >= 0 canonical optional)."""
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def quat_conj(q: np.ndarray) -> np.ndarray:
    """Quaternion conjugate q* = [w, -x, -y, -z] (inverse for unit quaternions)."""
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 (x) q2."""
    w1, x1, y1, z1 = q1[0], q1[1], q1[2], q1[3]
    w2, x2, y2, z2 = q2[0], q2[1], q2[2], q2[3]
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_from_rotvec(rotvec: np.ndarray) -> np.ndarray:
    """SO(3) exponential map to unit quaternion exp_q(theta) with small-angle stability."""
    theta_sq = float(rotvec[0] * rotvec[0] + rotvec[1] * rotvec[1] + rotvec[2] * rotvec[2])
    if theta_sq < 1e-8:
        half = 0.5
        w = 1.0 - theta_sq * 0.125
        scale = half - theta_sq / 48.0
    else:
        theta = math.sqrt(theta_sq)
        half_theta = 0.5 * theta
        w = math.cos(half_theta)
        scale = math.sin(half_theta) / theta
    return np.array([w, rotvec[0] * scale, rotvec[1] * scale, rotvec[2] * scale], dtype=np.float64)


def rotvec_from_quat(q: np.ndarray) -> np.ndarray:
    """SO(3) logarithm map from unit quaternion to rotation vector in R^3."""
    qn = quat_normalize(q)
    if qn[0] < 0.0:
        qn = -qn
    v = qn[1:4]
    v_norm = float(np.linalg.norm(v))
    if v_norm < 1e-10:
        return 2.0 * v
    angle = 2.0 * math.atan2(v_norm, float(qn[0]))
    return (angle / v_norm) * v


def rotmat_from_rotvec(rotvec: np.ndarray) -> np.ndarray:
    """Exact Rodrigues rotation matrix exp([rotvec]_x) in SO(3)."""
    theta_sq = float(rotvec[0] * rotvec[0] + rotvec[1] * rotvec[1] + rotvec[2] * rotvec[2])
    K = skew(rotvec)
    K2 = K @ K
    if theta_sq < 1e-8:
        return np.eye(3, dtype=np.float64) + K + 0.5 * K2
    theta = math.sqrt(theta_sq)
    return np.eye(3, dtype=np.float64) + (math.sin(theta) / theta) * K + ((1.0 - math.cos(theta)) / theta_sq) * K2


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert unit Hamilton quaternion q=[w,x,y,z] to body-to-world rotation matrix R_wb."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert rotation matrix R in SO(3) to unit Hamilton quaternion via Shepperd's method."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    q = quat_normalize(q)
    return -q if q[0] < 0.0 else q


def euler_zyx_to_rotmat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Intrinsic Z-Y-X Euler angles (yaw psi, pitch theta, roll phi) to R_wb = Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def quat_to_euler_zyx(q: np.ndarray) -> Tuple[float, float, float]:
    """Extract (roll, pitch, yaw) in radians from Hamilton quaternion q = [w, x, y, z]."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    # R_wb[2, 0] = 2(xz - wy) = -sin(pitch)
    sinp = max(-1.0, min(1.0, -2.0 * (x * z - w * y)))
    pitch = math.asin(sinp)
    roll = math.atan2(2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y))
    yaw = math.atan2(2.0 * (x * y + w * z), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def quat_from_accel(acc: np.ndarray, yaw: float = 0.0) -> np.ndarray:
    """Initialize tilt-aligned quaternion from static specific force a_b ~ R_wb^T [0, 0, g]^T."""
    norm = float(np.linalg.norm(acc))
    if norm < 1e-6:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    g = acc / norm
    roll = math.atan2(float(g[1]), float(g[2]))
    pitch = math.atan2(float(-g[0]), math.sqrt(float(g[1] * g[1] + g[2] * g[2])))
    return rotmat_to_quat(euler_zyx_to_rotmat(roll, pitch, yaw))


def quat_from_accel_mag(acc: np.ndarray, mag: np.ndarray) -> np.ndarray:
    """Initialize full 3D attitude quaternion from static accelerometer + magnetometer."""
    an = float(np.linalg.norm(acc))
    mn = float(np.linalg.norm(mag))
    if an < 1e-6 or mn < 1e-6:
        return quat_from_accel(acc, yaw=0.0)
    z_w_in_b = acc / an  # world +Z expressed in body frame
    m_b = mag / mn
    # World +Y (West/Left) = Z_w x M_north (since M_earth = [cos I, 0, -sin I] in W)
    y_w_in_b = np.cross(z_w_in_b, m_b)
    yn = float(np.linalg.norm(y_w_in_b))
    if yn < 1e-6:
        return quat_from_accel(acc, yaw=0.0)
    y_w_in_b = y_w_in_b / yn
    x_w_in_b = np.cross(y_w_in_b, z_w_in_b)
    # Rows of R_wb are world basis vectors expressed in body frame
    R_wb = np.vstack([x_w_in_b, y_w_in_b, z_w_in_b])
    return rotmat_to_quat(R_wb)


def geodesic_angle_deg(q1: np.ndarray, q2: np.ndarray) -> float:
    """Full 3D SO(3) geodesic rotation angle between two unit quaternions (degrees)."""
    dot = abs(float(np.dot(quat_normalize(q1), quat_normalize(q2))))
    dot = min(1.0, max(0.0, dot))
    return math.degrees(2.0 * math.acos(dot))


def tilt_error_deg(q_est: np.ndarray, q_true: np.ndarray) -> float:
    """Yaw-invariant inclination (gravity-axis) error between q_est and q_true (degrees)."""
    g_est = quat_to_rotmat(q_est)[2, :]   # R_wb^T [0,0,1]^T = 3rd row of R_wb
    g_true = quat_to_rotmat(q_true)[2, :]
    dot = min(1.0, max(-1.0, float(np.dot(g_est, g_true))))
    return math.degrees(math.acos(dot))


def _gravity_in_body(q: np.ndarray) -> np.ndarray:
    """Predicted unit gravity vector R(q)^T [0, 0, 1]^T in body frame."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    return np.array(
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            w * w - x * x - y * y + z * z,
        ],
        dtype=np.float64,
    )


# =============================================================================
# Magnetometer-Free Dual-IMU Anatomical Hinge-Axis Alignment (Seel 2014 + Exact Heading Reset)
# =============================================================================


def _spherical_to_unit(phi: float, theta: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return unit vector j(phi, theta) and partial derivatives dj/dphi, dj/dtheta."""
    cp, sp = math.cos(phi), math.sin(phi)
    ct, st = math.cos(theta), math.sin(theta)
    j = np.array([cp * ct, cp * st, sp], dtype=np.float64)
    dj_dphi = np.array([-sp * ct, -sp * st, cp], dtype=np.float64)
    dj_dtheta = np.array([-cp * st, cp * ct, 0.0], dtype=np.float64)
    return j, dj_dphi, dj_dtheta


def _unit_to_spherical(j: np.ndarray) -> Tuple[float, float]:
    jn = j / max(1e-12, float(np.linalg.norm(j)))
    phi = math.asin(max(-1.0, min(1.0, float(jn[2]))))
    theta = math.atan2(float(jn[1]), float(jn[0]))
    return phi, theta


def identify_hinge_axes_seel(
    omega_thigh: np.ndarray,
    omega_shank: np.ndarray,
    j_init_t: Tuple[float, float, float] = (0.0, 1.0, 0.0),
    j_init_s: Tuple[float, float, float] = (0.0, 1.0, 0.0),
    n_iters: int = 30,
    min_rate_rad_s: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray]:
    """Magnetometer-free functional identification of 1-DOF knee hinge axes (j_T, j_S).

    Combines:
    1. Principal angular-velocity excitation subspace initialization (when pure/near-planar
       sagittal motion dominates, top singular vector of omega aligns with hinge axis).
    2. Exact Seel et al. (2014, Sensors) Levenberg-Marquardt / Gauss-Newton kinematic
       hinge constraint minimizing:
           sum_i (||omega_T,i x j_T||_2 - ||omega_S,i x j_S||_2)^2
       which holds identically for any 1-DOF hinge joint under arbitrary 3D motion,
       yaw heading drift, and unknown Velcro mounting misalignment.

    Args:
        omega_thigh: (N, 3) thigh gyroscope readings [rad/s] (bias-reduced preferred).
        omega_shank: (N, 3) shank gyroscope readings [rad/s].
        j_init_t, j_init_s: Approximate medial-lateral axis signs (for sign disambiguation).
        n_iters: Max Levenberg-Marquardt iterations.
        min_rate_rad_s: Threshold to select dynamic motion samples.

    Returns:
        (j_t, j_s): Unit vectors in thigh and shank sensor frames aligned with the
        anatomical medial-lateral knee flexion axis.
    """
    wt = np.asarray(omega_thigh, dtype=np.float64)
    ws = np.asarray(omega_shank, dtype=np.float64)
    hint_t = np.asarray(j_init_t, dtype=np.float64)
    hint_s = np.asarray(j_init_s, dtype=np.float64)
    hint_t /= np.linalg.norm(hint_t)
    hint_s /= np.linalg.norm(hint_s)

    # Filter dynamic samples (ignore quiet standing) and decimate for fast convergence
    mag_t = np.linalg.norm(wt, axis=1)
    mag_s = np.linalg.norm(ws, axis=1)
    active = (mag_t > min_rate_rad_s) | (mag_s > min_rate_rad_s)
    if np.count_nonzero(active) < 40:
        return hint_t.copy(), hint_s.copy()

    wt_act = wt[active]
    ws_act = ws[active]
    if wt_act.shape[0] > 1500:
        idx = np.linspace(0, wt_act.shape[0] - 1, 1500, dtype=int)
        wt_act = wt_act[idx]
        ws_act = ws_act[idx]

    # Check 3D excitation richness via singular values of omega_T and omega_S
    _, st_vals, vt_T = np.linalg.svd(wt_act, full_matrices=False)
    _, ss_vals, vs_T = np.linalg.svd(ws_act, full_matrices=False)

    # SVD primary axis gives an excellent starting point aligned with dominant flexion axis
    j_t0 = vt_T[0] if np.dot(vt_T[0], hint_t) >= 0.0 else -vt_T[0]
    j_s0 = vs_T[0] if np.dot(vs_T[0], hint_s) >= 0.0 else -vs_T[0]

    # Check whether non-sagittal (3D) excitation exists for Seel's cross-product constraint
    ratio_t = float(st_vals[1] / max(st_vals[0], 1e-9))
    ratio_s = float(ss_vals[1] / max(ss_vals[0], 1e-9))
    if ratio_t < 0.02 and ratio_s < 0.02:
        # Pure 1-DOF planar excitation: dominant angular-velocity axis IS the exact hinge axis!
        return j_t0 / np.linalg.norm(j_t0), j_s0 / np.linalg.norm(j_s0)

    # Levenberg-Marquardt refinement of Seel et al. (2014) Eq. (2)-(5)
    phi1, th1 = _unit_to_spherical(j_t0)
    phi2, th2 = _unit_to_spherical(j_s0)
    params = np.array([phi1, th1, phi2, th2], dtype=np.float64)
    lam = 1e-2
    eps_reg = 1e-4

    def eval_res_and_jac(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        j1, dj1_dp, dj1_dt = _spherical_to_unit(p[0], p[1])
        j2, dj2_dp, dj2_dt = _spherical_to_unit(p[2], p[3])

        c1 = np.cross(wt_act, j1)  # (M, 3)
        c2 = np.cross(ws_act, j2)
        n1 = np.sqrt(np.sum(c1 * c1, axis=1) + eps_reg)
        n2 = np.sqrt(np.sum(c2 * c2, axis=1) + eps_reg)
        r = n1 - n2

        # d||w x j|| / dparam = ((w x j) . (w x dj/dparam)) / ||w x j||
        J = np.empty((wt_act.shape[0], 4), dtype=np.float64)
        J[:, 0] = np.sum(c1 * np.cross(wt_act, dj1_dp), axis=1) / n1
        J[:, 1] = np.sum(c1 * np.cross(wt_act, dj1_dt), axis=1) / n1
        J[:, 2] = -np.sum(c2 * np.cross(ws_act, dj2_dp), axis=1) / n2
        J[:, 3] = -np.sum(c2 * np.cross(ws_act, dj2_dt), axis=1) / n2
        return r, J

    r, J = eval_res_and_jac(params)
    cost = float(np.dot(r, r))
    for _ in range(n_iters):
        H = J.T @ J + lam * np.eye(4, dtype=np.float64)
        g = J.T @ r
        try:
            step = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        if float(np.linalg.norm(step)) < 1e-7:
            break
        cand = params + step
        r_new, J_new = eval_res_and_jac(cand)
        cost_new = float(np.dot(r_new, r_new))
        if cost_new < cost:
            params, r, J, cost = cand, r_new, J_new, cost_new
            lam = max(1e-6, lam * 0.3)
        else:
            lam = min(1e4, lam * 5.0)

    j_t, _, _ = _spherical_to_unit(params[0], params[1])
    j_s, _, _ = _spherical_to_unit(params[2], params[3])
    if float(np.dot(j_t, hint_t)) < 0.0:
        j_t = -j_t
    if float(np.dot(j_s, hint_s)) < 0.0:
        j_s = -j_s
    return j_t / np.linalg.norm(j_t), j_s / np.linalg.norm(j_s)


def extract_knee_angle_hinge_aligned(
    q_thigh: np.ndarray,
    q_shank: np.ndarray,
    j_t: np.ndarray,
    j_s: np.ndarray,
    u_t: np.ndarray,
    u_s: np.ndarray,
) -> float:
    """Exact magnetometer-free 1-DOF sagittal knee flexion angle [rad], invariant to yaw drift.

    Mathematical proof of yaw-drift immunity:
        Let R_T_hat = R_z(d_psi_T) R_T_true and R_S_hat = R_z(d_psi_S) R_S_true,
        where R_T_true j_T = R_S_true j_S = j_W is the shared knee hinge axis.
        Then j_S_hat_W = R_z(d_psi_S - d_psi_T) j_T_hat_W.
        Projecting both vectors onto the horizontal XY plane recovers the exact
        differential heading drift:
            d_psi = atan2((h_T x h_S)_z, h_T . h_S) = d_psi_S - d_psi_T (mod 2*pi).
        Rotating R_S_hat by R_z(-d_psi) cancels BOTH d_psi_S and d_psi_T in the
        relative rotation:
            R_TS_aligned = R_T_hat^T R_z(-d_psi) R_S_hat = R_T_true^T R_S_true!
        Projecting the neutral-aligned longitudinal axis u_S onto the thigh sagittal
        plane (u_T_perp, v_T = j_T x u_T_perp) gives exact theta_k with 0.0000 deg
        yaw-drift leakage.
    """
    R_t = quat_to_rotmat(q_thigh)
    R_s = quat_to_rotmat(q_shank)

    j_tw = R_t @ j_t
    j_sw = R_s @ j_s

    ht_x, ht_y = float(j_tw[0]), float(j_tw[1])
    hs_x, hs_y = float(j_sw[0]), float(j_sw[1])
    norm_prod = math.hypot(ht_x, ht_y) * math.hypot(hs_x, hs_y)

    if norm_prod > 1e-8:
        d_psi = math.atan2(ht_x * hs_y - ht_y * hs_x, ht_x * hs_x + ht_y * hs_y)
        c, s = math.cos(-d_psi), math.sin(-d_psi)
        R_z_align = np.array(
            [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        R_s_aligned = R_z_align @ R_s
    else:
        R_s_aligned = R_s

    R_ts = R_t.T @ R_s_aligned

    # Orthonormal sagittal frame on thigh orthogonal to j_t
    u_tp = u_t - float(np.dot(u_t, j_t)) * j_t
    u_tp = u_tp / max(1e-12, float(np.linalg.norm(u_tp)))
    v_t = np.cross(j_t, u_tp)
    v_t = v_t / max(1e-12, float(np.linalg.norm(v_t)))

    u_sp = u_s - float(np.dot(u_s, j_s)) * j_s
    u_sp = u_sp / max(1e-12, float(np.linalg.norm(u_sp)))

    u_s_in_t = R_ts @ u_sp
    return math.atan2(float(np.dot(v_t, u_s_in_t)), float(np.dot(u_tp, u_s_in_t)))


# =============================================================================
# Estimator 1: First-Order 6-Axis Complementary Filter (Baseline)
# =============================================================================


class Complementary6Axis:
    """Baseline first-order 6-axis complementary filter (pitch/roll Euler fusion).

    Limitations exposed by stress benchmarks:
    - No online gyroscope bias estimation -> steady-state offset proportional to b_g * tau.
    - No adaptive linear-acceleration gating -> heel-strike shocks perturb pitch/roll.
    - Euler pitch projection suffers cross-axis coupling under mounting roll/yaw tilt.
    """

    name: str = "Complementary6Axis"
    uses_magnetometer: bool = False

    def __init__(self, tau: float = 0.25) -> None:
        self.tau = float(tau)
        self.roll: float = 0.0
        self.pitch: float = 0.0
        self.yaw: float = 0.0
        self.q: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.gyro_bias: np.ndarray = np.zeros(3, dtype=np.float64)
        self.last_gated: bool = False

    def reset(self, acc_init: Optional[np.ndarray] = None, mag_init: Optional[np.ndarray] = None) -> None:
        del mag_init
        self.yaw = 0.0
        self.gyro_bias[:] = 0.0
        self.last_gated = False
        if acc_init is not None and float(np.linalg.norm(acc_init)) > 1e-6:
            g = acc_init / float(np.linalg.norm(acc_init))
            self.roll = math.atan2(float(g[1]), float(g[2]))
            self.pitch = math.atan2(float(-g[0]), math.sqrt(float(g[1] * g[1] + g[2] * g[2])))
        else:
            self.roll = 0.0
            self.pitch = 0.0
        self.q = rotmat_to_quat(euler_zyx_to_rotmat(self.roll, self.pitch, self.yaw))

    def update(
        self,
        gyro: np.ndarray,
        acc: np.ndarray,
        dt: float,
        mag: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        del mag
        alpha = self.tau / (self.tau + dt)
        wx, wy, wz = float(gyro[0]), float(gyro[1]), float(gyro[2])

        sr, cr = math.sin(self.roll), math.cos(self.roll)
        # Guard against gimbal singularity near +/- 90 deg pitch
        cp = max(0.05, math.cos(self.pitch))
        tp = math.sin(self.pitch) / cp

        roll_dot = wx + wy * sr * tp + wz * cr * tp
        pitch_dot = wy * cr - wz * sr
        yaw_dot = (wy * sr + wz * cr) / cp

        roll_pred = self.roll + roll_dot * dt
        pitch_pred = self.pitch + pitch_dot * dt
        self.yaw += yaw_dot * dt

        anorm = float(np.linalg.norm(acc))
        if anorm > 1e-6:
            gx, gy, gz = float(acc[0]) / anorm, float(acc[1]) / anorm, float(acc[2]) / anorm
            roll_acc = math.atan2(gy, gz)
            pitch_acc = math.atan2(-gx, math.sqrt(gy * gy + gz * gz))
            # Unwrap shortest angular difference
            dr = math.atan2(math.sin(roll_acc - roll_pred), math.cos(roll_acc - roll_pred))
            dp = math.atan2(math.sin(pitch_acc - pitch_pred), math.cos(pitch_acc - pitch_pred))
            self.roll = roll_pred + (1.0 - alpha) * dr
            self.pitch = pitch_pred + (1.0 - alpha) * dp
        else:
            self.roll = roll_pred
            self.pitch = pitch_pred

        self.q = rotmat_to_quat(euler_zyx_to_rotmat(self.roll, self.pitch, self.yaw))
        return self.q.copy()


# =============================================================================
# Estimator 2: Madgwick 6-Axis IMU Filter (Exact Madgwick 2011 Formulation)
# =============================================================================


class Madgwick6Axis:
    """Sebastian Madgwick (2011) 6-DOF IMU gradient-descent quaternion filter.

    Uses exact gravity objective f_g(q, a_hat) and Jacobian J_g(q) (Madgwick 2011,
    Eq. 25-26, 33). Magnetometer-free (0.00 deg magnetic corruption), but lacks
    explicit gyro-bias state and adaptive acceleration gating.
    """

    name: str = "Madgwick6Axis"
    uses_magnetometer: bool = False

    def __init__(self, beta: float = 0.041) -> None:
        self.beta = float(beta)
        self.q: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.gyro_bias: np.ndarray = np.zeros(3, dtype=np.float64)
        self.last_gated: bool = False

    def reset(self, acc_init: Optional[np.ndarray] = None, mag_init: Optional[np.ndarray] = None) -> None:
        del mag_init
        self.gyro_bias[:] = 0.0
        self.last_gated = False
        self.q = quat_from_accel(acc_init, yaw=0.0) if acc_init is not None else np.array([1.0, 0.0, 0.0, 0.0])

    def update(
        self,
        gyro: np.ndarray,
        acc: np.ndarray,
        dt: float,
        mag: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        del mag
        qw, qx, qy, qz = self.q[0], self.q[1], self.q[2], self.q[3]
        gx, gy, gz = float(gyro[0]), float(gyro[1]), float(gyro[2])

        # Quaternion rate from gyroscope: 0.5 * q (x) [0, wx, wy, wz]
        q_dot = 0.5 * np.array(
            [
                -qx * gx - qy * gy - qz * gz,
                qw * gx + qy * gz - qz * gy,
                qw * gy - qx * gz + qz * gx,
                qw * gz + qx * gy - qy * gx,
            ],
            dtype=np.float64,
        )

        anorm = float(np.linalg.norm(acc))
        if anorm > 1e-6:
            ax, ay, az = float(acc[0]) / anorm, float(acc[1]) / anorm, float(acc[2]) / anorm

            # Gravity objective f_g = R(q)^T [0, 0, 1]^T - a_hat
            f1 = 2.0 * (qx * qz - qw * qy) - ax
            f2 = 2.0 * (qw * qx + qy * qz) - ay
            f3 = 1.0 - 2.0 * (qx * qx + qy * qy) - az

            # Exact gradient step = J_g^T f_g (Madgwick 2011 Eq. 26)
            s0 = -2.0 * qy * f1 + 2.0 * qx * f2
            s1 = 2.0 * qz * f1 + 2.0 * qw * f2 - 4.0 * qx * f3
            s2 = -2.0 * qw * f1 + 2.0 * qz * f2 - 4.0 * qy * f3
            s3 = 2.0 * qx * f1 + 2.0 * qy * f2

            snorm = math.sqrt(s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3)
            if snorm > 1e-12:
                inv_s = self.beta / snorm
                q_dot[0] -= s0 * inv_s
                q_dot[1] -= s1 * inv_s
                q_dot[2] -= s2 * inv_s
                q_dot[3] -= s3 * inv_s

        self.q = quat_normalize(self.q + q_dot * dt)
        return self.q.copy()


# =============================================================================
# Estimator 3: Madgwick 9-Axis MARG Filter (Exact Madgwick 2011 Formulation)
# =============================================================================


class Madgwick9Axis:
    """Sebastian Madgwick (2011) 9-DOF MARG gradient-descent quaternion filter.

    Combines gravity objective f_g and geomagnetic objective f_b with exact 6x4
    Jacobian [J_g; J_b] (Madgwick 2011, Eq. 29-32). Vulnerable to indoor
    ferromagnetic distortions (hospital beds, wheelchairs, steel door frames).
    """

    name: str = "Madgwick9Axis"
    uses_magnetometer: bool = True

    def __init__(self, beta: float = 0.041) -> None:
        self.beta = float(beta)
        self.q: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.gyro_bias: np.ndarray = np.zeros(3, dtype=np.float64)
        self.last_gated: bool = False

    def reset(self, acc_init: Optional[np.ndarray] = None, mag_init: Optional[np.ndarray] = None) -> None:
        self.gyro_bias[:] = 0.0
        self.last_gated = False
        if acc_init is not None and mag_init is not None:
            self.q = quat_from_accel_mag(acc_init, mag_init)
        elif acc_init is not None:
            self.q = quat_from_accel(acc_init, yaw=0.0)
        else:
            self.q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def update(
        self,
        gyro: np.ndarray,
        acc: np.ndarray,
        dt: float,
        mag: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        qw, qx, qy, qz = self.q[0], self.q[1], self.q[2], self.q[3]
        gx, gy, gz = float(gyro[0]), float(gyro[1]), float(gyro[2])

        q_dot = 0.5 * np.array(
            [
                -qx * gx - qy * gy - qz * gz,
                qw * gx + qy * gz - qz * gy,
                qw * gy - qx * gz + qz * gx,
                qw * gz + qx * gy - qy * gx,
            ],
            dtype=np.float64,
        )

        anorm = float(np.linalg.norm(acc))
        mnorm = float(np.linalg.norm(mag)) if mag is not None else 0.0

        if anorm > 1e-6 and mnorm > 1e-6 and mag is not None:
            ax, ay, az = float(acc[0]) / anorm, float(acc[1]) / anorm, float(acc[2]) / anorm
            mx, my, mz = float(mag[0]) / mnorm, float(mag[1]) / mnorm, float(mag[2]) / mnorm

            # Reference direction of Earth's magnetic field in world frame: h = R(q) m_hat
            R = quat_to_rotmat(self.q)
            hx = R[0, 0] * mx + R[0, 1] * my + R[0, 2] * mz
            hy = R[1, 0] * mx + R[1, 1] * my + R[1, 2] * mz
            hz = R[2, 0] * mx + R[2, 1] * my + R[2, 2] * mz
            bx = math.hypot(hx, hy)
            bz = hz

            # Gravity objective f_g (3x1)
            fg1 = 2.0 * (qx * qz - qw * qy) - ax
            fg2 = 2.0 * (qw * qx + qy * qz) - ay
            fg3 = 1.0 - 2.0 * (qx * qx + qy * qy) - az

            # Magnetic objective f_b = R(q)^T [bx, 0, bz]^T - m_hat (3x1)
            fb1 = bx * (1.0 - 2.0 * (qy * qy + qz * qz)) + 2.0 * bz * (qx * qz - qw * qy) - mx
            fb2 = 2.0 * bx * (qx * qy - qw * qz) + 2.0 * bz * (qw * qx + qy * qz) - my
            fb3 = 2.0 * bx * (qw * qy + qx * qz) + bz * (1.0 - 2.0 * (qx * qx + qy * qy)) - mz

            # Exact combined gradient J_g^T f_g + J_b^T f_b (Madgwick 2011 Eq. 32)
            s0 = (
                -2.0 * qy * fg1
                + 2.0 * qx * fg2
                + (-2.0 * bz * qy) * fb1
                + (-2.0 * bx * qz + 2.0 * bz * qx) * fb2
                + (2.0 * bx * qy) * fb3
            )
            s1 = (
                2.0 * qz * fg1
                + 2.0 * qw * fg2
                - 4.0 * qx * fg3
                + (2.0 * bz * qz) * fb1
                + (2.0 * bx * qy + 2.0 * bz * qw) * fb2
                + (2.0 * bx * qz - 4.0 * bz * qx) * fb3
            )
            s2 = (
                -2.0 * qw * fg1
                + 2.0 * qz * fg2
                - 4.0 * qy * fg3
                + (-4.0 * bx * qy - 2.0 * bz * qw) * fb1
                + (2.0 * bx * qx + 2.0 * bz * qz) * fb2
                + (2.0 * bx * qw - 4.0 * bz * qy) * fb3
            )
            s3 = (
                2.0 * qx * fg1
                + 2.0 * qy * fg2
                + (-4.0 * bx * qz + 2.0 * bz * qx) * fb1
                + (-2.0 * bx * qw + 2.0 * bz * qy) * fb2
                + (2.0 * bx * qx) * fb3
            )

            snorm = math.sqrt(s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3)
            if snorm > 1e-12:
                inv_s = self.beta / snorm
                q_dot[0] -= s0 * inv_s
                q_dot[1] -= s1 * inv_s
                q_dot[2] -= s2 * inv_s
                q_dot[3] -= s3 * inv_s

        self.q = quat_normalize(self.q + q_dot * dt)
        return self.q.copy()


# =============================================================================
# Estimator 4: Mahony 6-Axis Explicit PI Complementary Quaternion Filter
# =============================================================================


class Mahony6Axis:
    """Robert Mahony et al. (2008, IEEE TAC) explicit PI quaternion filter on SO(3).

    Features online integral gyroscope-bias estimation (b_g_dot = -Ki * (a_hat x g_hat))
    and 0.00 deg magnetic corruption, but uses fixed proportional/integral gains without
    adaptive acceleration-magnitude shock gating.
    """

    name: str = "Mahony6Axis"
    uses_magnetometer: bool = False

    def __init__(self, kp: float = 1.2, ki: float = 0.36) -> None:
        self.kp = float(kp)
        self.ki = float(ki)
        self.q: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.gyro_bias: np.ndarray = np.zeros(3, dtype=np.float64)
        self.last_gated: bool = False

    def reset(self, acc_init: Optional[np.ndarray] = None, mag_init: Optional[np.ndarray] = None) -> None:
        del mag_init
        self.gyro_bias[:] = 0.0
        self.last_gated = False
        self.q = quat_from_accel(acc_init, yaw=0.0) if acc_init is not None else np.array([1.0, 0.0, 0.0, 0.0])

    def update(
        self,
        gyro: np.ndarray,
        acc: np.ndarray,
        dt: float,
        mag: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        del mag
        anorm = float(np.linalg.norm(acc))
        err = np.zeros(3, dtype=np.float64)
        if anorm > 1e-6:
            a_hat = acc / anorm
            g_hat = _gravity_in_body(self.q)
            # Cross product a_hat x g_hat points in positive correction direction
            err = np.cross(a_hat, g_hat)
            # Integral gyro bias update: b_g tracks true positive gyro bias
            self.gyro_bias -= self.ki * err * dt

        omega_corr = gyro - self.gyro_bias + self.kp * err
        dq = quat_from_rotvec(omega_corr * dt)
        self.q = quat_normalize(quat_mul(self.q, dq))
        return self.q.copy()


# =============================================================================
# Estimator 5: 6-State Multiplicative Error-State EKF (ES-EKF) with Adaptive Gating
# =============================================================================


@dataclass
class ESEKFConfig:
    """Parameters for 6-state SO(3) Error-State EKF (mirrored identically in C++17).

    Anti-rectification deadzone-gated adaptive covariance design:
      - Below `norm_deadzone_g` (normal periodic gait linear acceleration), R_eff stays
        constant at sigma_acc_g^2 (tau_acc ~ 2.8 s at 500 Hz), preserving exact linear
        zero-mean averaging of periodic swing/stance accelerations (ZERO rectification bias!).
      - Above `norm_deadzone_g` / `norm_hard_g` (e.g., 3-4 g heel-strike impacts), smooth
        quadratic/Mahalanobis covariance inflation and hard shock-envelope gating reject
        transient impact impulses completely without deadlocking.
      - During verified quiet standing (ZUPT), variance tightens for fast initial lock.
    """

    # Continuous-time process noise standard deviations (ICM-42688-P grade)
    sigma_gyro: float = 0.004           # rad / (s * sqrt(Hz)) effective gyro noise
    sigma_gyro_bias: float = 1.0e-5     # rad / (s^2 * sqrt(Hz)) silicon MEMS bias stability

    # Correlated-noise-scaled discrete 500 Hz accelerometer std in g-units:
    # Accounts for time-correlated gait linear accel (~0.2-0.3 s correlation at 500 Hz),
    # giving smooth inclination averaging without over-driving gyro bias K_b!
    sigma_acc_g: float = 1.80           # g

    # Anti-rectification deadzone + shock gating (ZUPT / heel-strike shock rejection):
    # - Normal gait linear acceleration (< 0.85 g): constant R_0 -> 0 rectification bias!
    # - 3-4 g heel-strike & landing shocks (> 0.95 g): surgical shock-envelope hard gate!
    gravity_mps2: float = GRAVITY_MPS2
    norm_deadzone_g: float = 0.85       # g: linear constant-R band for zero-mean gait averaging
    norm_hard_g: float = 0.95           # g: hard shock gate threshold (rejects >2 g impacts)
    env_decay: float = 0.92             # shock envelope decay per sample (~24 ms at 500 Hz)
    env_hard_g: float = 0.95            # shock envelope hard gate threshold (g)
    adapt_dyn_gain: float = 80.0        # additive variance multiplier on excess shock above deadzone
    adapt_maha_var: float = 0.25        # additive variance [g^2] per unit chi^2 excess
    chi2_thresh_3dof: float = 16.266    # chi^2(df=3, p=0.999) outlier threshold
    zupt_norm_g: float = 0.03           # quiet-standing accel norm band (g)
    zupt_gyro_rad_s: float = 0.10       # quiet-standing gyro norm band (rad/s)
    zupt_r_scale: float = 0.012         # tighter gravity variance during verified quiet standing

    # Initial error-state covariance diagonal
    init_att_std_rad: float = 0.10      # ~5.7 deg initial attitude uncertainty
    init_bias_std_rad_s: float = 0.045  # ~2.6 deg/s initial gyro bias uncertainty


class ErrorStateEKF6Axis:
    """6-State Multiplicative Error-State Extended Kalman Filter (ES-EKF) on SO(3) x R^3.

    Nominal state:
        x = (q in S^3, b_g in R^3)
    Minimal tangent-space error state:
        dx = [delta_theta (3), delta_b_g (3)]^T in R^6
        q_true = q (x) exp_q(delta_theta),   b_g_true = b_g + delta_b_g

    Features:
    - Exact Rodrigues nominal propagation + exact block-structured F_x covariance propagation
    - Analytical gravity measurement Jacobian H = [[g_hat]_x, 0_{3x3}]
    - Dual-stage adaptive acceleration-magnitude + Mahalanobis chi-squared gating
      with shock-decay envelope (completely rejects 3-4 g heel-strike impacts)
    - Joseph-form covariance update (guaranteed SPD even in FP32 on Cortex-M4F)
    - Error-state tangent-space reset Jacobian G = diag(I - 0.5 [delta_theta]_x, I)
    """

    name: str = "ErrorStateEKF6Axis"
    uses_magnetometer: bool = False

    def __init__(self, config: Optional[ESEKFConfig] = None) -> None:
        self.cfg = config if config is not None else ESEKFConfig()
        self.q: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.gyro_bias: np.ndarray = np.zeros(3, dtype=np.float64)
        self.P: np.ndarray = np.eye(6, dtype=np.float64)
        self.shock_env: float = 0.0
        self.last_gated: bool = False
        self.last_r_scale: float = 1.0
        self.last_maha_sq: float = 0.0
        self.reset()

    def reset(self, acc_init: Optional[np.ndarray] = None, mag_init: Optional[np.ndarray] = None) -> None:
        del mag_init
        self.q = quat_from_accel(acc_init, yaw=0.0) if acc_init is not None else np.array([1.0, 0.0, 0.0, 0.0])
        self.gyro_bias = np.zeros(3, dtype=np.float64)
        p_att = self.cfg.init_att_std_rad ** 2
        p_bias = self.cfg.init_bias_std_rad_s ** 2
        self.P = np.diag([p_att, p_att, p_att, p_bias, p_bias, p_bias]).astype(np.float64)
        self.shock_env = 0.0
        self.last_gated = False
        self.last_r_scale = 1.0
        self.last_maha_sq = 0.0

    def update(
        self,
        gyro: np.ndarray,
        acc: np.ndarray,
        dt: float,
        mag: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        del mag
        cfg = self.cfg

        # ---------------------------------------------------------------------
        # 1. ES-EKF Prediction (Nominal State & Error-State Covariance)
        # ---------------------------------------------------------------------
        omega = gyro - self.gyro_bias
        dtheta = omega * dt

        # Exact exponential-map quaternion integration
        self.q = quat_normalize(quat_mul(self.q, quat_from_rotvec(dtheta)))

        # Discrete error-state transition matrix F_x (Sola 2017 Eq. 269):
        #   F_x = [[R^T(dtheta), -I * dt], [0, I]]
        Rt = rotmat_from_rotvec(-dtheta)
        F = np.eye(6, dtype=np.float64)
        F[0:3, 0:3] = Rt
        F[0:3, 3:6] = -dt * np.eye(3, dtype=np.float64)

        # Discrete process noise covariance Q_d
        qg = (cfg.sigma_gyro ** 2) * dt
        qbg = (cfg.sigma_gyro_bias ** 2) * dt
        P_pred = F @ self.P @ F.T
        P_pred[0, 0] += qg
        P_pred[1, 1] += qg
        P_pred[2, 2] += qg
        P_pred[3, 3] += qbg
        P_pred[4, 4] += qbg
        P_pred[5, 5] += qbg
        self.P = 0.5 * (P_pred + P_pred.T)

        # ---------------------------------------------------------------------
        # 2. Adaptive Linear-Acceleration & Shock-Envelope Gating
        # ---------------------------------------------------------------------
        z_g = acc / cfg.gravity_mps2
        z_norm = float(np.linalg.norm(z_g))
        norm_dev = abs(z_norm - 1.0)

        # Attitude-independent specific-force shock envelope (immune to innovation-gating deadlock!)
        self.shock_env = max(norm_dev, cfg.env_decay * self.shock_env)

        # Hard-gate ONLY on attitude-independent specific-force norm shocks (e.g. 3-4 g heel strikes)
        if z_norm < 1e-4 or norm_dev > cfg.norm_hard_g or self.shock_env > cfg.env_hard_g:
            self.last_gated = True
            self.last_r_scale = 1e6
            self.last_maha_sq = 0.0
            return self.q.copy()

        # Predicted gravity vector in body frame -> innovation y = z_g - g_hat
        g_hat = _gravity_in_body(self.q)
        y = z_g - g_hat
        y_norm = float(np.linalg.norm(y))

        H_theta = skew(g_hat)
        H = np.zeros((3, 6), dtype=np.float64)
        H[:, 0:3] = H_theta

        # Observable tilt variance tr(H_theta P_tt H_theta^T) is strictly invariant to yaw variance
        P_tt = self.P[0:3, 0:3]
        HPHT = H_theta @ P_tt @ H_theta.T

        # Baseline innovation covariance S_0 = H P H^T + R_0 for Mahalanobis chi-squared check
        r0_var = cfg.sigma_acc_g ** 2
        S0 = HPHT + r0_var * np.eye(3, dtype=np.float64)

        try:
            maha_sq = float(y.T @ np.linalg.solve(S0, y))
        except np.linalg.LinAlgError:
            self.last_gated = True
            return self.q.copy()
        self.last_maha_sq = maha_sq

        # Anti-rectification deadzone-gated adaptive covariance + ZUPT quiet-stance tightening:
        #   - Quiet stance (ZUPT): tighten R for rapid initial lock & gyro-bias estimation
        #   - Normal periodic gait (shock_env <= norm_deadzone_g): constant R_0 prevents
        #     asymmetric half-cycle rectification bias on zero-mean gait accelerations!
        #   - High-dynamic shocks (shock_env > norm_deadzone_g or chi^2 outlier): inflate R_eff!
        omega_norm = float(np.linalg.norm(omega))
        if (
            self.shock_env < cfg.zupt_norm_g
            and y_norm < 0.04
            and omega_norm < cfg.zupt_gyro_rad_s
        ):
            r_eff = r0_var * cfg.zupt_r_scale
        else:
            excess_g = max(0.0, self.shock_env - cfg.norm_deadzone_g)
            maha_excess = max(0.0, maha_sq - cfg.chi2_thresh_3dof)
            r_eff = r0_var + cfg.adapt_dyn_gain * (excess_g * excess_g) + cfg.adapt_maha_var * maha_excess

        self.last_gated = False
        self.last_r_scale = r_eff / r0_var
        R_eff = r_eff * np.eye(3, dtype=np.float64)

        # ---------------------------------------------------------------------
        # 3. Kalman Gain, State Injection & Joseph-Form Covariance Update
        # ---------------------------------------------------------------------
        S = HPHT + R_eff
        PHT = self.P[:, 0:3] @ H_theta.T  # (6, 3) exploiting H[:, 3:6] == 0
        try:
            K = np.linalg.solve(S, PHT.T).T  # (6, 3)
        except np.linalg.LinAlgError:
            self.last_gated = True
            return self.q.copy()

        dx = K @ y
        d_theta = dx[0:3]
        d_bg = dx[3:6]

        # Inject error state into nominal state
        self.q = quat_normalize(quat_mul(self.q, quat_from_rotvec(d_theta)))
        self.gyro_bias += d_bg

        # Joseph-form covariance update: P = (I - K H) P (I - K H)^T + K R_eff K^T
        I_KH = np.eye(6, dtype=np.float64) - K @ H
        P_upd = I_KH @ self.P @ I_KH.T + (K * r_eff) @ K.T

        # ES-EKF tangent-space reset Jacobian G = diag(I - 0.5 [d_theta]_x, I)
        G = np.eye(6, dtype=np.float64)
        G[0:3, 0:3] = np.eye(3, dtype=np.float64) - 0.5 * skew(d_theta)
        P_rst = G @ P_upd @ G.T
        self.P = 0.5 * (P_rst + P_rst.T)

        return self.q.copy()


# =============================================================================
# Unified Dual-IMU Knee Flexion Angle Estimator Wrapper
# =============================================================================


@dataclass
class DualIMUResult:
    """Outputs of a complete dual-IMU fusion run."""

    estimator_name: str
    knee_angle_deg: np.ndarray
    q_thigh: np.ndarray
    q_shank: np.ndarray
    bias_thigh_dps: np.ndarray
    bias_shank_dps: np.ndarray
    gated_thigh: np.ndarray
    gated_shank: np.ndarray
    hinge_axis_thigh: np.ndarray
    hinge_axis_shank: np.ndarray
    runtime_us_per_step: float


class DualIMUKneeEstimator:
    """Runs any paired thigh + shank IMU estimator and extracts 1-DOF knee flexion angle.

    - For `Complementary6Axis`: standard relative sagittal pitch difference with neutral tare.
    - For `Madgwick9Axis`: 9-DOF global 3D relative quaternion projection (standard MARG pipeline).
    - For `Madgwick6Axis` & `Mahony6Axis`: magnetometer-free hinge-axis heading alignment
      with nominal medial-lateral axis [0, 1, 0]^T and neutral gravity tare.
    - For `ErrorStateEKF6Axis`: full magnetometer-free anatomical hinge-axis alignment
      using Seel et al. (2014) functional hinge-axis identification (adapting automatically
      to arbitrary 5-10 deg Velcro mounting misalignment) + exact heading reset + neutral tare.
    """

    def __init__(
        self,
        estimator_cls: type,
        estimator_kwargs: Optional[Dict] = None,
        enable_functional_hinge_calib: bool = False,
    ) -> None:
        self.estimator_cls = estimator_cls
        self.estimator_kwargs = estimator_kwargs or {}
        self.enable_functional_hinge_calib = enable_functional_hinge_calib
        self.thigh_est = estimator_cls(**self.estimator_kwargs)
        self.shank_est = estimator_cls(**self.estimator_kwargs)
        self.name = self.thigh_est.name

        # Anatomical axes in sensor frames
        self.j_t = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        self.j_s = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        self.u_t = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.u_s = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.R_ts_neutral = np.eye(3, dtype=np.float64)
        self.pitch_offset_rad = 0.0

    def run_sequence(
        self,
        gyro_t: np.ndarray,
        acc_t: np.ndarray,
        gyro_s: np.ndarray,
        acc_s: np.ndarray,
        dt: float,
        mag_t: Optional[np.ndarray] = None,
        mag_s: Optional[np.ndarray] = None,
        neutral_samples: int = 500,
        calib_window_samples: int = 4000,
    ) -> DualIMUResult:
        """Execute full causal dual-IMU sequence estimation and benchmark runtime."""
        N = gyro_t.shape[0]
        n0 = max(1, min(neutral_samples, N))

        # Quiet-standing neutral averages (t in [0, neutral_samples * dt])
        acc_t0 = np.mean(acc_t[:n0], axis=0)
        acc_s0 = np.mean(acc_s[:n0], axis=0)
        mag_t0 = np.mean(mag_t[:n0], axis=0) if mag_t is not None else None
        mag_s0 = np.mean(mag_s[:n0], axis=0) if mag_s is not None else None

        self.thigh_est = self.estimator_cls(**self.estimator_kwargs)
        self.shank_est = self.estimator_cls(**self.estimator_kwargs)
        self.thigh_est.reset(acc_init=acc_t0, mag_init=mag_t0)
        self.shank_est.reset(acc_init=acc_s0, mag_init=mag_s0)

        # Static neutral longitudinal vectors aligned with gravity in standing pose
        self.u_t = acc_t0 / max(1e-6, float(np.linalg.norm(acc_t0)))
        self.u_s = acc_s0 / max(1e-6, float(np.linalg.norm(acc_s0)))

        # Default nominal medial-lateral hinge axis in sensor frames
        self.j_t = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        self.j_s = np.array([0.0, 1.0, 0.0], dtype=np.float64)

        # Optional functional hinge-axis identification (Seel 2014) for ES-EKF
        if self.enable_functional_hinge_calib and N > n0 + 200:
            # Subtract rough initial quiet-standing gyro average only for axis-SVD stability
            wt_cal = gyro_t[n0 : min(N, n0 + calib_window_samples)] - np.mean(gyro_t[:n0], axis=0)
            ws_cal = gyro_s[n0 : min(N, n0 + calib_window_samples)] - np.mean(gyro_s[:n0], axis=0)
            self.j_t, self.j_s = identify_hinge_axes_seel(wt_cal, ws_cal)

        # Neutral tare for Complementary6Axis (pitch difference) and Madgwick9Axis (3D R_ts0)
        if isinstance(self.thigh_est, Complementary6Axis):
            self.pitch_offset_rad = self.shank_est.pitch - self.thigh_est.pitch
        elif isinstance(self.thigh_est, Madgwick9Axis):
            R_t0 = quat_to_rotmat(self.thigh_est.q)
            R_s0 = quat_to_rotmat(self.shank_est.q)
            self.R_ts_neutral = R_t0.T @ R_s0

        knee_deg = np.empty(N, dtype=np.float64)
        q_t_hist = np.empty((N, 4), dtype=np.float64)
        q_s_hist = np.empty((N, 4), dtype=np.float64)
        bg_t_hist = np.empty((N, 3), dtype=np.float64)
        bg_s_hist = np.empty((N, 3), dtype=np.float64)
        gated_t = np.zeros(N, dtype=bool)
        gated_s = np.zeros(N, dtype=bool)

        is_comp = isinstance(self.thigh_est, Complementary6Axis)
        is_marg = isinstance(self.thigh_est, Madgwick9Axis)

        # Precompute neutral sagittal basis for 9-axis 3D relative quaternion extraction
        u_t_marg = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        v_t_marg = np.array([1.0, 0.0, 0.0], dtype=np.float64)

        t_start = time.perf_counter()
        for k in range(N):
            mt_k = mag_t[k] if mag_t is not None else None
            ms_k = mag_s[k] if mag_s is not None else None

            qt = self.thigh_est.update(gyro_t[k], acc_t[k], dt, mag=mt_k)
            qs = self.shank_est.update(gyro_s[k], acc_s[k], dt, mag=ms_k)

            q_t_hist[k] = qt
            q_s_hist[k] = qs
            bg_t_hist[k] = np.degrees(self.thigh_est.gyro_bias)
            bg_s_hist[k] = np.degrees(self.shank_est.gyro_bias)
            gated_t[k] = self.thigh_est.last_gated
            gated_s[k] = self.shank_est.last_gated

            if is_comp:
                theta_k = (self.shank_est.pitch - self.thigh_est.pitch) - self.pitch_offset_rad
            elif is_marg:
                # Standard 9-axis MARG 3D relative orientation: R_rel = (R_T^T R_S) R_ts_neutral^T
                # Depends directly on global geomagnetic heading alignment between thigh & shank!
                R_ts = (quat_to_rotmat(qt).T @ quat_to_rotmat(qs)) @ self.R_ts_neutral.T
                # Extract flexion angle around sagittal medial-lateral axis (Y) in neutral thigh frame
                u_s_in_t = R_ts @ u_t_marg
                # Note: magnetic heading divergence rotates R_ts around vertical axis, twisting
                # both total 3D relative angle and sagittal projection!
                theta_k = math.atan2(float(np.dot(v_t_marg, u_s_in_t)), float(np.dot(u_t_marg, u_s_in_t)))
            else:
                theta_k = extract_knee_angle_hinge_aligned(
                    qt, qs, self.j_t, self.j_s, self.u_t, self.u_s
                )

            knee_deg[k] = math.degrees(theta_k)

        elapsed_s = time.perf_counter() - t_start
        runtime_us = (elapsed_s / N) * 1e6

        return DualIMUResult(
            estimator_name=self.name,
            knee_angle_deg=knee_deg,
            q_thigh=q_t_hist,
            q_shank=q_s_hist,
            bias_thigh_dps=bg_t_hist,
            bias_shank_dps=bg_s_hist,
            gated_thigh=gated_t,
            gated_shank=gated_s,
            hinge_axis_thigh=self.j_t.copy(),
            hinge_axis_shank=self.j_s.copy(),
            runtime_us_per_step=runtime_us,
        )
