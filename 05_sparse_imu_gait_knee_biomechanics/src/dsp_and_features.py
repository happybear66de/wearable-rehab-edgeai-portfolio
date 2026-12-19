"""Strictly causal biosignal DSP, neuromuscular feature extraction, and
SO(3) / magnetometer-free 6-axis IMU kinematic transformations.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal


# ---------------------------------------------------------------------------
# 1. Strictly Causal sEMG DSP (UCI #278 @ 1000 Hz -> 100 Hz Causal Stream)
# ---------------------------------------------------------------------------

def design_causal_emg_filters(
    fs: float = 1000.0,
    notch_hz: float = 60.0,
    notch_q: float = 30.0,
    bp_low_hz: float = 20.0,
    bp_high_hz: float = 450.0,
    env_lp_hz: float = 3.0,
) -> Dict[str, np.ndarray]:
    """Design causal IIR notch, 4th-order Butterworth bandpass, and envelope LP filters."""
    b_notch, a_notch = signal.iirnotch(notch_hz, notch_q, fs)
    sos_bp = signal.butter(4, [bp_low_hz, bp_high_hz], btype="bandpass", fs=fs, output="sos")
    sos_env = signal.butter(4, env_lp_hz, btype="lowpass", fs=fs, output="sos")
    return {
        "b_notch": b_notch,
        "a_notch": a_notch,
        "sos_bp": sos_bp,
        "sos_env": sos_env,
    }


def causal_filter_emg(
    emg: np.ndarray,
    fs: float = 1000.0,
    notch_hz: float = 60.0,
    bp_low_hz: float = 20.0,
    bp_high_hz: float = 450.0,
    env_lp_hz: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply strictly causal 60 Hz notch + 20-450 Hz bandpass + 3 Hz linear envelope.

    Uses forward-only `lfilter` and `sosfilt` (zero future lookahead) suitable for
    real-time streaming rehabilitation exoskeleton controllers.

    Args:
        emg: Raw sEMG array of shape (N, C) in mV.

    Returns:
        emg_bp: Causally notch+bandpass filtered sEMG, shape (N, C).
        emg_env: Non-negative causal linear envelope, shape (N, C).
    """
    flt = design_causal_emg_filters(
        fs=fs,
        notch_hz=notch_hz,
        bp_low_hz=bp_low_hz,
        bp_high_hz=bp_high_hz,
        env_lp_hz=env_lp_hz,
    )
    x = np.asarray(emg, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    x_n = signal.lfilter(flt["b_notch"], flt["a_notch"], x, axis=0)
    x_bp = signal.sosfilt(flt["sos_bp"], x_n, axis=0)
    x_env = np.maximum(signal.sosfilt(flt["sos_env"], np.abs(x_bp), axis=0), 0.0)
    return x_bp, x_env


def extract_causal_100hz_stream(
    emg: np.ndarray,
    fx: Optional[np.ndarray] = None,
    fs: float = 1000.0,
    frame_ms: int = 10,
    channel_indices: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Convert 1000 Hz raw sEMG into a strictly causal 100 Hz (10 ms) multi-scale stream.

    Each 100 Hz frame k summarizes ONLY raw samples [k*step : (k+1)*step], i.e. strictly
    past samples up to timestamp t_end = (k+1)*step - 1, with zero future lookahead.

    Channels per selected muscle (3*C total):
      - log1p(100 * RMS_10ms)
      - log1p(100 * causal_linear_envelope_at_frame_end)
      - log1p(100 * WL_10ms)  (waveform length = mean |diff(emg_bp)|)

    Returns:
        stream: float32 array of shape (T_100hz, 3 * C)
        target_fx: float32 array of shape (T_100hz,) at exact frame-end timestamps (or None)
    """
    if channel_indices is not None:
        emg = emg[:, list(channel_indices)]
    emg_bp, emg_env = causal_filter_emg(emg, fs=fs)
    step = int(round(fs * frame_ms / 1000.0))
    n_frames = len(emg_bp) // step
    c = emg_bp.shape[1]

    bp_blocks = emg_bp[: n_frames * step].reshape(n_frames, step, c)
    env_end = emg_env[step - 1 : n_frames * step : step]

    rms_10ms = np.sqrt(np.mean(bp_blocks ** 2, axis=1) + 1e-12)
    wl_10ms = np.mean(np.abs(np.diff(bp_blocks, axis=1)), axis=1)

    f_rms = np.log1p(100.0 * rms_10ms)
    f_env = np.log1p(100.0 * env_end)
    f_wl = np.log1p(100.0 * wl_10ms)

    stream = np.concatenate([f_rms, f_env, f_wl], axis=1).astype(np.float32)
    target_fx = None
    if fx is not None:
        target_fx = fx[step - 1 : n_frames * step : step].astype(np.float32)
    return stream, target_fx


def build_causal_knee_windows(
    stream_100hz: np.ndarray,
    fx_100hz: np.ndarray,
    win_ms: int = 500,
    stride_ms: int = 50,
    min_start_ms: int = 1000,
    frame_ms: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice strictly causal sliding windows aligned by common target end timestamps.

    Using a fixed `min_start_ms=1000` guarantees that 250 ms, 500 ms, and 1000 ms
    window-length ablations evaluate on the EXACT SAME ground-truth target samples!

    Returns:
        X_seq: shape (N_win, F, L) float32 (channel-first for 1D Conv / TCN)
        y: shape (N_win,) float32 (instantaneous knee angle at causal window end)
        end_indices: shape (N_win,) int64 (100 Hz frame index of each prediction target)
    """
    win_len = win_ms // frame_ms
    stride = stride_ms // frame_ms
    start_idx = max(win_len - 1, min_start_ms // frame_ms - 1)
    n_frames = len(fx_100hz)
    if n_frames <= start_idx:
        return (
            np.empty((0, stream_100hz.shape[1], win_len), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

    ends = np.arange(start_idx, n_frames, stride, dtype=np.int64)
    n_win = len(ends)
    n_feat = stream_100hz.shape[1]
    X_seq = np.empty((n_win, n_feat, win_len), dtype=np.float32)
    for i, e in enumerate(ends):
        X_seq[i] = stream_100hz[e - win_len + 1 : e + 1].T
    y = fx_100hz[ends].astype(np.float32)
    return X_seq, y, ends


def seq_windows_to_tabular(X_seq: np.ndarray) -> np.ndarray:
    """Convert causal sequence windows (N, F, L) into rich multi-bin tabular features for Ridge/RF."""
    n, f, length = X_seq.shape
    n_bins = 5
    edges = np.linspace(0, length, n_bins + 1, dtype=int)
    feats = []
    bin_means = []
    for b in range(n_bins):
        seg = X_seq[:, :, edges[b] : edges[b + 1]]
        bm = seg.mean(axis=2)
        bs = seg.std(axis=2)
        bin_means.append(bm)
        feats.append(bm)
        feats.append(bs)
    # Most recent causal state (last 30 ms) + linear trend (newest bin - oldest bin)
    recent = X_seq[:, :, -min(3, length) :].mean(axis=2)
    trend = bin_means[-1] - bin_means[0]
    w_max = X_seq.max(axis=2)
    w_min = X_seq.min(axis=2)
    feats.extend([recent, trend, w_max, w_min])

    # Cross-muscle co-contraction ratios when multiple muscles are present (F = 3*C)
    c = f // 3
    if c >= 2:
        env_recent = np.maximum(recent[:, c : 2 * c], 0.0)
        env_sum = env_recent.sum(axis=1, keepdims=True) + 1e-6
        feats.append(env_recent / env_sum)
        if c == 4:
            # Quad (RF=0, VM=2) vs Hamstring (BF=1, ST=3) agonist/antagonist ratio
            quad = 0.5 * (env_recent[:, 0] + env_recent[:, 2]) + 1e-5
            ham = 0.5 * (env_recent[:, 1] + env_recent[:, 3]) + 1e-5
            feats.append(np.stack([np.log(quad / ham), quad / (quad + ham)], axis=1))
    return np.concatenate(feats, axis=1).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Exact 3D SO(3) Rotations & Magnetometer-Free 6-Axis IMU Features (HuGaDB)
# ---------------------------------------------------------------------------

def rodrigues_rotation(axis: np.ndarray, angle_deg: float) -> np.ndarray:
    """Construct exact 3x3 SO(3) rotation matrix around unit axis by angle_deg."""
    u = np.asarray(axis, dtype=np.float64)
    nrm = float(np.linalg.norm(u))
    if nrm == 0.0:
        return np.eye(3, dtype=np.float64)
    u = u / nrm
    theta = np.deg2rad(angle_deg)
    c = np.cos(theta)
    s = np.sin(theta)
    ux, uy, uz = u
    K = np.array(
        [[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]],
        dtype=np.float64,
    )
    R = np.eye(3) + s * K + (1.0 - c) * (K @ K)
    return R


def random_so3_rotation(angle_deg: float, rng: np.random.Generator) -> np.ndarray:
    """Sample a random 3D rigid rotation R in SO(3) with exact geodesic angle `angle_deg`."""
    if abs(angle_deg) < 1e-12:
        return np.eye(3, dtype=np.float64)
    axis = rng.normal(size=3)
    while np.linalg.norm(axis) < 1e-8:
        axis = rng.normal(size=3)
    return rodrigues_rotation(axis, angle_deg)


def rotate_single_imu(imu_6ch: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Apply exact 3D mounting rotation R in SO(3) to one 6-axis IMU (..., 6)."""
    out = np.empty_like(imu_6ch)
    R_t = R.T.astype(imu_6ch.dtype)
    out[..., :3] = imu_6ch[..., :3] @ R_t
    out[..., 3:6] = imu_6ch[..., 3:6] @ R_t
    return out


def align_imu_to_gravity_world_frame(imu_6ch: np.ndarray) -> np.ndarray:
    """Transform one 6-axis IMU window (L, 6) into a gravity-aligned horizontal/vertical frame.

    The vertical Z-axis is aligned with the window mean gravity vector g_hat; horizontal
    X/Y axes represent an arbitrary heading frame (simulating a 9-axis AHRS whose heading
    comes from a magnetometer before indoor ferromagnetic yaw distortion).
    """
    a = imu_6ch[:, :3].astype(np.float64)
    g = imu_6ch[:, 3:6].astype(np.float64)
    g_vec = a.mean(axis=0)
    g_norm = np.linalg.norm(g_vec)
    if g_norm < 1e-6:
        return imu_6ch.copy()
    z_axis = g_vec / g_norm
    # Choose deterministic reference axis not parallel to z_axis
    ref = np.array([1.0, 0.0, 0.0]) if abs(z_axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(ref, z_axis)
    x_axis /= np.linalg.norm(x_axis) + 1e-12
    y_axis = np.cross(z_axis, x_axis)
    # Rows of R_align are world basis expressed in sensor frame
    R_align = np.stack([x_axis, y_axis, z_axis], axis=0)  # (3, 3)
    out = np.empty_like(imu_6ch, dtype=np.float32)
    out[:, :3] = (a @ R_align.T).astype(np.float32)
    out[:, 3:6] = (g @ R_align.T).astype(np.float32)
    return out


def apply_ferromagnetic_yaw(imu_world_6ch: np.ndarray, yaw_deg: float) -> np.ndarray:
    """Apply an indoor ferromagnetic heading error Rz(yaw_deg) around gravity Z."""
    R_z = rodrigues_rotation(np.array([0.0, 0.0, 1.0]), yaw_deg)
    return rotate_single_imu(imu_world_6ch, R_z)


def compute_gravity_projected_invariant_channels(imu_6ch: np.ndarray) -> np.ndarray:
    """Compute 8 strictly SO(3)- and yaw-invariant 6-axis gravity-projected kinematic channels.

    Given one 6-axis IMU window (L, 6) = [ax, ay, az (g), gx, gy, gz (deg/s)]:
      1. ||a||          : total specific-force magnitude
      2. a_parallel     : a . g_hat  (vertical acceleration along gravity)
      3. a_perp         : ||a - (a . g_hat) g_hat||  (horizontal acceleration magnitude)
      4. ||w||          : total angular rate magnitude
      5. w_parallel     : w . g_hat  (yaw / vertical-axis angular velocity)
      6. w_perp         : ||w - (w . g_hat) g_hat||  (sagittal/frontal pitch-roll rate)
      7. ||da||         : linear jerk magnitude
      8. ||dw||         : angular acceleration magnitude

    MATHEMATICAL GUARANTEE:
      For ANY rigid 3D rotation R in SO(3) applied to (a, w) -> (R a, R w),
      g_hat -> R g_hat, leaving ALL 8 scalar channels IDENTICAL up to floating-point
      machine precision (zero sensitivity to mounting misalignment or ferromagnetic yaw!).

    Returns:
        inv_ch: float32 array of shape (L, 8)
    """
    a = imu_6ch[:, :3].astype(np.float64)
    w = imu_6ch[:, 3:6].astype(np.float64)

    g_mean = a.mean(axis=0)
    g_norm = np.linalg.norm(g_mean)
    if g_norm < 1e-8:
        g_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        g_hat = g_mean / g_norm

    a_mag = np.linalg.norm(a, axis=1)
    a_par = a @ g_hat
    a_perp = np.linalg.norm(a - np.outer(a_par, g_hat), axis=1)

    w_mag = np.linalg.norm(w, axis=1)
    w_par = w @ g_hat
    w_perp = np.linalg.norm(w - np.outer(w_par, g_hat), axis=1)

    da = np.zeros_like(a)
    da[1:] = np.diff(a, axis=0)
    da_mag = np.linalg.norm(da, axis=1)

    dw = np.zeros_like(w)
    dw[1:] = np.diff(w, axis=0)
    dw_mag = np.linalg.norm(dw, axis=1)

    return np.stack([a_mag, a_par, a_perp, w_mag, w_par, w_perp, da_mag, dw_mag], axis=1).astype(np.float32)


def _summarize_channels(mat: np.ndarray) -> np.ndarray:
    """Rich time + spectral summary per channel for (L, D) window -> (9 * D,) vector."""
    mean = mat.mean(axis=0)
    std = mat.std(axis=0)
    q10, q50, q90 = np.percentile(mat, [10, 50, 90], axis=0)
    iqr = q90 - q10
    rms = np.sqrt(np.mean(mat ** 2, axis=0) + 1e-12)
    # Split window into 2 halves to capture sit-to-stand / stand-to-sit directional transitions!
    half = len(mat) // 2
    delta_half = mat[half:].mean(axis=0) - mat[:half].mean(axis=0)
    # Spectral energy in gait band (0.5 - 5 Hz) and high-freq impact band (>5 Hz)
    fft_mag = np.abs(np.fft.rfft(mat - mean[None, :], axis=0))
    freqs = np.fft.rfftfreq(len(mat), d=1.0 / 58.82)
    e_low = np.log1p(np.mean(fft_mag[(freqs >= 0.5) & (freqs < 5.0)] ** 2, axis=0))
    e_high = np.log1p(np.mean(fft_mag[freqs >= 5.0] ** 2, axis=0))
    return np.concatenate([mean, std, q50, iqr, rms, delta_half, e_low, e_high, mat.max(axis=0) - mat.min(axis=0)])


def extract_hugadb_window_features(
    win_imu: np.ndarray,
    imu_indices: Sequence[int],
    win_emg: Optional[np.ndarray] = None,
    mode: str = "raw_3axis",
) -> np.ndarray:
    """Extract window feature vector for HuGaDB sparse IMU placement & robustness benchmarks.

    Args:
        win_imu: shape (L, 36) physical IMU window (6 IMUs x 6 axes).
        imu_indices: subset of IMU indices in [0..5] (0=rf, 1=rs, 2=rt, 3=lf, 4=ls, 5=lt).
        win_emg: optional shape (L, 2) bilateral quadriceps EMG window.
        mode:
          - 'raw_3axis': direct 3-axis sensor-frame features (sensitive to 3D mounting rotation)
          - 'gravity_invariant_6axis': strictly SO(3) + yaw invariant gravity-projected 6-axis features
          - 'hybrid_6axis': concatenation of raw_3axis + gravity_invariant_6axis
          - 'world_heading_9axis': gravity-aligned world-frame [ax_w, ay_w, az_w, gx_w, gy_w, gz_w]
            (depends on horizontal heading -> sensitive to indoor ferromagnetic yaw error!)
    """
    feats: List[np.ndarray] = []
    inv_list: List[np.ndarray] = []

    for idx in imu_indices:
        imu6 = win_imu[:, idx * 6 : idx * 6 + 6]
        if mode == "raw_3axis":
            feats.append(_summarize_channels(imu6))
        elif mode == "gravity_invariant_6axis":
            inv8 = compute_gravity_projected_invariant_channels(imu6)
            inv_list.append(inv8)
            feats.append(_summarize_channels(inv8))
        elif mode == "hybrid_6axis":
            inv8 = compute_gravity_projected_invariant_channels(imu6)
            inv_list.append(inv8)
            feats.append(_summarize_channels(imu6))
            feats.append(_summarize_channels(inv8))
        elif mode == "world_heading_9axis":
            # Caller already transformed into gravity-aligned world frame (optionally yaw-perturbed)
            feats.append(_summarize_channels(imu6))
        else:
            raise ValueError(f"Unknown HuGaDB feature mode: {mode}")

    # Cross-IMU pairwise SO(3)-invariant kinematic coupling (e.g., thigh-shank knee synergy)
    if len(inv_list) >= 2:
        pair_feats = []
        for i in range(len(inv_list)):
            for j in range(i + 1, len(inv_list)):
                # Compare vertical accel (col 1), horizontal accel (col 2), pitch/roll gyro (col 5)
                for col in (1, 2, 5):
                    s1 = inv_list[i][:, col]
                    s2 = inv_list[j][:, col]
                    c_num = np.mean((s1 - s1.mean()) * (s2 - s2.mean()))
                    c_den = (s1.std() * s2.std()) + 1e-6
                    corr = float(np.clip(c_num / c_den, -1.0, 1.0))
                    rms1 = float(np.sqrt(np.mean(s1 ** 2) + 1e-8))
                    rms2 = float(np.sqrt(np.mean(s2 ** 2) + 1e-8))
                    log_ratio = float(np.log((rms1 + 1e-4) / (rms2 + 1e-4)))
                    diff_rms = float(np.sqrt(np.mean((s1 - s2) ** 2)))
                    pair_feats.extend([corr, log_ratio, diff_rms])
        feats.append(np.asarray(pair_feats, dtype=np.float32))

    if win_emg is not None:
        feats.append(_summarize_channels(win_emg))

    return np.concatenate(feats).astype(np.float32)


def compute_gravity_projected_invariant_batch(imu_6ch_batch: np.ndarray) -> np.ndarray:
    """Vectorized batch version of compute_gravity_projected_invariant_channels: (N, L, 6) -> (N, L, 8)."""
    a = imu_6ch_batch[:, :, :3].astype(np.float64)
    w = imu_6ch_batch[:, :, 3:6].astype(np.float64)

    g_mean = a.mean(axis=1)  # (N, 3)
    g_norm = np.linalg.norm(g_mean, axis=1, keepdims=True)
    safe = g_norm >= 1e-8
    g_hat = np.where(safe, g_mean / np.where(safe, g_norm, 1.0), np.array([0.0, 0.0, 1.0]))

    a_mag = np.linalg.norm(a, axis=2)  # (N, L)
    a_par = np.einsum("nld,nd->nl", a, g_hat)
    a_perp = np.linalg.norm(a - a_par[:, :, None] * g_hat[:, None, :], axis=2)

    w_mag = np.linalg.norm(w, axis=2)
    w_par = np.einsum("nld,nd->nl", w, g_hat)
    w_perp = np.linalg.norm(w - w_par[:, :, None] * g_hat[:, None, :], axis=2)

    da = np.zeros_like(a)
    da[:, 1:, :] = np.diff(a, axis=1)
    da_mag = np.linalg.norm(da, axis=2)

    dw = np.zeros_like(w)
    dw[:, 1:, :] = np.diff(w, axis=1)
    dw_mag = np.linalg.norm(dw, axis=2)

    return np.stack([a_mag, a_par, a_perp, w_mag, w_par, w_perp, da_mag, dw_mag], axis=2).astype(np.float32)


def _summarize_channels_batch(mat: np.ndarray) -> np.ndarray:
    """Vectorized batch channel summarizer: (N, L, D) -> (N, 9 * D)."""
    mean = mat.mean(axis=1)
    std = mat.std(axis=1)
    q10, q50, q90 = np.percentile(mat, [10, 50, 90], axis=1)
    iqr = q90 - q10
    rms = np.sqrt(np.mean(mat ** 2, axis=1) + 1e-12)
    half = mat.shape[1] // 2
    delta_half = mat[:, half:, :].mean(axis=1) - mat[:, :half, :].mean(axis=1)
    fft_mag = np.abs(np.fft.rfft(mat - mean[:, None, :], axis=1))
    freqs = np.fft.rfftfreq(mat.shape[1], d=1.0 / 58.82)
    e_low = np.log1p(np.mean(fft_mag[:, (freqs >= 0.5) & (freqs < 5.0), :] ** 2, axis=1))
    e_high = np.log1p(np.mean(fft_mag[:, freqs >= 5.0, :] ** 2, axis=1))
    ptp = mat.max(axis=1) - mat.min(axis=1)
    return np.concatenate([mean, std, q50, iqr, rms, delta_half, e_low, e_high, ptp], axis=1).astype(np.float32)


def extract_hugadb_feature_matrix_batch(
    imu_wins: np.ndarray,
    imu_indices: Sequence[int],
    emg_wins: Optional[np.ndarray] = None,
    mode: str = "raw_3axis",
) -> np.ndarray:
    """50x faster vectorized batch version of extract_hugadb_window_features: (N, L, 36) -> (N, F)."""
    feats: List[np.ndarray] = []
    inv_list: List[np.ndarray] = []

    for idx in imu_indices:
        imu6 = imu_wins[:, :, idx * 6 : idx * 6 + 6]
        if mode == "raw_3axis":
            feats.append(_summarize_channels_batch(imu6))
        elif mode == "gravity_invariant_6axis":
            inv8 = compute_gravity_projected_invariant_batch(imu6)
            inv_list.append(inv8)
            feats.append(_summarize_channels_batch(inv8))
        elif mode == "hybrid_6axis":
            inv8 = compute_gravity_projected_invariant_batch(imu6)
            inv_list.append(inv8)
            feats.append(_summarize_channels_batch(imu6))
            feats.append(_summarize_channels_batch(inv8))
        elif mode == "world_heading_9axis":
            feats.append(_summarize_channels_batch(imu6))
        else:
            raise ValueError(f"Unknown HuGaDB feature mode: {mode}")

    if len(inv_list) >= 2:
        pair_cols = []
        for i in range(len(inv_list)):
            for j in range(i + 1, len(inv_list)):
                for col in (1, 2, 5):
                    s1 = inv_list[i][:, :, col]
                    s2 = inv_list[j][:, :, col]
                    c_num = np.mean((s1 - s1.mean(axis=1, keepdims=True)) * (s2 - s2.mean(axis=1, keepdims=True)), axis=1)
                    c_den = (s1.std(axis=1) * s2.std(axis=1)) + 1e-6
                    corr = np.clip(c_num / c_den, -1.0, 1.0)
                    rms1 = np.sqrt(np.mean(s1 ** 2, axis=1) + 1e-8)
                    rms2 = np.sqrt(np.mean(s2 ** 2, axis=1) + 1e-8)
                    log_ratio = np.log((rms1 + 1e-4) / (rms2 + 1e-4))
                    diff_rms = np.sqrt(np.mean((s1 - s2) ** 2, axis=1))
                    pair_cols.extend([corr, log_ratio, diff_rms])
        feats.append(np.stack(pair_cols, axis=1).astype(np.float32))

    if emg_wins is not None:
        feats.append(_summarize_channels_batch(emg_wins))

    return np.nan_to_num(np.concatenate(feats, axis=1).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

