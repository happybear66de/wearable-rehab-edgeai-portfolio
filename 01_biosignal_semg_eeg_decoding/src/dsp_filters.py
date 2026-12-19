"""Digital Signal Processing (DSP) utilities for multi-channel EEG and sEMG.

Implements zero-phase IIR filtering (Butterworth bandpass via SOS, powerline notch),
spatial Common Average Reference (CAR), RMS envelope extraction, Hudgins (1993)
sEMG time-domain features, and multi-level Discrete Wavelet Transform (DWT)
sub-band feature extraction.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pywt
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt


def butter_bandpass_filter(
    data: np.ndarray,
    lowcut: float,
    highcut: float,
    fs: float,
    order: int = 4,
    axis: int = -1,
) -> np.ndarray:
    """Apply a zero-phase Butterworth bandpass filter using second-order sections.

    Parameters
    ----------
    data : np.ndarray
        Input signal array of arbitrary shape (e.g., ``(n_channels, n_samples)``).
    lowcut : float
        Lower cutoff frequency in Hz.
    highcut : float
        Upper cutoff frequency in Hz. Must satisfy ``0 < lowcut < highcut < fs / 2``.
    fs : float
        Sampling rate in Hz.
    order : int, default=4
        Butterworth filter order (applied forward and backward via ``sosfiltfilt``).
    axis : int, default=-1
        Time axis along which to filter.

    Returns
    -------
    np.ndarray
        Zero-phase bandpass-filtered array with the same shape as ``data``.
    """
    nyquist = 0.5 * fs
    if not (0.0 < lowcut < highcut < nyquist):
        raise ValueError(
            f"Invalid bandpass bounds ({lowcut}, {highcut}) Hz for fs={fs} Hz "
            f"(Nyquist={nyquist} Hz)."
        )
    sos = butter(
        order,
        [lowcut / nyquist, highcut / nyquist],
        btype="bandpass",
        output="sos",
    )
    return sosfiltfilt(sos, np.asarray(data, dtype=np.float64), axis=axis)


def notch_filter(
    data: np.ndarray,
    notch_freq: float,
    fs: float,
    quality_factor: float = 30.0,
    axis: int = -1,
) -> np.ndarray:
    """Apply a zero-phase IIR notch filter for mains powerline interference rejection.

    Parameters
    ----------
    data : np.ndarray
        Input signal array.
    notch_freq : float
        Center frequency to attenuate in Hz (e.g., 50.0 Hz or 60.0 Hz).
    fs : float
        Sampling rate in Hz.
    quality_factor : float, default=30.0
        Quality factor ``Q = notch_freq / bandwidth``.
    axis : int, default=-1
        Time axis along which to filter.

    Returns
    -------
    np.ndarray
        Zero-phase notch-filtered signal.
    """
    nyquist = 0.5 * fs
    if not (0.0 < notch_freq < nyquist):
        raise ValueError(
            f"Invalid notch frequency {notch_freq} Hz for fs={fs} Hz "
            f"(Nyquist={nyquist} Hz)."
        )
    b, a = iirnotch(w0=notch_freq, Q=quality_factor, fs=fs)
    return filtfilt(b, a, np.asarray(data, dtype=np.float64), axis=axis)


def common_average_reference(
    eeg_data: np.ndarray,
    channel_axis: int = -2,
) -> np.ndarray:
    """Apply Common Average Reference (CAR) spatial filtering across EEG channels.

    Subtracts the instantaneous mean across all channels at every time sample,
    suppressing common-mode reference drift and spatially uniform noise.

    Parameters
    ----------
    eeg_data : np.ndarray
        Multi-channel EEG array, e.g., ``(n_channels, n_samples)`` or
        ``(n_trials, n_channels, n_samples)``.
    channel_axis : int, default=-2
        Axis indexing the EEG channels.

    Returns
    -------
    np.ndarray
        CAR-referenced EEG array with the same shape as ``eeg_data``.
    """
    arr = np.asarray(eeg_data, dtype=np.float64)
    return arr - np.mean(arr, axis=channel_axis, keepdims=True)


def compute_rms_envelope(
    signal: np.ndarray,
    window_samples: int,
    axis: int = -1,
) -> np.ndarray:
    """Compute a centered moving Root-Mean-Square (RMS) envelope.

    Parameters
    ----------
    signal : np.ndarray
        Input biosignal array.
    window_samples : int
        Moving window length in samples (must be >= 1).
    axis : int, default=-1
        Time axis.

    Returns
    -------
    np.ndarray
        Non-negative RMS envelope with the same shape as ``signal``.
    """
    if window_samples < 1:
        raise ValueError(f"window_samples must be >= 1, got {window_samples}.")
    arr = np.asarray(signal, dtype=np.float64)
    mean_sq = uniform_filter1d(arr * arr, size=int(window_samples), axis=axis, mode="reflect")
    return np.sqrt(np.maximum(mean_sq, 0.0))


def extract_hudgins_features(
    window: np.ndarray,
    zc_threshold: float = 1e-6,
    ssc_threshold: float = 1e-6,
) -> np.ndarray:
    """Extract Hudgins (1993) time-domain sEMG features from a multi-channel window.

    For each channel, computes 5 canonical features:
    1. MAV — Mean Absolute Value
    2. RMS — Root Mean Square
    3. WL  — Waveform Length (cumulative absolute first difference)
    4. ZC  — Zero Crossings (with deadzone threshold)
    5. SSC — Slope Sign Changes (with deadzone threshold)

    Parameters
    ----------
    window : np.ndarray
        2D array of shape ``(n_channels, n_samples)``.
    zc_threshold : float, default=1e-6
        Amplitude deadzone threshold for Zero Crossings.
    ssc_threshold : float, default=1e-6
        Amplitude deadzone threshold for Slope Sign Changes.

    Returns
    -------
    np.ndarray
        1D feature vector of shape ``(5 * n_channels,)``.
    """
    x = np.asarray(window, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D window (n_channels, n_samples), got shape {x.shape}.")

    mav = np.mean(np.abs(x), axis=1)
    rms = np.sqrt(np.mean(x * x, axis=1))
    diff1 = np.diff(x, axis=1)
    wl = np.sum(np.abs(diff1), axis=1)

    # Zero crossings: sign flip AND magnitude step exceeds threshold
    prod_zc = x[:, :-1] * x[:, 1:]
    zc = np.sum((prod_zc < 0.0) & (np.abs(diff1) >= zc_threshold), axis=1).astype(np.float64)

    # Slope sign changes: local extremum exceeding threshold on at least one side
    d_prev = x[:, 1:-1] - x[:, :-2]
    d_next = x[:, 1:-1] - x[:, 2:]
    ssc = np.sum(
        ((d_prev * d_next) > 0.0)
        & ((np.abs(d_prev) >= ssc_threshold) | (np.abs(d_next) >= ssc_threshold)),
        axis=1,
    ).astype(np.float64)

    return np.concatenate([mav, rms, wl, zc, ssc], axis=0)


def compute_dwt_subband_energies(
    signal: np.ndarray,
    wavelet: str = "db4",
    level: int = 4,
    axis: int = -1,
) -> Tuple[List[str], np.ndarray]:
    """Compute multi-level Discrete Wavelet Transform (DWT) sub-band energies.

    Parameters
    ----------
    signal : np.ndarray
        Input signal array (time along ``axis``).
    wavelet : str, default='db4'
        PyWavelets mother wavelet name.
    level : int, default=4
        Requested decomposition level (clamped to ``pywt.dwt_max_level`` if needed).
    axis : int, default=-1
        Time axis.

    Returns
    -------
    band_names : list of str
        Ordered names ``['cA{L}', 'cD{L}', ..., 'cD1']``.
    energies : np.ndarray
        Mean squared energy per sub-band, with sub-band axis at 0 and remaining
        signal dimensions preserved.
    """
    arr = np.asarray(signal, dtype=np.float64)
    n_samples = arr.shape[axis]
    w = pywt.Wavelet(wavelet)
    max_lvl = pywt.dwt_max_level(n_samples, w.dec_len)
    eff_level = max(1, min(int(level), int(max_lvl)))

    coeffs = pywt.wavedec(arr, wavelet=wavelet, level=eff_level, axis=axis)
    band_names = [f"cA{eff_level}"] + [f"cD{k}" for k in range(eff_level, 0, -1)]
    energies = np.stack([np.mean(c * c, axis=axis) for c in coeffs], axis=0)
    return band_names, energies


def extract_dwt_features(
    window: np.ndarray,
    wavelet: str = "db4",
    level: int = 3,
) -> np.ndarray:
    """Extract multi-level DWT sub-band energy features from a multi-channel window.

    For each channel and each sub-band (``cA_L, cD_L, ..., cD_1``), computes:
    - Log mean energy: ``log(mean(c^2) + 1e-12)``
    - Sub-band RMS: ``sqrt(mean(c^2))``
    - Relative band energy ratio: ``E_b / (sum_k E_k + 1e-12)``

    Parameters
    ----------
    window : np.ndarray
        2D array of shape ``(n_channels, n_samples)``.
    wavelet : str, default='db4'
        Mother wavelet (Daubechies-4 by default).
    level : int, default=3
        Decomposition level.

    Returns
    -------
    np.ndarray
        1D feature vector of shape ``(3 * (eff_level + 1) * n_channels,)``.
    """
    x = np.asarray(window, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D window (n_channels, n_samples), got shape {x.shape}.")

    _, energies = compute_dwt_subband_energies(x, wavelet=wavelet, level=level, axis=-1)
    # energies shape: (n_bands, n_channels)
    log_energy = np.log(energies + 1e-12)
    band_rms = np.sqrt(np.maximum(energies, 0.0))
    total_energy = np.sum(energies, axis=0, keepdims=True) + 1e-12
    rel_energy = energies / total_energy

    return np.concatenate(
        [log_energy.ravel(), band_rms.ravel(), rel_energy.ravel()],
        axis=0,
    )


def extract_semg_feature_matrix(
    windows: np.ndarray,
    wavelet: str = "db4",
    dwt_level: int = 3,
    zc_threshold: float = 1e-6,
    ssc_threshold: float = 1e-6,
) -> np.ndarray:
    """Extract combined Hudgins TD + DWT features for a batch of sEMG windows.

    Parameters
    ----------
    windows : np.ndarray
        3D array of shape ``(n_windows, n_channels, n_samples)``.
    wavelet : str, default='db4'
        Mother wavelet for DWT.
    dwt_level : int, default=3
        DWT decomposition level.
    zc_threshold : float, default=1e-6
        Deadzone threshold for Zero Crossings.
    ssc_threshold : float, default=1e-6
        Deadzone threshold for Slope Sign Changes.

    Returns
    -------
    np.ndarray
        2D feature matrix of shape ``(n_windows, n_features)``.
    """
    w = np.asarray(windows, dtype=np.float64)
    if w.ndim != 3:
        raise ValueError(f"Expected 3D windows (N, C, T), got shape {w.shape}.")

    feats = []
    for i in range(w.shape[0]):
        f_td = extract_hudgins_features(
            w[i], zc_threshold=zc_threshold, ssc_threshold=ssc_threshold
        )
        f_dwt = extract_dwt_features(w[i], wavelet=wavelet, level=dwt_level)
        feats.append(np.concatenate([f_td, f_dwt], axis=0))
    return np.vstack(feats)


def summarize_filter_attenuation_db(
    raw_signal: np.ndarray,
    filtered_signal: np.ndarray,
    target_freq: float,
    fs: float,
) -> float:
    """Measure attenuation (in dB, positive = suppression) at ``target_freq`` via FFT."""
    raw_1d = np.asarray(raw_signal, dtype=np.float64).ravel()
    flt_1d = np.asarray(filtered_signal, dtype=np.float64).ravel()
    n = len(raw_1d)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    idx = int(np.argmin(np.abs(freqs - target_freq)))
    mag_raw = float(np.abs(np.fft.rfft(raw_1d)[idx]))
    mag_flt = float(np.abs(np.fft.rfft(flt_1d)[idx]))
    return float(20.0 * np.log10((mag_raw + 1e-15) / (mag_flt + 1e-15)))


def build_feature_names(n_channels: int, dwt_level: int = 3) -> Dict[str, List[str]]:
    """Return human-readable feature group names for interpretability."""
    td_names = [
        f"{feat}_ch{c + 1}"
        for feat in ("MAV", "RMS", "WL", "ZC", "SSC")
        for c in range(n_channels)
    ]
    bands = [f"cA{dwt_level}"] + [f"cD{k}" for k in range(dwt_level, 0, -1)]
    dwt_names = [
        f"{stat}_{band}_ch{c + 1}"
        for stat in ("logE", "rms", "relE")
        for band in bands
        for c in range(n_channels)
    ]
    return {"hudgins": td_names, "dwt": dwt_names}
