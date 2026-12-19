"""Unit tests for biosignal DSP filters, leakage-free CV, and PyTorch decoding models."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dsp_filters import (
    butter_bandpass_filter,
    common_average_reference,
    compute_dwt_subband_energies,
    compute_rms_envelope,
    extract_dwt_features,
    extract_hudgins_features,
    extract_semg_feature_matrix,
    notch_filter,
    summarize_filter_attenuation_db,
)
from src.models import (
    CNNBiGRU,
    DilatedTCN,
    EEGNet,
    ShallowConvNet,
    Simple1DCNN,
    count_parameters,
)


@pytest.mark.parametrize("notch_freq,fs", [(50.0, 200.0), (60.0, 160.0), (50.0, 1000.0)])
def test_notch_filter_attenuates_mains_by_over_35db(notch_freq: float, fs: float) -> None:
    """IIR zero-phase notch must suppress synthetic mains sine by > 35 dB."""
    t = np.arange(0, 10.0, 1.0 / fs)
    signal_pass = np.sin(2.0 * np.pi * 12.0 * t)
    mains_noise = 2.0 * np.sin(2.0 * np.pi * notch_freq * t)
    raw = signal_pass + mains_noise

    filtered = notch_filter(raw, notch_freq=notch_freq, fs=fs, quality_factor=30.0)
    # Trim edge transients (first/last 0.5 s)
    trim = int(0.5 * fs)
    atten_mains_db = summarize_filter_attenuation_db(
        raw[trim:-trim], filtered[trim:-trim], target_freq=notch_freq, fs=fs
    )
    atten_pass_db = abs(
        summarize_filter_attenuation_db(
            raw[trim:-trim], filtered[trim:-trim], target_freq=12.0, fs=fs
        )
    )
    assert atten_mains_db > 35.0, f"Expected >35 dB notch attenuation, got {atten_mains_db:.2f} dB"
    assert atten_pass_db < 1.0, f"Passband distorted by {atten_pass_db:.2f} dB"


def test_butter_bandpass_stopband_rejection_and_passband_preservation() -> None:
    """4th-order zero-phase Butterworth (8-30 Hz) must reject 2 Hz & 60 Hz while passing 15 Hz."""
    fs = 160.0
    t = np.arange(0, 12.0, 1.0 / fs)
    raw = (
        np.sin(2.0 * np.pi * 2.0 * t)
        + np.sin(2.0 * np.pi * 15.0 * t)
        + np.sin(2.0 * np.pi * 60.0 * t)
    )
    filtered = butter_bandpass_filter(raw, lowcut=8.0, highcut=30.0, fs=fs, order=4)
    trim = int(1.0 * fs)
    atten_low = summarize_filter_attenuation_db(raw[trim:-trim], filtered[trim:-trim], 2.0, fs)
    atten_pass = abs(summarize_filter_attenuation_db(raw[trim:-trim], filtered[trim:-trim], 15.0, fs))
    atten_high = summarize_filter_attenuation_db(raw[trim:-trim], filtered[trim:-trim], 60.0, fs)

    assert atten_low > 30.0, f"Low stopband attenuation too weak: {atten_low:.2f} dB"
    assert atten_high > 30.0, f"High stopband attenuation too weak: {atten_high:.2f} dB"
    assert atten_pass < 0.5, f"Passband attenuated too much: {atten_pass:.2f} dB"


def test_common_average_reference_removes_common_mode() -> None:
    """CAR must cancel spatially uniform drift and yield zero channel mean at each sample."""
    rng = np.random.default_rng(42)
    ch_signals = rng.standard_normal((16, 320))
    common_drift = 10.0 * np.sin(np.linspace(0, 8 * np.pi, 320))[None, :]
    eeg = ch_signals + common_drift

    car = common_average_reference(eeg, channel_axis=0)
    assert car.shape == eeg.shape
    np.testing.assert_allclose(np.mean(car, axis=0), 0.0, atol=1e-12)
    # Correlation with pure common-mode drift should vanish
    mean_corr = np.mean([abs(np.corrcoef(car[i], common_drift[0])[0, 1]) for i in range(16)])
    assert mean_corr < 0.2


def test_rms_envelope_matches_sine_analytical_rms() -> None:
    """Moving RMS envelope of A*sin(2*pi*f*t) should approximate A / sqrt(2)."""
    fs = 200.0
    t = np.arange(0, 4.0, 1.0 / fs)
    amp = 3.0
    sig = amp * np.sin(2.0 * np.pi * 20.0 * t)
    env = compute_rms_envelope(sig, window_samples=40)
    mid = env[80:-80]
    np.testing.assert_allclose(mid, amp / np.sqrt(2.0), rtol=0.05)


def test_hudgins_and_dwt_feature_extraction() -> None:
    """Hudgins TD and DWT features must have exact dimensions and physically valid scaling."""
    fs = 200.0
    t = np.arange(80) / fs
    low_freq = np.stack([np.sin(2.0 * np.pi * 10.0 * t) for _ in range(8)], axis=0)
    high_freq = np.stack([2.0 * np.sin(2.0 * np.pi * 45.0 * t) for _ in range(8)], axis=0)

    f_lo = extract_hudgins_features(low_freq, zc_threshold=1e-4, ssc_threshold=1e-4)
    f_hi = extract_hudgins_features(high_freq, zc_threshold=1e-4, ssc_threshold=1e-4)
    assert f_lo.shape == (40,)
    assert np.all(np.isfinite(f_lo)) and np.all(np.isfinite(f_hi))
    # Higher amplitude & frequency must yield larger MAV (0:8), WL (16:24), ZC (24:32)
    assert np.all(f_hi[:8] > f_lo[:8])
    assert np.all(f_hi[16:24] > f_lo[16:24])
    assert np.all(f_hi[24:32] > f_lo[24:32])

    bands, energies = compute_dwt_subband_energies(low_freq, wavelet="db4", level=3)
    assert len(bands) == 4
    assert energies.shape == (4, 8)

    dwt_vec = extract_dwt_features(low_freq, wavelet="db4", level=3)
    assert dwt_vec.shape == (3 * 4 * 8,)
    assert np.all(np.isfinite(dwt_vec))

    batch = np.stack([low_freq, high_freq], axis=0)
    mat = extract_semg_feature_matrix(batch, wavelet="db4", dwt_level=3)
    assert mat.shape == (2, 40 + 3 * 4 * 8)


def test_group_kfold_zero_subject_leakage() -> None:
    """GroupKFold splits must be strictly subject-disjoint and scaler fit only on train."""
    rng = np.random.default_rng(7)
    n_subjects = 20
    trials_per_subject = 30
    groups = np.repeat(np.arange(1, n_subjects + 1), trials_per_subject)
    y = rng.integers(0, 2, size=len(groups))
    # Give each subject a distinct baseline shift to test leakage-free scaling
    X = rng.standard_normal((len(groups), 12)) + groups[:, None] * 10.0

    gkf = GroupKFold(n_splits=5)
    seen_test_subjects = set()
    for tr_idx, te_idx in gkf.split(X, y, groups):
        tr_subjs = set(groups[tr_idx].tolist())
        te_subjs = set(groups[te_idx].tolist())
        assert tr_subjs.isdisjoint(te_subjs), "Subject leakage detected between train and test!"
        assert len(te_subjs) == 4
        seen_test_subjects.update(te_subjs)

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr_idx])
        X_te = scaler.transform(X[te_idx])
        np.testing.assert_allclose(X_tr.mean(axis=0), 0.0, atol=1e-10)
        assert np.all(np.isfinite(X_te))

    assert seen_test_subjects == set(range(1, n_subjects + 1))


@pytest.mark.parametrize(
    "model_cls,kwargs,input_shape,n_classes",
    [
        (EEGNet, {"kern_length": 64}, (4, 64, 480), 2),
        (ShallowConvNet, {}, (4, 64, 480), 2),
        (DilatedTCN, {"causal": False, "dilations": (1, 2, 4, 8)}, (4, 64, 480), 2),
        (DilatedTCN, {"causal": True, "dilations": (1, 2, 4)}, (4, 8, 80), 6),
        (Simple1DCNN, {}, (4, 8, 80), 6),
        (CNNBiGRU, {}, (4, 8, 80), 6),
    ],
)
def test_pytorch_models_forward_shape_and_gradients(
    model_cls: type,
    kwargs: dict,
    input_shape: tuple[int, int, int],
    n_classes: int,
) -> None:
    """Every PyTorch model must output (B, n_classes) finite logits with valid gradients."""
    torch.manual_seed(0)
    batch_size, n_channels, n_samples = input_shape
    model = model_cls(
        n_channels=n_channels,
        n_samples=n_samples,
        n_classes=n_classes,
        **kwargs,
    )
    assert count_parameters(model) > 0

    x = torch.randn(batch_size, n_channels, n_samples)
    y = torch.randint(0, n_classes, (batch_size,))

    logits = model(x)
    assert logits.shape == (batch_size, n_classes)
    assert torch.isfinite(logits).all()

    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()

    grad_norms = [
        p.grad.norm().item()
        for p in model.parameters()
        if p.requires_grad and p.grad is not None
    ]
    assert len(grad_norms) > 0
    assert all(np.isfinite(g) for g in grad_norms)
    assert sum(grad_norms) > 0.0
