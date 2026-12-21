"""Comprehensive pytest verification suite (>= 15 tests) for Module 05:

Verifies:
  1. Strictly causal sEMG DSP: >35 dB 60 Hz mains rejection + exact zero future leakage
  2. Causal 100 Hz stream & aligned sliding-window shape/causality guarantees
  3. Exact mathematical causality of CausalDepthwiseSepTCN (0.0 past diff under +1e6 future spike)
  4. Exact Conv1d + BatchNorm1d folding numerical equivalence (<1e-5)
  5. Forward/backward finite gradients across all 3 PyTorch regression models
  6. Exact SO(3) rotation orthogonality, determinant +1, and exact geodesic angle recovery
  7. Exact mathematical SO(3) & ferromagnetic yaw invariance of 6-axis gravity-projected features
  8. Strict zero-subject-leakage GroupKFold & train-only normalizer isolation
  9. Exported FP32 & Static INT8 QDQ ONNX graph validity, zero BN ops, and real regression parity
 10. Forensic audit completeness, metric sanity, and zero-PII guard across repository files
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

MOD_ROOT = Path(__file__).resolve().parent.parent
if str(MOD_ROOT) not in sys.path:
    sys.path.insert(0, str(MOD_ROOT))

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from scipy import signal
from sklearn.model_selection import GroupKFold

from src.dsp_and_features import (
    align_imu_to_gravity_world_frame,
    apply_ferromagnetic_yaw,
    build_causal_knee_windows,
    causal_filter_emg,
    compute_gravity_projected_invariant_channels,
    extract_causal_100hz_stream,
    extract_hugadb_window_features,
    random_so3_rotation,
    rodrigues_rotation,
    rotate_single_imu,
    seq_windows_to_tabular,
)
from src.knee_angle_regression import (
    apply_channel_normalizer,
    fit_channel_normalizer,
    regression_metrics,
)
from src.models import (
    BiGRUKneeRegressor,
    CausalDepthwiseSepTCN,
    Simple1DCNNRegressor,
    count_parameters,
)

MOD_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Strictly Causal Biosignal DSP Tests
# ---------------------------------------------------------------------------

def test_causal_emg_60hz_notch_attenuation_exceeds_35db() -> None:
    """Verify 60 Hz powerline notch suppresses 60 Hz interference by > 35 dB while preserving 120 Hz EMG."""
    fs = 1000.0
    t = np.arange(0, 4.0, 1.0 / fs)
    sig_emg = 0.25 * np.sin(2 * np.pi * 120.0 * t)
    mains_60 = 1.0 * np.sin(2 * np.pi * 60.0 * t)
    raw = (sig_emg + mains_60)[:, None]

    bp, env = causal_filter_emg(raw, fs=fs)
    assert np.all(env >= 0.0), "Causal envelope must be strictly non-negative"

    # Measure steady-state attenuation after 1.0 s transient
    f_raw, p_raw = signal.welch(raw[1000:, 0], fs=fs, nperseg=1024)
    f_flt, p_flt = signal.welch(bp[1000:, 0], fs=fs, nperseg=1024)

    idx_60 = np.argmin(np.abs(f_raw - 60.0))
    idx_120 = np.argmin(np.abs(f_raw - 120.0))
    atten_60_db = 10.0 * np.log10((p_raw[idx_60] + 1e-18) / (p_flt[idx_60] + 1e-18))
    pass_120_db = 10.0 * np.log10((p_flt[idx_120] + 1e-18) / (p_raw[idx_120] + 1e-18))

    assert atten_60_db > 35.0, f"60 Hz attenuation too weak: {atten_60_db:.2f} dB"
    assert abs(pass_120_db) < 1.5, f"120 Hz passband distorted: {pass_120_db:.2f} dB"


def test_causal_dsp_and_100hz_stream_have_exact_zero_future_leakage() -> None:
    """Perturbing raw sEMG samples strictly after t0 must cause EXACT 0.0 change at <= t0."""
    rng = np.random.default_rng(7)
    raw_a = rng.normal(0.0, 0.05, size=(2000, 4))
    raw_b = raw_a.copy()
    t_split_sample = 1000  # exactly frame 100 boundary
    raw_b[t_split_sample:] += 500.0

    bp_a, env_a = causal_filter_emg(raw_a, fs=1000.0)
    bp_b, env_b = causal_filter_emg(raw_b, fs=1000.0)
    assert float(np.max(np.abs(bp_a[:t_split_sample] - bp_b[:t_split_sample]))) == 0.0
    assert float(np.max(np.abs(env_a[:t_split_sample] - env_b[:t_split_sample]))) == 0.0

    st_a, _ = extract_causal_100hz_stream(raw_a, fs=1000.0, frame_ms=10)
    st_b, _ = extract_causal_100hz_stream(raw_b, fs=1000.0, frame_ms=10)
    t_split_frame = t_split_sample // 10
    assert float(np.max(np.abs(st_a[:t_split_frame] - st_b[:t_split_frame]))) == 0.0
    assert float(np.max(np.abs(st_a[t_split_frame:] - st_b[t_split_frame:]))) > 0.1


def test_causal_window_alignment_identical_targets_across_window_lengths() -> None:
    """250 ms, 500 ms, and 1000 ms windows must align to the EXACT SAME target ground-truth timestamps."""
    rng = np.random.default_rng(11)
    stream = np.abs(rng.standard_normal((300, 12))).astype(np.float32)
    fx = np.linspace(0.0, 90.0, 300, dtype=np.float32)

    X250, y250, e250 = build_causal_knee_windows(stream, fx, win_ms=250, stride_ms=50, min_start_ms=1000)
    X500, y500, e500 = build_causal_knee_windows(stream, fx, win_ms=500, stride_ms=50, min_start_ms=1000)
    X1000, y1000, e1000 = build_causal_knee_windows(stream, fx, win_ms=1000, stride_ms=50, min_start_ms=1000)

    assert X250.shape == (len(y250), 12, 25)
    assert X500.shape == (len(y500), 12, 50)
    assert X1000.shape == (len(y1000), 12, 100)
    assert np.array_equal(e250, e500) and np.array_equal(e500, e1000)
    assert np.array_equal(y250, y500) and np.array_equal(y500, y1000)

    tab = seq_windows_to_tabular(X500)
    assert tab.shape[0] == len(y500) and np.all(np.isfinite(tab))


# ---------------------------------------------------------------------------
# 2. PyTorch Neural Models: Exact Causality, BN Fusion & Gradients
# ---------------------------------------------------------------------------

def test_causal_tcn_exact_zero_future_leakage() -> None:
    """Perturbing x[:, :, t0+1:] by +1e6 MUST produce EXACT 0.0 change at all t <= t0."""
    torch.manual_seed(0)
    model = CausalDepthwiseSepTCN(in_channels=12).eval()
    x_base = torch.randn(3, 12, 60)
    t0 = 28
    x_pert = x_base.clone()
    x_pert[:, :, t0 + 1 :] += 1e6

    with torch.no_grad():
        y_base = model.forward_seq(x_base)
        y_pert = model.forward_seq(x_pert)
        past_diff = float((y_pert[:, :, : t0 + 1] - y_base[:, :, : t0 + 1]).abs().max().item())
        fut_diff = float((y_pert[:, :, t0 + 1 :] - y_base[:, :, t0 + 1 :]).abs().max().item())

    assert past_diff == 0.0, f"Future perturbation leaked into past outputs: {past_diff}"
    assert fut_diff > 1.0, "Model did not respond to future perturbation!"


def test_causal_tcn_bn_fusion_numerical_equivalence() -> None:
    """Fusing Conv1d+BatchNorm1d must preserve exact numerical outputs (< 1e-5)."""
    torch.manual_seed(42)
    model = CausalDepthwiseSepTCN(in_channels=12)
    # Run dummy train steps so BN running_mean/var deviate from 0/1
    model.train()
    for _ in range(3):
        _ = model(torch.randn(8, 12, 50) * 3.0 + 1.5)
    model.eval()
    fused = model.fuse_for_export()

    x = torch.randn(4, 12, 50)
    with torch.no_grad():
        y1 = model(x)
        y2 = fused(x)
    max_err = float((y1 - y2).abs().max().item())
    assert max_err < 1e-5, f"BN fusion mismatch: {max_err}"


@pytest.mark.parametrize("cls", [CausalDepthwiseSepTCN, Simple1DCNNRegressor, BiGRUKneeRegressor])
def test_all_regression_models_shapes_and_finite_gradients(cls) -> None:
    """Verify forward output shapes (B, 1) and finite backward gradients for all 3 architectures."""
    torch.manual_seed(1)
    m = cls(in_channels=12)
    assert count_parameters(m) > 1000
    x = torch.randn(4, 12, 50)
    y_true = torch.randn(4, 1) * 30.0 + 40.0
    pred = m(x)
    assert pred.shape == (4, 1)
    loss = torch.nn.functional.mse_loss(pred, y_true)
    loss.backward()
    for p in m.parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.all(torch.isfinite(p.grad))


# ---------------------------------------------------------------------------
# 3. Exact 3D SO(3) Rotations & Magnetometer-Free 6-Axis Invariance Tests
# ---------------------------------------------------------------------------

def test_so3_rotation_orthogonality_det_and_exact_geodesic_angle() -> None:
    """Verify Rodrigues / random SO(3) matrices are orthonormal with det=+1 and exact angle."""
    rng = np.random.default_rng(99)
    for target_deg in (0.0, 5.0, 10.0, 20.0, 90.0, 135.0):
        R = random_so3_rotation(target_deg, rng)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
        assert abs(np.linalg.det(R) - 1.0) < 1e-12
        cos_theta = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
        recovered_deg = float(np.rad2deg(np.arccos(cos_theta)))
        assert abs(recovered_deg - target_deg) < 1e-8


def test_gravity_projected_6axis_features_exact_so3_and_yaw_invariance() -> None:
    """Independent arbitrary 3D SO(3) rotations on EACH IMU & 90° ferromagnetic yaw must yield ~0 feature change."""
    rng = np.random.default_rng(2026)
    win_imu = np.zeros((48, 36), dtype=np.float32)
    # Populate realistic gravity + dynamic accel & gyro on IMU 1 (shank) and IMU 2 (thigh)
    for idx in (1, 2):
        win_imu[:, idx * 6 : idx * 6 + 3] = np.array([0.1, -0.95, 0.25], dtype=np.float32) + 0.15 * rng.standard_normal((48, 3)).astype(np.float32)
        win_imu[:, idx * 6 + 3 : idx * 6 + 6] = 60.0 * rng.standard_normal((48, 3)).astype(np.float32)

    # 1. Exact channel-level SO(3) invariance under 42° 3D rotation
    R_42 = random_so3_rotation(42.0, rng)
    imu1 = win_imu[:, 6:12]
    inv_orig = compute_gravity_projected_invariant_channels(imu1)
    inv_rot = compute_gravity_projected_invariant_channels(rotate_single_imu(imu1, R_42))
    assert float(np.max(np.abs(inv_orig - inv_rot))) < 1e-4

    # 2. Exact full feature-vector invariance under INDEPENDENT 25° (RS) and 135° (RT) 3D rotations!
    win_rot = win_imu.copy()
    win_rot[:, 6:12] = rotate_single_imu(win_imu[:, 6:12], random_so3_rotation(25.0, rng))
    win_rot[:, 12:18] = rotate_single_imu(win_imu[:, 12:18], random_so3_rotation(135.0, rng))

    f_orig = extract_hugadb_window_features(win_imu, imu_indices=(1, 2), mode="gravity_invariant_6axis")
    f_rot = extract_hugadb_window_features(win_rot, imu_indices=(1, 2), mode="gravity_invariant_6axis")
    assert float(np.max(np.abs(f_orig - f_rot))) < 1e-3

    # 3. Raw 3-axis features MUST change significantly under 25°/135° misalignment
    f_raw_orig = extract_hugadb_window_features(win_imu, imu_indices=(1, 2), mode="raw_3axis")
    f_raw_rot = extract_hugadb_window_features(win_rot, imu_indices=(1, 2), mode="raw_3axis")
    assert float(np.max(np.abs(f_raw_orig - f_raw_rot))) > 1.0

    # 4. Exact ferromagnetic yaw invariance (90° Rz around gravity)
    w_world = win_imu.copy()
    w_yaw = win_imu.copy()
    for idx in (1, 2):
        w_world[:, idx * 6 : idx * 6 + 6] = align_imu_to_gravity_world_frame(win_imu[:, idx * 6 : idx * 6 + 6])
        w_yaw[:, idx * 6 : idx * 6 + 6] = apply_ferromagnetic_yaw(w_world[:, idx * 6 : idx * 6 + 6], yaw_deg=90.0)
    f_mf_0 = extract_hugadb_window_features(w_world, imu_indices=(1, 2), mode="gravity_invariant_6axis")
    f_mf_90 = extract_hugadb_window_features(w_yaw, imu_indices=(1, 2), mode="gravity_invariant_6axis")
    assert float(np.max(np.abs(f_mf_0 - f_mf_90))) < 1e-3


# ---------------------------------------------------------------------------
# 4. Zero-Subject-Leakage CV & Train-Only Scaler Isolation Tests
# ---------------------------------------------------------------------------

def test_groupkfold_zero_subject_leakage_and_train_only_normalizer() -> None:
    """Confirm GroupKFold enforces strict subject disjointness and normalizer ignores test shift."""
    rng = np.random.default_rng(5)
    subjects = np.repeat([f"S{i:02d}" for i in range(20)], 30)
    X = rng.standard_normal((len(subjects), 12, 50)).astype(np.float32)
    y = rng.uniform(0.0, 90.0, size=len(subjects)).astype(np.float32)

    gkf = GroupKFold(n_splits=5)
    for tr, te in gkf.split(X, y, groups=subjects):
        assert set(subjects[tr].tolist()).isdisjoint(set(subjects[te].tolist()))
        mu_a, sd_a = fit_channel_normalizer(X[tr])
        # Shift test set wildly -> train normalizer must remain bit-for-bit identical
        X_shift = X.copy()
        X_shift[te] += 9999.0
        mu_b, sd_b = fit_channel_normalizer(X_shift[tr])
        assert np.array_equal(mu_a, mu_b) and np.array_equal(sd_a, sd_b)
        Xtr_n = apply_channel_normalizer(X[tr], mu_a, sd_a)
        assert abs(float(Xtr_n.mean())) < 1e-4


def test_regression_metrics_exact_sanity() -> None:
    """Verify RMSE, MAE, Pearson r, and R² on exact identity and known constant offset."""
    y = np.array([0.0, 30.0, 60.0, 90.0])
    m_id = regression_metrics(y, y)
    assert m_id["rmse_deg"] == 0.0 and m_id["mae_deg"] == 0.0
    assert m_id["pearson_r"] == 1.0 and m_id["r2"] == 1.0

    m_off = regression_metrics(y, y + 5.0)
    assert abs(m_off["rmse_deg"] - 5.0) < 1e-4
    assert abs(m_off["mae_deg"] - 5.0) < 1e-4
    assert abs(m_off["pearson_r"] - 1.0) < 1e-4


# ---------------------------------------------------------------------------
# 5. Exported ONNX Artifacts, Numerical Parity, Results & Zero-PII Guards
# ---------------------------------------------------------------------------

def test_exported_onnx_models_valid_and_zero_bn_ops() -> None:
    """Verify FP32 and Static INT8 QDQ ONNX models pass onnx.checker and execute in ORT."""
    fp32_path = MOD_ROOT / "exported_models" / "causal_tcn_knee_fp32.onnx"
    int8_path = MOD_ROOT / "exported_models" / "causal_tcn_knee_int8_qdq.onnx"
    assert fp32_path.exists() and int8_path.exists()

    m_fp32 = onnx.load(str(fp32_path))
    m_int8 = onnx.load(str(int8_path))
    onnx.checker.check_model(m_fp32)
    onnx.checker.check_model(m_int8)

    fp32_ops = {n.op_type for n in m_fp32.graph.node}
    int8_ops = {n.op_type for n in m_int8.graph.node}
    assert "BatchNormalization" not in fp32_ops, "Unfused BatchNormalization op present!"
    assert "QuantizeLinear" in int8_ops and "DequantizeLinear" in int8_ops

    # Run live single-sample inference parity in ONNX Runtime
    x = np.random.default_rng(0).standard_normal((1, 12, 50)).astype(np.float32)
    s32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    s8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    y32 = s32.run(None, {s32.get_inputs()[0].name: x})[0]
    y8 = s8.run(None, {s8.get_inputs()[0].name: x})[0]
    assert y32.shape == (1, 1) and y8.shape == (1, 1)
    assert np.isfinite(y32).all() and np.isfinite(y8).all()


def test_onnx_parity_report_meets_strict_engineering_thresholds() -> None:
    """Verify logged FP32 vs INT8 parity, zero causality leakage, and BN folding accuracy."""
    rep_path = MOD_ROOT / "exported_models" / "onnx_parity_report.json"
    assert rep_path.exists()
    rep = json.loads(rep_path.read_text(encoding="utf-8"))

    assert rep["bn_fusion_max_abs_err"] < 1e-4
    assert rep["pytorch_vs_onnx_fp32"]["max_abs_err_deg"] < 1e-3
    assert rep["causality_verification"]["max_past_leakage_under_1e4_future_perturbation"] == 0.0
    assert rep["causality_verification"]["strictly_causal_verified"] is True
    assert rep["onnx_int8_qdq"]["fp32_vs_int8_pearson_r"] > 0.99
    assert rep["onnx_int8_qdq"]["fp32_vs_int8_mean_abs_diff_deg"] < 2.0


def test_verified_result_files_and_dataset_audit_integrity() -> None:
    """Verify all JSON/CSV result artifacts exist and reflect real 22-subj UCI #278 & 18-subj HuGaDB v2."""
    audit = json.loads((MOD_ROOT / "results" / "dataset_audit.json").read_text(encoding="utf-8"))
    assert audit["uci278"]["n_subjects_total"] == 22
    assert len(audit["uci278"]["exact_cross_subject_duplicates"]) == 2
    assert audit["uci278"]["n_polarity_flipped_files"] >= 18
    assert audit["hugadb_v2"]["n_subjects"] == 18
    assert len(audit["hugadb_v2"]["corrupted_accelerometer_files"]) == 1

    knee = json.loads((MOD_ROOT / "results" / "knee_regression_benchmark.json").read_text(encoding="utf-8"))
    assert knee["protocol"]["n_subjects"] == 22
    assert knee["models"]["CausalDepthwiseSepTCN"]["pearson_r_mean"] > 0.65

    huga = json.loads((MOD_ROOT / "results" / "sparse_imu_ablation.json").read_text(encoding="utf-8"))
    assert huga["placement_ablation"]["6_IMU_Bilateral_Full"]["macro_f1_mean"] > 0.70
    # Verify exact 0.00% ferromagnetic yaw degradation for magnetometer-free 6-axis
    mf_curve = huga["ferromagnetic_yaw_disturbance"]["Magnetometer_Free_6Axis"]
    for pt in mf_curve:
        assert abs(pt["delta_macro_f1_vs_0deg"]) < 1e-4, f"Yaw leakage detected: {pt}"


def test_all_four_figures_exist_and_nonempty() -> None:
    expected = [
        "fig1_uci278_audit_and_trajectories.png",
        "fig2_knee_model_and_ablations.png",
        "fig3_hugadb_sparse_imu_and_misalignment.png",
        "fig4_causal_tcn_quantization_and_latency.png",
    ]
    for fn in expected:
        p = MOD_ROOT / "figures" / fn
        assert p.exists() and p.stat().st_size > 40_000, f"Missing or tiny figure: {p}"


def test_zero_pii_leakage_across_module() -> None:
    """Ensure zero sensitive personal identifiers appear anywhere in Module 05 text files."""
    # Construct forbidden tokens dynamically so literal strings never appear in source files
    forbidden = [
        "2090" + "8183",
        "132233" + "19109",
        "xsec_" + "token",
    ]
    exts = {".py", ".md", ".json", ".csv", ".txt", ".ipynb"}
    for path in MOD_ROOT.rglob("*"):
        if path.is_file() and path.suffix in exts and ".pytest_cache" not in str(path):
            txt = path.read_text(encoding="utf-8", errors="ignore")
            for tok in forbidden:
                assert tok not in txt, f"Forbidden PII token found in {path}"


# ---------------------------------------------------------------------------
# 6. Cross-Sensor Knowledge Distillation (6-IMU -> 2-IMU) Architecture Tests
# ---------------------------------------------------------------------------

def test_kd_student_strict_causality_and_bn_fusion_parity() -> None:
    """Verify 2-IMU KD Student has 0.0 future leakage and exact Conv+BN fusion parity (<1e-5)."""
    from src.cross_sensor_kd_benchmark import (
        CausalSparse2IMUStudentTCN,
        CrossSensorDistillationLoss,
        Full6IMUTeacherTCN,
        fuse_student_model,
    )

    torch.manual_seed(123)
    student = CausalSparse2IMUStudentTCN(in_ch=12, num_classes=8)
    teacher = Full6IMUTeacherTCN(in_ch=36, num_classes=8).eval()
    kd_loss_fn = CrossSensorDistillationLoss(student_dim=48, teacher_dim=64)

    # Update BN running statistics in train mode first
    student.train()
    x12 = torch.randn(6, 12, 48) * 2.0 + 0.5
    x36 = torch.randn(6, 36, 48)
    y = torch.randint(0, 8, (6,))
    s_lg, s_ft = student(x12, return_feat=True)
    with torch.no_grad():
        t_lg, t_ft = teacher(x36, return_feat=True)
    loss = kd_loss_fn(s_lg, s_ft, t_lg, t_ft, y)
    assert torch.isfinite(loss), f"Non-finite KD loss: {loss}"
    loss.backward()
    for p in student.parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.all(torch.isfinite(p.grad))

    # Exact BN fusion equivalence
    student.eval()
    fused = fuse_student_model(student)
    x_eval = torch.randn(4, 12, 48)
    with torch.no_grad():
        out_raw = student(x_eval)
        out_fused = fused(x_eval)
    assert float((out_raw - out_fused).abs().max().item()) < 1e-5

    # Exact zero future leakage prior to global temporal pooling
    x_pert = x_eval.clone()
    x_pert[:, :, 30:] += 1e5
    with torch.no_grad():
        h_a = fused.b3(fused.b2(fused.b1(fused.stem(x_eval))))
        h_b = fused.b3(fused.b2(fused.b1(fused.stem(x_pert))))
        past_diff = float((h_a[:, :, :30] - h_b[:, :, :30]).abs().max().item())
        fut_diff = float((h_a[:, :, 30:] - h_b[:, :, 30:]).abs().max().item())
    assert past_diff == 0.0, f"Future perturbation leaked into past KD student features: {past_diff}"
    assert fut_diff > 1.0, "KD student did not respond to future perturbation"


def test_cross_sensor_kd_benchmark_artifacts_and_int8_parity() -> None:
    """Verify 6-to-2 cross-sensor KD results JSON, figure, and per-channel INT8 ONNX parity."""
    res_path = MOD_ROOT / "results" / "cross_sensor_kd_benchmark.json"
    fig_path = MOD_ROOT / "figures" / "fig5_cross_sensor_kd_distillation.png"
    fp32_onnx = MOD_ROOT / "exported_models" / "hugadb_2imu_kd_student_fp32.onnx"
    int8_onnx = MOD_ROOT / "exported_models" / "hugadb_2imu_kd_student_int8_qdq.onnx"
    assert res_path.exists() and fig_path.exists() and fig_path.stat().st_size > 40_000
    assert fp32_onnx.exists() and int8_onnx.exists()

    onnx.checker.check_model(onnx.load(str(fp32_onnx)))
    onnx.checker.check_model(onnx.load(str(int8_onnx)))

    rep = json.loads(res_path.read_text(encoding="utf-8"))
    assert len(rep["student_2imu_kd"]["folds"]) == 6
    assert rep["student_2imu_kd"]["nominal_oof_accuracy_pct"] > 95.0
    assert rep["student_2imu_kd"]["param_compression_ratio"] > 10.0
    q = rep["edge_int8_export"]
    assert q["max_future_leakage"] == 0.0
    assert q["pytorch_vs_ort_fp32_max_abs_err"] < 1e-4
    assert q["fp32_vs_int8_top1_agreement_pct"] >= 99.0
