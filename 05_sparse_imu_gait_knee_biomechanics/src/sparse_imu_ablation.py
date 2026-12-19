"""Benchmark B: Real 18-Subject Sparse Lower-Limb IMU Placement, 3D SO(3) Mounting
Misalignment, and Magnetometer-Free 6-Axis Ferromagnetic Yaw Robustness on HuGaDB v2.

Directly targets wearable gait biomechanics research challenges (PolyU BEST / UBC):
  1. Sparse IMU Placement Ablation (6-fold Subject-Independent GroupKFold, 18 subjects):
     - 6 IMUs (Bilateral RF+RS+RT+LF+LS+LT, 36 ch)
     - 3 IMUs (Unilateral Right Leg RF+RS+RT, 18 ch)
     - 2 IMUs (Knee-Spanning Right Thigh+Shank RT+RS, 12 ch)
     - 2 IMUs + 2 EMG (RT+RS + Bilateral Quad EMG, 14 ch)
     - 1 IMU  (Right Shank/Shin Only RS, 6 ch)
     - 1 IMU  (Right Thigh Only RT, 6 ch)
     - 1 IMU  (Right Foot Only RF, 6 ch)
  2. Physical 3D SO(3) Mounting Misalignment Robustness (0°, 5°, 10°, 15°, 20°) on
     Knee-Spanning 2-IMU (RT+RS) and Single-IMU Shank (RS):
     - Raw 3-Axis (no aug) vs SO(3)-Augmented 3-Axis (±15°) vs
       Gravity-Projected SO(3)-Invariant 6-Axis vs Hybrid SO(3)-Aug 6-Axis.
  3. Indoor Ferromagnetic Yaw Disturbance (0°, 15°, 30°, 45°, 60°, 90°, 180°):
     - Heading-Dependent World-Frame (9-Axis AHRS proxy) vs
       Magnetometer-Free 6-Axis Gravity-Projected representation (exact 0.00% drop!).

ZERO DATA LEAKAGE GUARANTEE:
  - Contiguous single-activity segmentation only (zero cross-activity boundary mixing).
  - Strictly subject-disjoint 6-fold GroupKFold (15 train -> 3 unseen test subjects/fold).
  - Corrupted right-foot accelerometer file (HuGaDB_v2_various_05_00.txt) excluded.
  - All scalers and SO(3) training augmentations fit strictly inside training folds only.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

from src.download_and_audit import (
    HUGADB_ACTIVITY_MAP,
    HUGADB_CORE_ACTIVITIES,
    load_hugadb_dataset,
)
from src.dsp_and_features import (
    align_imu_to_gravity_world_frame,
    apply_ferromagnetic_yaw,
    extract_hugadb_feature_matrix_batch,
    random_so3_rotation,
    rotate_single_imu,
)


def segment_hugadb_windows(
    recordings: List[Dict[str, Any]],
    win_len: int = 48,
    stride: int = 24,
    valid_activities: Sequence[int] = HUGADB_CORE_ACTIVITIES,
) -> Dict[str, np.ndarray]:
    """Segment HuGaDB v2 strictly inside contiguous single-activity runs (zero transition mixing)."""
    valid_set = set(valid_activities)
    imu_wins: List[np.ndarray] = []
    emg_wins: List[np.ndarray] = []
    labels: List[int] = []
    subjects: List[str] = []

    for rec in recordings:
        act = rec["act"]
        imu = rec["imu"]
        emg = rec["emg"]
        sid = rec["subject_id"]
        n = len(act)
        # Find contiguous runs of identical activity ID
        change_idx = np.flatnonzero(np.diff(act) != 0) + 1
        starts = np.concatenate([[0], change_idx])
        ends = np.concatenate([change_idx, [n]])
        for s, e in zip(starts, ends):
            a_id = int(act[s])
            if a_id not in valid_set:
                continue
            run_len = e - s
            if run_len < win_len:
                continue
            for pos in range(s, e - win_len + 1, stride):
                imu_wins.append(imu[pos : pos + win_len])
                emg_wins.append(emg[pos : pos + win_len])
                labels.append(a_id)
                subjects.append(sid)

    return {
        "imu": np.asarray(imu_wins, dtype=np.float32),      # (N, 48, 36)
        "emg": np.asarray(emg_wins, dtype=np.float32),      # (N, 48, 2)
        "y": np.asarray(labels, dtype=np.int32),            # (N,)
        "subjects": np.asarray(subjects, dtype=object),     # (N,)
    }


def build_feature_matrix(
    imu_wins: np.ndarray,
    imu_indices: Sequence[int],
    mode: str = "raw_3axis",
    emg_wins: np.ndarray | None = None,
) -> np.ndarray:
    """Compute vectorized feature matrix for all windows under specified sensor subset & mode."""
    return extract_hugadb_feature_matrix_batch(
        imu_wins, imu_indices=imu_indices, emg_wins=emg_wins, mode=mode
    )


def make_rf_classifier(seed: int = 42) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=120,
        max_depth=20,
        min_samples_leaf=3,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )


def evaluate_placement_ablation(
    seg: Dict[str, np.ndarray],
    splits: List[Tuple[np.ndarray, np.ndarray]],
    seed: int = 42,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Experiment B1: Sparse Lower-Limb IMU Placement Ablation across 18 unseen subjects."""
    # IMU index map: 0=rf, 1=rs, 2=rt, 3=lf, 4=ls, 5=lt
    configs = [
        ("6_IMU_Bilateral_Full", [0, 1, 2, 3, 4, 5], False, "6 IMUs: Bilateral Foot+Shank+Thigh (36 ch)"),
        ("3_IMU_Unilateral_RightLeg", [0, 1, 2], False, "3 IMUs: Right Foot+Shank+Thigh (18 ch)"),
        ("2_IMU_Knee_Thigh_Shank", [1, 2], False, "2 IMUs: Right Thigh+Shank Knee-Spanning (12 ch)"),
        ("2_IMU_Plus_2_EMG", [1, 2], True, "2 IMUs (RT+RS) + 2 Quad EMG (14 ch)"),
        ("1_IMU_Shank_Only", [1], False, "1 IMU: Right Shank/Shin Only (6 ch)"),
        ("1_IMU_Thigh_Only", [2], False, "1 IMU: Right Thigh Only (6 ch)"),
        ("1_IMU_Foot_Only", [0], False, "1 IMU: Right Foot Only (6 ch)"),
    ]

    y = seg["y"]
    subjects = seg["subjects"]
    class_ids = list(HUGADB_CORE_ACTIVITIES)
    results: Dict[str, Any] = {}
    cm_store: Dict[str, Any] = {}

    for key, imu_idx, use_emg, label in configs:
        t0 = time.perf_counter()
        X = build_feature_matrix(
            seg["imu"],
            imu_indices=imu_idx,
            mode="hybrid_6axis",
            emg_wins=seg["emg"] if use_emg else None,
        )
        oof = np.zeros_like(y)
        fold_accs, fold_f1s = [], []
        fold_details = []

        for f_i, (tr, te) in enumerate(splits):
            assert set(subjects[tr].tolist()).isdisjoint(set(subjects[te].tolist()))
            clf = make_rf_classifier(seed=seed + f_i)
            clf.fit(X[tr], y[tr])
            pred = clf.predict(X[te])
            oof[te] = pred
            acc = float(accuracy_score(y[te], pred))
            f1 = float(f1_score(y[te], pred, average="macro", zero_division=0))
            fold_accs.append(acc)
            fold_f1s.append(f1)
            fold_details.append({
                "fold": f_i,
                "test_subjects": sorted(set(subjects[te].tolist())),
                "accuracy": round(acc, 4),
                "macro_f1": round(f1, 4),
            })

        oof_acc = float(accuracy_score(y, oof))
        oof_f1 = float(f1_score(y, oof, average="macro", zero_division=0))
        per_class_f1 = f1_score(y, oof, labels=class_ids, average=None, zero_division=0)
        cm = confusion_matrix(y, oof, labels=class_ids)
        elapsed = round(time.perf_counter() - t0, 2)

        results[key] = {
            "label": label,
            "imu_indices": imu_idx,
            "n_imus": len(imu_idx),
            "use_emg": use_emg,
            "n_raw_channels": len(imu_idx) * 6 + (2 if use_emg else 0),
            "n_features": int(X.shape[1]),
            "accuracy_mean": round(float(np.mean(fold_accs)), 4),
            "accuracy_std": round(float(np.std(fold_accs)), 4),
            "macro_f1_mean": round(float(np.mean(fold_f1s)), 4),
            "macro_f1_std": round(float(np.std(fold_f1s)), 4),
            "oof_accuracy": round(oof_acc, 4),
            "oof_macro_f1": round(oof_f1, 4),
            "per_class_oof_f1": {
                HUGADB_ACTIVITY_MAP[cid]: round(float(v), 4) for cid, v in zip(class_ids, per_class_f1)
            },
            "folds": fold_details,
            "elapsed_s": elapsed,
        }
        if key in ("6_IMU_Bilateral_Full", "2_IMU_Knee_Thigh_Shank", "1_IMU_Shank_Only"):
            cm_store[key] = {
                "labels": [HUGADB_ACTIVITY_MAP[c] for c in class_ids],
                "matrix": cm.tolist(),
            }
        print(
            f"[HuGaDB Placement] {key:26s} | Acc={results[key]['accuracy_mean']*100:5.2f}±{results[key]['accuracy_std']*100:4.2f}% "
            f"| Macro-F1={results[key]['macro_f1_mean']*100:5.2f}±{results[key]['macro_f1_std']*100:4.2f}% "
            f"| OOF F1={oof_f1*100:5.2f}% ({elapsed}s)"
        )
    return results, cm_store


def apply_subject_level_so3_misalignment(
    imu_wins: np.ndarray,
    subjects: np.ndarray,
    imu_indices: Sequence[int],
    angle_deg: float,
    seed: int,
) -> np.ndarray:
    """Apply an independent random 3D SO(3) mounting rotation of exact angle `angle_deg`
    per (subject, IMU), faithfully simulating clinical strap/brace mounting misalignment.
    """
    if abs(angle_deg) < 1e-12:
        return imu_wins
    rng = np.random.default_rng(seed)
    out = imu_wins.copy()
    for sid in sorted(set(subjects.tolist())):
        mask = subjects == sid
        for idx in imu_indices:
            R = random_so3_rotation(angle_deg, rng)
            out[mask, :, idx * 6 : idx * 6 + 6] = rotate_single_imu(
                out[mask, :, idx * 6 : idx * 6 + 6], R
            )
    return out


def augment_training_windows_so3(
    imu_tr: np.ndarray,
    y_tr: np.ndarray,
    imu_indices: Sequence[int],
    max_angle_deg: float = 15.0,
    n_copies: int = 2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate SO(3)-rotated training copies (strictly within training fold subjects)."""
    rng = np.random.default_rng(seed)
    imu_list = [imu_tr]
    y_list = [y_tr]
    for _ in range(n_copies):
        aug = imu_tr.copy()
        # Apply random SO(3) rotations in blocks of 32 windows for realistic strap offsets & speed
        block = 32
        for start in range(0, len(aug), block):
            end = min(start + block, len(aug))
            for idx in imu_indices:
                ang = float(rng.uniform(2.0, max_angle_deg))
                R = random_so3_rotation(ang, rng)
                aug[start:end, :, idx * 6 : idx * 6 + 6] = rotate_single_imu(
                    aug[start:end, :, idx * 6 : idx * 6 + 6], R
                )
        imu_list.append(aug)
        y_list.append(y_tr)
    return np.concatenate(imu_list, axis=0), np.concatenate(y_list, axis=0)


def evaluate_so3_misalignment_robustness(
    seg: Dict[str, np.ndarray],
    splits: List[Tuple[np.ndarray, np.ndarray]],
    imu_indices: Sequence[int] = (1, 2),  # 2-IMU Knee-Spanning (RT + RS)
    angles_deg: Sequence[float] = (0.0, 5.0, 10.0, 15.0, 20.0),
    seed: int = 42,
) -> Dict[str, Any]:
    """Experiment B2: 3D SO(3) mounting misalignment & soft-tissue shift robustness."""
    imu_all = seg["imu"]
    y = seg["y"]
    subjects = seg["subjects"]

    # Pre-build unperturbed feature matrices for fast fold training
    X_raw_0 = build_feature_matrix(imu_all, imu_indices=imu_indices, mode="raw_3axis")
    X_inv_0 = build_feature_matrix(imu_all, imu_indices=imu_indices, mode="gravity_invariant_6axis")

    # Pre-generate rotated unseen test tensors per angle (same rotations evaluated by all 4 strategies!)
    rot_imu_by_angle = {
        ang: apply_subject_level_so3_misalignment(
            imu_all, subjects, imu_indices=imu_indices, angle_deg=ang, seed=seed + int(ang * 10)
        )
        for ang in angles_deg
    }
    X_raw_by_angle = {
        ang: (X_raw_0 if ang == 0.0 else build_feature_matrix(rot_imu_by_angle[ang], imu_indices, mode="raw_3axis"))
        for ang in angles_deg
    }
    X_inv_by_angle = {
        ang: (
            X_inv_0
            if ang == 0.0
            else build_feature_matrix(rot_imu_by_angle[ang], imu_indices, mode="gravity_invariant_6axis")
        )
        for ang in angles_deg
    }
    X_hyb_by_angle = {
        ang: np.concatenate([X_raw_by_angle[ang], X_inv_by_angle[ang]], axis=1)
        for ang in angles_deg
    }

    # Verify exact mathematical SO(3) invariance of gravity_invariant_6axis on real data!
    max_inv_diff = float(np.max(np.abs(X_inv_by_angle[20.0] - X_inv_0)))
    print(f"[SO(3) Invariance Check] Max |X_inv(20°) - X_inv(0°)| across all {len(y)} windows = {max_inv_diff:.3e}")

    strategies = [
        "Raw_3Axis_Baseline",
        "Raw_3Axis_SO3_Aug",
        "Gravity_Invariant_6Axis",
        "Hybrid_SO3_Aug_6Axis",
    ]
    oof_preds = {st: {ang: np.zeros_like(y) for ang in angles_deg} for st in strategies}

    for f_i, (tr, te) in enumerate(splits):
        assert set(subjects[tr].tolist()).isdisjoint(set(subjects[te].tolist()))

        # 1. Baseline Raw 3-Axis (no augmentation)
        clf_raw = make_rf_classifier(seed=seed + f_i)
        clf_raw.fit(X_raw_0[tr], y[tr])

        # 2. Strictly SO(3)-Invariant 6-Axis
        clf_inv = make_rf_classifier(seed=seed + f_i)
        clf_inv.fit(X_inv_0[tr], y[tr])

        # 3 & 4. SO(3)-Augmented training strictly inside training fold
        imu_tr_aug, y_tr_aug = augment_training_windows_so3(
            imu_all[tr], y[tr], imu_indices=imu_indices, max_angle_deg=15.0, n_copies=2, seed=seed + 100 + f_i
        )
        X_tr_raw_aug = build_feature_matrix(imu_tr_aug, imu_indices=imu_indices, mode="raw_3axis")
        clf_raw_aug = make_rf_classifier(seed=seed + f_i)
        clf_raw_aug.fit(X_tr_raw_aug, y_tr_aug)

        X_tr_inv_aug = np.concatenate([X_inv_0[tr], X_inv_0[tr], X_inv_0[tr]], axis=0)
        X_tr_hyb_aug = np.concatenate([X_tr_raw_aug, X_tr_inv_aug], axis=1)
        clf_hyb_aug = make_rf_classifier(seed=seed + f_i)
        clf_hyb_aug.fit(X_tr_hyb_aug, y_tr_aug)

        for ang in angles_deg:
            oof_preds["Raw_3Axis_Baseline"][ang][te] = clf_raw.predict(X_raw_by_angle[ang][te])
            oof_preds["Raw_3Axis_SO3_Aug"][ang][te] = clf_raw_aug.predict(X_raw_by_angle[ang][te])
            oof_preds["Gravity_Invariant_6Axis"][ang][te] = clf_inv.predict(X_inv_by_angle[ang][te])
            oof_preds["Hybrid_SO3_Aug_6Axis"][ang][te] = clf_hyb_aug.predict(X_hyb_by_angle[ang][te])

    out: Dict[str, Any] = {
        "imu_indices": list(imu_indices),
        "angles_deg": list(angles_deg),
        "empirical_max_abs_invariance_error_at_20deg": max_inv_diff,
        "strategies": {},
    }
    for st in strategies:
        curve = []
        base_f1 = None
        for ang in angles_deg:
            pred = oof_preds[st][ang]
            acc = float(accuracy_score(y, pred))
            f1 = float(f1_score(y, pred, average="macro", zero_division=0))
            if base_f1 is None:
                base_f1 = f1
            curve.append({
                "angle_deg": float(ang),
                "oof_accuracy": round(acc, 4),
                "oof_macro_f1": round(f1, 4),
                "delta_macro_f1_vs_0deg": round(f1 - base_f1, 4),
            })
        out["strategies"][st] = curve
        print(
            f"[SO(3) Misalignment] {st:25s} | "
            + " | ".join(f"{c['angle_deg']:.0f}°:{c['oof_macro_f1']*100:.2f}%" for c in curve)
        )
    return out


def evaluate_ferromagnetic_yaw_disturbance(
    seg: Dict[str, np.ndarray],
    splits: List[Tuple[np.ndarray, np.ndarray]],
    imu_indices: Sequence[int] = (1, 2),
    yaw_angles_deg: Sequence[float] = (0.0, 15.0, 30.0, 45.0, 60.0, 90.0, 180.0),
    seed: int = 42,
) -> Dict[str, Any]:
    """Experiment B3: Indoor Ferromagnetic Yaw Disturbance (9-Axis Heading vs Mag-Free 6-Axis)."""
    imu_all = seg["imu"]
    y = seg["y"]
    subjects = seg["subjects"]

    # Build clean gravity-aligned world-frame windows (simulating 9-axis AHRS heading @ 0° yaw error)
    imu_world = imu_all.copy()
    for i in range(len(imu_world)):
        for idx in imu_indices:
            imu_world[i, :, idx * 6 : idx * 6 + 6] = align_imu_to_gravity_world_frame(
                imu_all[i, :, idx * 6 : idx * 6 + 6]
            )

    X_world_0 = build_feature_matrix(imu_world, imu_indices=imu_indices, mode="world_heading_9axis")
    X_magfree_0 = build_feature_matrix(imu_world, imu_indices=imu_indices, mode="gravity_invariant_6axis")

    X_world_by_yaw = {0.0: X_world_0}
    X_magfree_by_yaw = {0.0: X_magfree_0}
    for yaw in yaw_angles_deg:
        if yaw == 0.0:
            continue
        pert = imu_world.copy()
        for idx in imu_indices:
            pert[:, :, idx * 6 : idx * 6 + 6] = apply_ferromagnetic_yaw(
                pert[:, :, idx * 6 : idx * 6 + 6], yaw_deg=yaw
            )
        X_world_by_yaw[yaw] = build_feature_matrix(pert, imu_indices=imu_indices, mode="world_heading_9axis")
        X_magfree_by_yaw[yaw] = build_feature_matrix(pert, imu_indices=imu_indices, mode="gravity_invariant_6axis")

    max_yaw_inv_err = float(np.max(np.abs(X_magfree_by_yaw[90.0] - X_magfree_0)))
    print(f"[Ferromagnetic Yaw Check] Max |X_magfree(90°) - X_magfree(0°)| = {max_yaw_inv_err:.3e}")

    oof_world = {yaw: np.zeros_like(y) for yaw in yaw_angles_deg}
    oof_magfree = {yaw: np.zeros_like(y) for yaw in yaw_angles_deg}

    for f_i, (tr, te) in enumerate(splits):
        assert set(subjects[tr].tolist()).isdisjoint(set(subjects[te].tolist()))
        clf_w = make_rf_classifier(seed=seed + f_i).fit(X_world_0[tr], y[tr])
        clf_m = make_rf_classifier(seed=seed + f_i).fit(X_magfree_0[tr], y[tr])
        for yaw in yaw_angles_deg:
            oof_world[yaw][te] = clf_w.predict(X_world_by_yaw[yaw][te])
            oof_magfree[yaw][te] = clf_m.predict(X_magfree_by_yaw[yaw][te])

    out = {
        "imu_indices": list(imu_indices),
        "yaw_angles_deg": list(yaw_angles_deg),
        "empirical_max_abs_yaw_invariance_error_at_90deg": max_yaw_inv_err,
        "Heading_Dependent_9Axis_Proxy": [],
        "Magnetometer_Free_6Axis": [],
    }
    for key, store in (
        ("Heading_Dependent_9Axis_Proxy", oof_world),
        ("Magnetometer_Free_6Axis", oof_magfree),
    ):
        base_f1 = None
        for yaw in yaw_angles_deg:
            acc = float(accuracy_score(y, store[yaw]))
            f1 = float(f1_score(y, store[yaw], average="macro", zero_division=0))
            if base_f1 is None:
                base_f1 = f1
            out[key].append({
                "yaw_error_deg": float(yaw),
                "oof_accuracy": round(acc, 4),
                "oof_macro_f1": round(f1, 4),
                "delta_macro_f1_vs_0deg": round(f1 - base_f1, 4),
            })
        print(
            f"[Ferromagnetic Yaw] {key:30s} | "
            + " | ".join(f"{c['yaw_error_deg']:.0f}°:{c['oof_macro_f1']*100:.2f}%" for c in out[key])
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="HuGaDB v2 Sparse IMU & SO(3)/Yaw Robustness Benchmark")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=os.environ.get("GAIT_DATA_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")),
    )
    parser.add_argument("--out-dir", type=str, default=".")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_start = time.perf_counter()
    recordings, _ = load_hugadb_dataset(args.data_dir, exclude_corrupted_accel=True)
    seg = segment_hugadb_windows(recordings, win_len=48, stride=24)
    print(
        f"[HuGaDB] Segmented {len(seg['y']):,} contiguous windows across "
        f"{len(set(seg['subjects'].tolist()))} subjects, 8 core gait/transition classes."
    )
    for cid in HUGADB_CORE_ACTIVITIES:
        cnt = int((seg["y"] == cid).sum())
        print(f"   Class {cid:2d} ({HUGADB_ACTIVITY_MAP[cid]:12s}): {cnt:5d} windows")

    gkf = GroupKFold(n_splits=6)
    splits = list(gkf.split(seg["imu"], seg["y"], groups=seg["subjects"]))

    print("\n--- Experiment B1: Sparse Lower-Limb IMU Placement Ablation ---")
    placement_res, cms = evaluate_placement_ablation(seg, splits, seed=args.seed)

    print("\n--- Experiment B2: 3D SO(3) Mounting Misalignment Robustness (2-IMU RT+RS) ---")
    so3_res_2imu = evaluate_so3_misalignment_robustness(
        seg, splits, imu_indices=(1, 2), angles_deg=(0.0, 5.0, 10.0, 15.0, 20.0), seed=args.seed
    )

    print("\n--- Experiment B2b: 3D SO(3) Mounting Misalignment Robustness (1-IMU Shank RS) ---")
    so3_res_1imu = evaluate_so3_misalignment_robustness(
        seg, splits, imu_indices=(1,), angles_deg=(0.0, 5.0, 10.0, 15.0, 20.0), seed=args.seed + 7
    )

    print("\n--- Experiment B3: Indoor Ferromagnetic Yaw Disturbance (2-IMU RT+RS) ---")
    yaw_res = evaluate_ferromagnetic_yaw_disturbance(
        seg, splits, imu_indices=(1, 2), yaw_angles_deg=(0.0, 15.0, 30.0, 45.0, 60.0, 90.0, 180.0), seed=args.seed
    )

    res_dir = os.path.join(args.out_dir, "results")
    os.makedirs(res_dir, exist_ok=True)
    payload = {
        "dataset": "HuGaDB v2 (18 subjects, 363 valid files, 8 active locomotion/transition classes)",
        "protocol": {
            "cv": "6-fold subject-independent GroupKFold (15 train -> 3 unseen test subjects/fold)",
            "window_samples": 48,
            "window_duration_s": round(48 / 58.82, 3),
            "stride_samples": 24,
            "n_total_windows": int(len(seg["y"])),
            "class_window_counts": {
                HUGADB_ACTIVITY_MAP[c]: int((seg["y"] == c).sum()) for c in HUGADB_CORE_ACTIVITIES
            },
            "seed": args.seed,
            "total_elapsed_s": round(time.perf_counter() - t_start, 2),
        },
        "placement_ablation": placement_res,
        "confusion_matrices": cms,
        "so3_misalignment_2imu_rt_rs": so3_res_2imu,
        "so3_misalignment_1imu_rs": so3_res_1imu,
        "ferromagnetic_yaw_disturbance": yaw_res,
    }
    with open(os.path.join(res_dir, "sparse_imu_ablation.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    csv_path = os.path.join(res_dir, "sparse_imu_ablation.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "Config", "Num_IMUs", "Use_EMG", "Raw_Channels", "Features",
            "Acc_Mean", "Acc_Std", "MacroF1_Mean", "MacroF1_Std", "OOF_Acc", "OOF_MacroF1",
        ])
        for k, r in placement_res.items():
            w.writerow([
                k, r["n_imus"], r["use_emg"], r["n_raw_channels"], r["n_features"],
                r["accuracy_mean"], r["accuracy_std"],
                r["macro_f1_mean"], r["macro_f1_std"],
                r["oof_accuracy"], r["oof_macro_f1"],
            ])

    print(f"\n[HuGaDB] Saved sparse IMU & robustness benchmarks -> {res_dir} (total {payload['protocol']['total_elapsed_s']}s)")


if __name__ == "__main__":
    main()
