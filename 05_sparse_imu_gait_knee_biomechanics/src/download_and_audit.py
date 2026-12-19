"""Download, parse, and forensically audit real public human lower-limb datasets:

1. UCI ML Repository #278 ("EMG dataset in Lower Limb"):
   - 22 male subjects: 11 healthy normal (N01..N11) + 11 knee abnormality (A01..A11)
   - 4 lower-limb sEMG channels (RF, BF, VM, ST in mV) + 1 continuous knee
     electrogoniometer channel (FX in deg), Biometrics DataLOG MWX8 @ 1000 Hz.
   - 3 tasks per subject: mar (level gait), sen (seated leg extension), pie (standing knee flexion).

2. HuGaDB v2 (Human Gait Database, Relabeled v2):
   - 18 healthy young adult subjects (S01..S18), 364 continuous multi-activity files
   - 6 lower-limb 6-axis IMUs (RF, RS, RT, LF, LS, LT; +-2g, +-2000 deg/s) + 2 quad EMG channels.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import urllib.request
import zipfile
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import signal

UCI278_URL = "https://archive.ics.uci.edu/static/public/278/emg+dataset+in+lower+limb.zip"
HUGADB_V2_URL = "https://www.dropbox.com/s/406z5oqjlr6fcy9/HuGaDB%20v2.zip?dl=1"

UCI_FS_HZ = 1000.0
HUGADB_FS_HZ = 58.82  # Empirical mean rate from HuGaDB Table 1 (2,111,962 / 35,903 s; ~60 Hz nominal)
HUGADB_ACC_LSB_PER_G = 16384.0
HUGADB_GYRO_LSB_PER_DPS = 16.384  # +-2000 deg/s across int16 +-32768

HUGADB_IMU_NAMES = ["rf", "rs", "rt", "lf", "ls", "lt"]
HUGADB_ACTIVITY_MAP = {
    1: "Walking",
    2: "Running",
    3: "Stairs Up",
    4: "Stairs Down",
    5: "Sitting",
    6: "Sitting Down",
    7: "Standing Up",
    8: "Standing",
    9: "Bicycling",
    10: "Elevator Up",
    11: "Elevator Down",
    12: "Sitting in Car",
}
# 8 active locomotion & postural transition activities (excluding passive elevator rides 10, 11)
HUGADB_CORE_ACTIVITIES = [1, 2, 3, 4, 5, 6, 7, 8]


@dataclass
class UCI278Record:
    filename: str
    subject_id: str
    group: str          # 'N' (normal) or 'A' (knee abnormality)
    task: str           # 'mar', 'sen', 'pie'
    emg: np.ndarray     # shape (N, 4) in mV: [RF, BF, VM, ST]
    fx_raw: np.ndarray  # shape (N,) raw goniometer angle (deg)
    fx: np.ndarray      # shape (N,) polarity-canonicalized anatomical knee flexion angle (deg)
    polarity_flipped: bool
    extrapolated_50hz: bool
    n_columns_raw: int
    n_dropped_tail_rows: int
    data_sha256: str


def ensure_datasets_downloaded(data_dir: str) -> Tuple[str, str]:
    """Ensure UCI #278 and HuGaDB v2 are downloaded and extracted inside data_dir."""
    os.makedirs(data_dir, exist_ok=True)

    uci_dir = os.path.join(data_dir, "uci278_extracted")
    if not (os.path.isdir(os.path.join(uci_dir, "N_TXT")) and os.path.isdir(os.path.join(uci_dir, "A_TXT"))):
        uci_zip = os.path.join(data_dir, "uci278_lower_limb_emg.zip")
        if not os.path.exists(uci_zip):
            print(f"[download] Fetching UCI #278 -> {uci_zip}")
            urllib.request.urlretrieve(UCI278_URL, uci_zip)
        uci_tmp = os.path.join(data_dir, "uci278")
        os.makedirs(uci_tmp, exist_ok=True)
        with zipfile.ZipFile(uci_zip, "r") as zf:
            zf.extractall(uci_tmp)
        rar_path = os.path.join(uci_tmp, "SEMG_DB1.rar")
        os.makedirs(uci_dir, exist_ok=True)
        # bsdtar extracts all TXT files cleanly; binary .log filter errors are ignored
        subprocess.run(["bsdtar", "-xf", rar_path, "-C", uci_dir], check=False)
        if not os.path.isdir(os.path.join(uci_dir, "N_TXT")):
            raise RuntimeError(f"Failed to extract UCI #278 TXT directories from {rar_path}")

    huga_dir = os.path.join(data_dir, "hugadb_v2")
    if len(glob.glob(os.path.join(huga_dir, "*.txt"))) < 300:
        huga_zip = os.path.join(data_dir, "hugadb_v2.zip")
        if not os.path.exists(huga_zip):
            print(f"[download] Fetching HuGaDB v2 -> {huga_zip}")
            urllib.request.urlretrieve(HUGADB_V2_URL, huga_zip)
        os.makedirs(huga_dir, exist_ok=True)
        with zipfile.ZipFile(huga_zip, "r") as zf:
            zf.extractall(huga_dir)

    return uci_dir, huga_dir


def parse_uci278_file(filepath: str) -> Tuple[UCI278Record, Dict[str, Any]]:
    """Parse a single UCI #278 TXT file safely handling 5/6-column schemas & tail blanks."""
    bn = os.path.basename(filepath)
    m = re.match(r"^(\d+)([AN])(mar|pie|sen)\.txt$", bn)
    if not m:
        raise ValueError(f"Unexpected UCI #278 filename: {bn}")
    subj_num, grp, task = int(m.group(1)), m.group(2), m.group(3)
    subj_id = f"{grp}{subj_num:02d}"

    with open(filepath, "rb") as f:
        raw_bytes = f.read()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()[:16]
    lines = raw_bytes.decode("latin1").splitlines()

    header_lines: List[str] = []
    rows_list: List[List[float]] = []
    col_counts: Dict[int, int] = {}
    dropped_rows = 0

    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if not re.match(r"^[-+]?\d", s):
            header_lines.append(s)
            continue
        parts = s.replace(",", ".").split()
        col_counts[len(parts)] = col_counts.get(len(parts), 0) + 1
        if len(parts) >= 5:
            try:
                rows_list.append([float(x) for x in parts[:5]])
            except ValueError:
                dropped_rows += 1
        else:
            dropped_rows += 1

    arr = np.asarray(rows_list, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 5 or len(arr) == 0:
        raise ValueError(f"Failed to parse numeric table in {bn}")

    emg = arr[:, :4]
    fx_raw = arr[:, 4]
    data_sha = hashlib.sha256(arr.tobytes()).hexdigest()[:16]

    # Anatomical knee flexion polarity canonicalization:
    # A human knee flexes from ~0 deg (extension) to ~60-130 deg (flexion);
    # opposite-leg / inverted Biometrics SG150 goniometer mounting yields negative flexion (-130..0 deg).
    polarity_flipped = bool(abs(float(fx_raw.min())) > abs(float(fx_raw.max())) and float(np.median(fx_raw)) < 0.0)
    fx = (-fx_raw).copy() if polarity_flipped else fx_raw.copy()

    fx_hdr = [h for h in header_lines if any(k in h.lower() for k in ("deg", "fx", "flexo"))]
    extrap_50hz = bool(fx_hdr and "extrapolated" in fx_hdr[0].lower())
    dominant_cols = max(col_counts.items(), key=lambda kv: kv[1])[0]

    # Estimate 50 Hz vs 60 Hz powerline SNR on Rectus Femoris channel
    f_psd, pxx = signal.welch(emg[:, 0], fs=UCI_FS_HZ, nperseg=min(2048, len(emg)))
    p50 = float(pxx[(f_psd >= 48.0) & (f_psd <= 52.0)].max())
    p60 = float(pxx[(f_psd >= 58.0) & (f_psd <= 62.0)].max())
    p_bg = float(np.median(pxx[(f_psd >= 30.0) & (f_psd <= 80.0)])) + 1e-12

    rec = UCI278Record(
        filename=bn,
        subject_id=subj_id,
        group=grp,
        task=task,
        emg=emg,
        fx_raw=fx_raw,
        fx=fx,
        polarity_flipped=polarity_flipped,
        extrapolated_50hz=extrap_50hz,
        n_columns_raw=dominant_cols,
        n_dropped_tail_rows=dropped_rows,
        data_sha256=data_sha,
    )
    meta = {
        "filename": bn,
        "subject_id": subj_id,
        "group": grp,
        "task": task,
        "n_samples": int(len(arr)),
        "duration_s": round(len(arr) / UCI_FS_HZ, 3),
        "n_columns_raw": int(dominant_cols),
        "n_dropped_tail_rows": int(dropped_rows),
        "extrapolated_50hz": extrap_50hz,
        "polarity_flipped": polarity_flipped,
        "fx_raw_min_deg": round(float(fx_raw.min()), 2),
        "fx_raw_max_deg": round(float(fx_raw.max()), 2),
        "fx_canon_min_deg": round(float(fx.min()), 2),
        "fx_canon_max_deg": round(float(fx.max()), 2),
        "fx_range_deg": round(float(fx.max() - fx.min()), 2),
        "emg_mean_std_mv": round(float(emg.std(axis=0).mean()), 6),
        "snr_50hz_ratio": round(p50 / p_bg, 3),
        "snr_60hz_ratio": round(p60 / p_bg, 3),
        "file_sha256": file_sha,
        "data_sha256": data_sha,
    }
    return rec, meta


def load_uci278_dataset(data_dir: str, deduplicate: bool = True) -> Tuple[List[UCI278Record], Dict[str, Any]]:
    """Load and audit all 66 UCI #278 TXT files, optionally dropping exact cross-subject duplicates."""
    uci_dir, _ = ensure_datasets_downloaded(data_dir)
    files = sorted(glob.glob(os.path.join(uci_dir, "*_TXT", "*.txt")))

    all_metas: List[Dict[str, Any]] = []
    seen_data_hash: Dict[str, str] = {}
    duplicates: List[Dict[str, str]] = []
    records: List[UCI278Record] = []

    for fp in files:
        rec, meta = parse_uci278_file(fp)
        all_metas.append(meta)
        if rec.data_sha256 in seen_data_hash:
            duplicates.append({
                "dropped_file": rec.filename,
                "duplicate_of": seen_data_hash[rec.data_sha256],
                "data_sha256": rec.data_sha256,
            })
            if deduplicate:
                continue
        else:
            seen_data_hash[rec.data_sha256] = rec.filename
        records.append(rec)

    six_col_files = [m["filename"] for m in all_metas if m["n_columns_raw"] == 6]
    flipped_files = [m["filename"] for m in all_metas if m["polarity_flipped"]]
    tail_trunc_files = [
        {"file": m["filename"], "dropped_rows": m["n_dropped_tail_rows"]}
        for m in all_metas
        if m["n_dropped_tail_rows"] > 0
    ]

    summary = {
        "dataset_name": "UCI ML Repository #278: EMG dataset in Lower Limb",
        "source_url": UCI278_URL,
        "sampling_rate_hz": UCI_FS_HZ,
        "total_raw_files": len(files),
        "unique_retained_files": len(records),
        "n_subjects_total": len(set(r.subject_id for r in records)),
        "n_subjects_normal": len(set(r.subject_id for r in records if r.group == "N")),
        "n_subjects_abnormal": len(set(r.subject_id for r in records if r.group == "A")),
        "total_unique_samples": int(sum(len(r.fx) for r in records)),
        "exact_cross_subject_duplicates": duplicates,
        "six_column_schema_files": six_col_files,
        "n_polarity_flipped_files": len(flipped_files),
        "polarity_flipped_files": flipped_files,
        "extrapolated_50hz_count_normal": int(sum(1 for m in all_metas if m["group"] == "N" and m["extrapolated_50hz"])),
        "extrapolated_50hz_count_abnormal": int(sum(1 for m in all_metas if m["group"] == "A" and m["extrapolated_50hz"])),
        "tail_truncated_extrapolation_files": tail_trunc_files,
        "max_60hz_snr_ratio": round(max(m["snr_60hz_ratio"] for m in all_metas), 3),
        "max_50hz_snr_ratio": round(max(m["snr_50hz_ratio"] for m in all_metas), 3),
        "per_file_audit": all_metas,
    }
    return records, summary


def load_hugadb_dataset(
    data_dir: str,
    exclude_corrupted_accel: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load and audit all 364 HuGaDB v2 files, converting IMUs to physical units (g, deg/s)."""
    _, huga_dir = ensure_datasets_downloaded(data_dir)
    files = sorted(glob.glob(os.path.join(huga_dir, "*.txt")))

    recordings: List[Dict[str, Any]] = []
    corrupted_accel_files: List[Dict[str, Any]] = []
    gyro_clipped_per_imu = {nm: 0 for nm in HUGADB_IMU_NAMES}
    n_gyro_clipped_files = 0
    total_rows_raw = 0
    total_rows_retained = 0
    act_counts: Dict[int, int] = {}
    subjects_seen = set()

    for fp in files:
        bn = os.path.basename(fp)
        m = re.match(r"^HuGaDB_v2_(.+)_(\d{2})_(\d{2})\.txt$", bn)
        if not m:
            continue
        subj_id = int(m.group(2))
        trial_id = int(m.group(3))
        df = pd.read_csv(fp, sep="\t", comment="#")
        vals = df.values.astype(np.float64)
        total_rows_raw += len(vals)

        # Audit 6 IMUs: static/dynamic accelerometer norm & int16 gyroscope saturation
        acc_norms_lsb = []
        acc_corrupt = False
        file_gyro_clipped = False
        for imu_idx, nm in enumerate(HUGADB_IMU_NAMES):
            a_raw = vals[:, imu_idx * 6 : imu_idx * 6 + 3]
            g_raw = vals[:, imu_idx * 6 + 3 : imu_idx * 6 + 6]
            med_norm = float(np.median(np.linalg.norm(a_raw, axis=1)))
            acc_norms_lsb.append(round(med_norm, 1))
            if med_norm < 2000.0 or med_norm > 40000.0 or float(np.std(a_raw)) < 1.0:
                acc_corrupt = True
            if float(np.mean(np.abs(g_raw) >= 32700.0)) > 0.001:
                gyro_clipped_per_imu[nm] += 1
                file_gyro_clipped = True

        if file_gyro_clipped:
            n_gyro_clipped_files += 1

        if acc_corrupt:
            corrupted_accel_files.append({
                "file": bn,
                "subject_id": f"S{subj_id:02d}",
                "median_acc_norms_lsb": dict(zip(HUGADB_IMU_NAMES, acc_norms_lsb)),
            })
            if exclude_corrupted_accel:
                continue

        # Convert to physical units: accel in g, gyro in deg/s, EMG normalized to [0, 1]
        imu_phys = np.empty((len(vals), 36), dtype=np.float32)
        for imu_idx in range(6):
            imu_phys[:, imu_idx * 6 : imu_idx * 6 + 3] = (
                vals[:, imu_idx * 6 : imu_idx * 6 + 3] / HUGADB_ACC_LSB_PER_G
            ).astype(np.float32)
            imu_phys[:, imu_idx * 6 + 3 : imu_idx * 6 + 6] = (
                vals[:, imu_idx * 6 + 3 : imu_idx * 6 + 6] / HUGADB_GYRO_LSB_PER_DPS
            ).astype(np.float32)

        emg = (vals[:, 36:38] / 255.0).astype(np.float32)
        acts = vals[:, 38].astype(np.int32)
        subjects_seen.add(subj_id)
        total_rows_retained += len(vals)
        for a_val, cnt in zip(*np.unique(acts, return_counts=True)):
            act_counts[int(a_val)] = act_counts.get(int(a_val), 0) + int(cnt)

        recordings.append({
            "file": bn,
            "subject_id": f"S{subj_id:02d}",
            "subject_num": subj_id,
            "trial_id": trial_id,
            "imu": imu_phys,  # (N, 36): 6 IMUs x [ax, ay, az (g), gx, gy, gz (deg/s)]
            "emg": emg,       # (N, 2)
            "act": acts,      # (N,)
            "gyro_clipped": file_gyro_clipped,
        })

    summary = {
        "dataset_name": "HuGaDB v2: Human Gait Database (Relabeled v2)",
        "source_url": "https://github.com/romanchereshnev/HuGaDB",
        "sampling_rate_hz_nominal": HUGADB_FS_HZ,
        "total_raw_files": len(files),
        "retained_files": len(recordings),
        "n_subjects": len(subjects_seen),
        "total_raw_rows": int(total_rows_raw),
        "total_retained_rows": int(total_rows_retained),
        "corrupted_accelerometer_files": corrupted_accel_files,
        "n_files_with_gyro_int16_clipping": int(n_gyro_clipped_files),
        "gyro_clipping_files_per_imu": gyro_clipped_per_imu,
        "activity_row_counts": {
            f"{k}_{HUGADB_ACTIVITY_MAP.get(k, 'Unknown')}": int(v)
            for k, v in sorted(act_counts.items())
        },
        "core_8_activities": [
            {"id": k, "name": HUGADB_ACTIVITY_MAP[k]} for k in HUGADB_CORE_ACTIVITIES
        ],
    }
    return recordings, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and forensically audit UCI #278 & HuGaDB v2.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=os.environ.get("GAIT_DATA_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")),
    )
    parser.add_argument("--out-dir", type=str, default=".")
    args = parser.parse_args()

    _, uci_summary = load_uci278_dataset(args.data_dir, deduplicate=True)
    _, huga_summary = load_hugadb_dataset(args.data_dir, exclude_corrupted_accel=True)

    out_path = os.path.join(args.out_dir, "results", "dataset_audit.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    report = {
        "uci278": uci_summary,
        "hugadb_v2": huga_summary,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[audit] Wrote forensic dataset audit -> {out_path}")
    print(
        f"  UCI #278: {uci_summary['unique_retained_files']}/{uci_summary['total_raw_files']} unique files, "
        f"{uci_summary['n_subjects_total']} subjects ({uci_summary['n_subjects_normal']}N + {uci_summary['n_subjects_abnormal']}A), "
        f"{len(uci_summary['exact_cross_subject_duplicates'])} exact duplicates dropped, "
        f"{uci_summary['n_polarity_flipped_files']} polarity-canonicalized, "
        f"{len(uci_summary['six_column_schema_files'])} 6-col schema files."
    )
    print(
        f"  HuGaDB v2: {huga_summary['retained_files']}/{huga_summary['total_raw_files']} valid files, "
        f"{huga_summary['n_subjects']} subjects, {huga_summary['total_retained_rows']:,} rows, "
        f"{len(huga_summary['corrupted_accelerometer_files'])} corrupted accel file dropped, "
        f"{huga_summary['n_files_with_gyro_int16_clipping']} files audited with 10x gyro clipping."
    )


if __name__ == "__main__":
    main()
