"""Real UCI HAR (Human Activity Recognition Using Smartphones) dataset loader.

Downloads and parses the official 30-subject UCI HAR inertial signals dataset:
- 21 training subjects (7,352 windows) / 9 unseen test subjects (2,947 windows)
- 9 inertial channels x 128 timesteps @ 50 Hz (2.56 s sliding windows, 50% overlap)
- 6 locomotion/posture classes: Walking, Walking Upstairs, Walking Downstairs,
  Sitting, Standing, Laying

Channel-wise standardization statistics (mean, std) are computed strictly on the
training split to eliminate data leakage, and exported both as JSON and as a C99
header for identical STM32H723 firmware preprocessing.
"""

from __future__ import annotations

import json
import os
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

UCI_HAR_URL = (
    "https://archive.ics.uci.edu/static/public/240/"
    "human+activity+recognition+using+smartphones.zip"
)

DEFAULT_CACHE_DIR = Path(
    os.environ.get(
        "EDGE_AI_DATA_DIR",
        str(Path(__file__).resolve().parents[1] / "data"),
    )
)

CHANNEL_NAMES: List[str] = [
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
]

CLASS_NAMES: List[str] = [
    "Walking",
    "Walking Upstairs",
    "Walking Downstairs",
    "Sitting",
    "Standing",
    "Laying",
]


@dataclass
class UCIHARDataset:
    """Container for standardized UCI HAR splits and metadata."""

    x_train: np.ndarray  # (7352, 9, 128), float32, standardized
    y_train: np.ndarray  # (7352,), int64, 0..5
    subj_train: np.ndarray  # (7352,), int64
    x_test: np.ndarray  # (2947, 9, 128), float32, standardized using train stats
    y_test: np.ndarray  # (2947,), int64, 0..5
    subj_test: np.ndarray  # (2947,), int64
    x_test_raw: np.ndarray  # (2947, 9, 128), float32, raw before normalization
    mean: np.ndarray  # (9,), float32
    std: np.ndarray  # (9,), float32
    channel_names: List[str]
    class_names: List[str]


def _find_dataset_root(extract_dir: Path) -> Path | None:
    """Locate the extracted 'UCI HAR Dataset' directory containing train/ and test/."""
    candidates = [
        extract_dir / "UCI HAR Dataset",
        extract_dir,
    ]
    for cand in candidates:
        if (cand / "train" / "Inertial Signals").is_dir() and (
            cand / "test" / "Inertial Signals"
        ).is_dir():
            return cand
    for p in extract_dir.rglob("Inertial Signals"):
        if p.parent.name == "train":
            return p.parent.parent
    return None


def download_and_extract_uci_har(cache_dir: Path = DEFAULT_CACHE_DIR) -> Path:
    """Download and extract UCI HAR dataset into cache_dir, returning dataset root."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    root = _find_dataset_root(cache_dir)
    if root is not None:
        return root

    outer_zip = cache_dir / "uci_har_outer.zip"
    if not outer_zip.exists():
        print(f"[UCI HAR] Downloading dataset from {UCI_HAR_URL} ...")
        req = urllib.request.Request(
            UCI_HAR_URL, headers={"User-Agent": "Mozilla/5.0 (EdgeAI-Benchmark)"}
        )
        with urllib.request.urlopen(req, timeout=120) as resp, open(
            outer_zip, "wb"
        ) as f_out:
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                f_out.write(chunk)
        print(f"[UCI HAR] Saved archive ({outer_zip.stat().st_size / (1024*1024):.2f} MB)")

    with zipfile.ZipFile(outer_zip, "r") as zf:
        zf.extractall(cache_dir)

    root = _find_dataset_root(cache_dir)
    if root is not None:
        return root

    # Handle nested zip ('UCI HAR Dataset.zip' inside the UCI wrapper zip)
    nested_zips = list(cache_dir.rglob("*.zip"))
    for nz in nested_zips:
        if nz.resolve() == outer_zip.resolve():
            continue
        with zipfile.ZipFile(nz, "r") as zf:
            zf.extractall(cache_dir)
        root = _find_dataset_root(cache_dir)
        if root is not None:
            return root

    raise FileNotFoundError(
        f"Could not find 'UCI HAR Dataset/train/Inertial Signals' under {cache_dir}"
    )


def _load_split(dataset_root: Path, split: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load (N, 9, 128) inertial signals, (N,) labels [0..5], and (N,) subject IDs."""
    signals_dir = dataset_root / split / "Inertial Signals"
    channels = []
    for ch in CHANNEL_NAMES:
        fpath = signals_dir / f"{ch}_{split}.txt"
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing inertial signal file: {fpath}")
        arr = np.loadtxt(fpath, dtype=np.float32)  # (N, 128)
        channels.append(arr)
    x = np.stack(channels, axis=1).astype(np.float32)  # (N, 9, 128)
    y = np.loadtxt(dataset_root / split / f"y_{split}.txt", dtype=np.int64) - 1
    subj = np.loadtxt(dataset_root / split / f"subject_{split}.txt", dtype=np.int64)
    return x, y, subj


def load_uci_har(cache_dir: Path = DEFAULT_CACHE_DIR) -> UCIHARDataset:
    """Load UCI HAR with strict train-only per-channel z-score standardization."""
    dataset_root = download_and_extract_uci_har(cache_dir=cache_dir)
    x_train_raw, y_train, subj_train = _load_split(dataset_root, "train")
    x_test_raw, y_test, subj_test = _load_split(dataset_root, "test")

    # Verify official subject-independent split integrity
    train_subjects = set(subj_train.tolist())
    test_subjects = set(subj_test.tolist())
    assert len(train_subjects & test_subjects) == 0, (
        "Subject leakage detected between train and test splits!"
    )
    assert x_train_raw.shape == (7352, 9, 128), f"Unexpected train shape: {x_train_raw.shape}"
    assert x_test_raw.shape == (2947, 9, 128), f"Unexpected test shape: {x_test_raw.shape}"

    # Fit normalization statistics ONLY on training split (zero test leakage)
    mean = x_train_raw.mean(axis=(0, 2), dtype=np.float64).astype(np.float32)
    std = x_train_raw.std(axis=(0, 2), dtype=np.float64).astype(np.float32)
    std = np.maximum(std, 1e-6).astype(np.float32)

    x_train = ((x_train_raw - mean[None, :, None]) / std[None, :, None]).astype(np.float32)
    x_test = ((x_test_raw - mean[None, :, None]) / std[None, :, None]).astype(np.float32)

    return UCIHARDataset(
        x_train=x_train,
        y_train=y_train,
        subj_train=subj_train,
        x_test=x_test,
        y_test=y_test,
        subj_test=subj_test,
        x_test_raw=x_test_raw,
        mean=mean,
        std=std,
        channel_names=list(CHANNEL_NAMES),
        class_names=list(CLASS_NAMES),
    )


def save_norm_stats(
    dataset: UCIHARDataset,
    json_path: Path,
    c_header_path: Path,
) -> Dict[str, object]:
    """Save training normalization constants to JSON and STM32 C99 header."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    c_header_path.parent.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, object] = {
        "dataset": "UCI Human Activity Recognition Using Smartphones",
        "source_url": UCI_HAR_URL,
        "sampling_rate_hz": 50,
        "window_samples": 128,
        "num_channels": len(dataset.channel_names),
        "num_classes": len(dataset.class_names),
        "train_windows": int(dataset.x_train.shape[0]),
        "test_windows": int(dataset.x_test.shape[0]),
        "train_subjects": sorted(int(s) for s in set(dataset.subj_train.tolist())),
        "test_subjects": sorted(int(s) for s in set(dataset.subj_test.tolist())),
        "channel_names": dataset.channel_names,
        "class_names": dataset.class_names,
        "mean": [float(v) for v in dataset.mean],
        "std": [float(v) for v in dataset.std],
        "inv_std": [float(1.0 / v) for v in dataset.std],
        "note": "Computed strictly on the 21 training subjects (7,352 windows); zero test leakage.",
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    mean_vals = ", ".join(f"{float(v):.8e}f" for v in dataset.mean)
    inv_std_vals = ", ".join(f"{float(1.0 / v):.8e}f" for v in dataset.std)
    class_entries = ",\n    ".join(f'"{name}"' for name in dataset.class_names)
    channel_comments = "\n".join(
        f" *   [{idx}] {name}" for idx, name in enumerate(dataset.channel_names)
    )

    c_header = f"""/* Auto-generated by src/uci_har_loader.py — DO NOT EDIT MANUALLY.
 * UCI HAR Training-Split Per-Channel Standardization Constants (21 train subjects, 7,352 windows).
 * Channels (layout [C][T] = [9][128], @ 50 Hz):
{channel_comments}
 */

#ifndef EDGE_AI_NORM_STATS_H
#define EDGE_AI_NORM_STATS_H

#include <stddef.h>

#define IMU_NUM_CHANNELS   9U
#define IMU_WINDOW_LEN     128U
#define IMU_NUM_CLASSES    6U
#define IMU_INPUT_ELEMS    (IMU_NUM_CHANNELS * IMU_WINDOW_LEN)

static const float IMU_CHANNEL_MEAN[IMU_NUM_CHANNELS] = {{
    {mean_vals}
}};

static const float IMU_CHANNEL_INV_STD[IMU_NUM_CHANNELS] = {{
    {inv_std_vals}
}};

static const char *const IMU_CLASS_NAMES[IMU_NUM_CLASSES] = {{
    {class_entries}
}};

/**
 * @brief Apply exact training-split z-score normalization in-place or out-of-place.
 *        Assumes channel-first layout raw[c * IMU_WINDOW_LEN + t].
 */
static inline void imu_normalize_window(const float *raw_ct, float *norm_ct) {{
    for (size_t c = 0; c < IMU_NUM_CHANNELS; ++c) {{
        const float mu = IMU_CHANNEL_MEAN[c];
        const float inv_s = IMU_CHANNEL_INV_STD[c];
        const size_t offset = c * IMU_WINDOW_LEN;
        for (size_t t = 0; t < IMU_WINDOW_LEN; ++t) {{
            norm_ct[offset + t] = (raw_ct[offset + t] - mu) * inv_s;
        }}
    }}
}}

#endif /* EDGE_AI_NORM_STATS_H */
"""

    with open(c_header_path, "w", encoding="utf-8") as f:
        f.write(c_header)

    return payload


def get_stratified_calibration_subset(
    x_train: np.ndarray,
    y_train: np.ndarray,
    num_samples: int = 256,
    seed: int = 42,
) -> np.ndarray:
    """Select a deterministic, class-stratified calibration subset strictly from train."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y_train)
    base_per_class = num_samples // len(classes)
    remainder = num_samples % len(classes)

    chosen_indices: List[np.ndarray] = []
    for idx, cls in enumerate(classes):
        cls_indices = np.where(y_train == cls)[0]
        k = base_per_class + (1 if idx < remainder else 0)
        selected = rng.choice(cls_indices, size=k, replace=False)
        chosen_indices.append(selected)

    all_idx = np.concatenate(chosen_indices)
    rng.shuffle(all_idx)
    return x_train[all_idx].astype(np.float32)


if __name__ == "__main__":
    ds = load_uci_har()
    print(
        f"Loaded UCI HAR: train={ds.x_train.shape} ({len(set(ds.subj_train.tolist()))} subjects), "
        f"test={ds.x_test.shape} ({len(set(ds.subj_test.tolist()))} subjects)"
    )
    print("Channel mean:", np.round(ds.mean, 4))
    print("Channel std :", np.round(ds.std, 4))
