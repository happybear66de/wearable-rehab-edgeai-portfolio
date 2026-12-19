"""Export exact float32 dual-IMU sensor streams & Python ErrorStateEKF6Axis reference outputs
for C++17 host parity verification (S1 nominal & S3 high-dynamic heel-strike).
"""

from __future__ import annotations

import struct
from pathlib import Path
import numpy as np

from src.fusion_estimators import DualIMUKneeEstimator, ESEKFConfig, ErrorStateEKF6Axis
from src.run_fusion_benchmark import generate_scenario_data

MOD_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = MOD_ROOT / "cpp_esekf" / "tests" / "build"


def export_scenario(sid: str, out_path: Path) -> None:
    ds = generate_scenario_data(sid)
    # Run Python ES-EKF with nominal hinge axis [0,1,0] matching C++ DualImuKneeEsEkf::init_neutral defaults
    runner = DualIMUKneeEstimator(
        ErrorStateEKF6Axis,
        {"config": ESEKFConfig()},
        enable_functional_hinge_calib=False,
    )
    res = runner.run_sequence(
        ds.gyro_t, ds.acc_t, ds.gyro_s, ds.acc_s, ds.dt_true, neutral_samples=500
    )

    n = ds.gyro_t.shape[0]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<If", n, float(ds.dt_true)))
        f.write(np.asarray(ds.gyro_t, dtype="<f4").tobytes())
        f.write(np.asarray(ds.acc_t, dtype="<f4").tobytes())
        f.write(np.asarray(ds.gyro_s, dtype="<f4").tobytes())
        f.write(np.asarray(ds.acc_s, dtype="<f4").tobytes())
        f.write(np.asarray(res.knee_angle_deg, dtype="<f4").tobytes())
        f.write(np.asarray(res.bias_shank_dps[-1], dtype="<f4").tobytes())
    print(f"[EXPORT] {sid} -> {out_path} ({n} samples, final Py shank bias={np.round(res.bias_shank_dps[-1], 3)} dps)")


def main() -> None:
    export_scenario("S1_nominal_gait_squat", OUT_DIR / "parity_S1.bin")
    export_scenario("S3_high_dynamic_heel_strike", OUT_DIR / "parity_S3.bin")


if __name__ == "__main__":
    main()
