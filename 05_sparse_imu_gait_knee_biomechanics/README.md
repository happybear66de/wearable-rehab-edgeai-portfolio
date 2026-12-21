# Sparse Wearable IMU Gait Biomechanics & Causal Continuous Knee-Angle Decoding

A reproducible, zero-leakage Python & PyTorch engineering benchmark unifying **real-time causal continuous knee joint angle regression** (4-channel lower-limb sEMG → continuous knee flexion angle) and **sparse wearable IMU gait biomechanics** (sensor-placement minimization, 3D $SO(3)$ mounting-misalignment resilience, and magnetometer-free 6-axis ferromagnetic yaw invariance), culminating in **BN-fused FP32 → Static INT8 QDQ ONNX** edge deployment verification.

> **Scope & Academic Honesty Disclosure**
> Every metric, trajectory, ablation curve, and figure in this repository is generated directly from **100% real, open-access public human datasets**:
> 1. **[UCI ML Repository #278 — *EMG dataset in Lower Limb*](https://archive.ics.uci.edu/dataset/278/emg+dataset+in+lower+limb)** (**22 real human subjects**: 11 healthy normal + 11 clinically diagnosed knee-abnormality patients; 4 lower-limb sEMG muscles + Biometrics DataLOG MWX8 knee electrogoniometer at 1000 Hz).
> 2. **[HuGaDB v2 — *Human Gait Database (Relabeled v2)*](https://github.com/romanchereshnev/HuGaDB)** (**18 real human subjects**, 364 continuous multi-activity recordings from 6 lower-limb 6-axis IMUs + 2 quadriceps EMG channels).
>
> These are **open-source benchmark reproductions** (not clinical recordings collected by the author). No human benchmark number is fabricated; all raw dataset anomalies discovered during forensic auditing are explicitly documented below.

---

## Key Engineering & Biomechanics Highlights

1. **Forensic Hardware Data Auditing (`src/download_and_audit.py`, `results/dataset_audit.json`)**:
   - **UCI #278 (66 raw TXT files → 64 unique)**: Uncovered **5 real hardware/dataset pitfalls** missed by naive pipelines:
     1. **Exact Cross-Subject File Duplication (`1N` ↔ `2N`)**: SHA-256 hashing proved `2Npie.txt == 1Npie.txt` (`14,520` rows) and `2Nsen.txt == 1Nsen.txt` (`15,300` rows) are byte-identical duplicates — silently leaking data across subjects under naive `GroupKFold`. Both duplicate copies are dropped before splitting.
     2. **Inverted Electrogoniometer Mounting Polarity (`20 / 66` files)**: Opposite-leg / inverted Biometrics SG150 goniometer placement produced negative knee flexion (`-130.0°` to `0°`, e.g., `4Npie`, `1Apie`, `9Apie`) vs positive flexion (`0°` to `+121.3°`). Anatomically grounded polarity canonicalization aligns all 22 subjects to physiological flexion (`~0°` extension → `~130°` flexion).
     3. **6-Column Schema Shift (`9 / 66` files — Subjects `A09`, `A10`, `A11`)**: Exported an extra trailing Biometrics digital-marker column (`Digitals combined = 31`).
     4. **Trailing Goniometer-Only Extrapolation Rows (`13` `N_*` files)**: `50 Hz → 1000 Hz` goniometer extrapolation left `1–21` trailing rows with blank EMG columns (`\t\t\t\t7.5`).
     5. **60 Hz Colombian Powerline Interference**: Empirical PSD confirmed strong `60 Hz` mains spikes up to `17.8×` background (`1Npie.txt`, Bogotá/Manizales 60 Hz grid), suppressed by `> 35 dB` via strictly causal `60 Hz` IIR notch (`Q = 30`).
   - **HuGaDB v2 (364 raw files → 363 valid, `1,136,842` rows)**: Programmatically detected and removed **`HuGaDB_v2_various_05_00.txt`** (corrupted static right-foot accelerometer norm = `51,861 LSB ≈ 3.17 g` vs nominal `16,384 LSB = 1.0 g`) and audited the author-documented `10×` int16 gyroscope clipping artifact across `170 / 364` files.
2. **Strictly Causal Continuous Knee-Angle Regression (`src/knee_angle_regression.py`)**:
   - Forward-only `60 Hz` notch + `20–450 Hz` 4th-order Butterworth bandpass + `3 Hz` causal envelope → `100 Hz` (`10 ms` step) causal stream (`12` channels = `3 × 4` muscles) with **zero future lookahead**.
   - Benchmarks **5 models** (`Ridge`, `RandomForest`, `Simple1DCNN`, **`CausalDepthwiseSepTCN`**, `BiGRU`), **causal window ablation** (`250 / 500 / 1000 ms` on identical aligned targets), **muscle channel-dropout ablation** (`4 → 2 → 1` muscles), and the **Healthy (`N=11`) ↔ Knee Pathology (`A=11`) 2×2 Clinical Domain-Shift Matrix** under strict zero-leakage 5-fold `GroupKFold`.
3. **Sparse Lower-Limb IMU Placement, 3D $SO(3)$ Misalignment & Magnetometer-Free 6-Axis Invariance (`src/sparse_imu_ablation.py`)**:
   - Evaluates **7 wearable sensor topologies** (`6 → 3 → 2 → 1` IMU + EMG) across `35,429` contiguous single-activity windows (18 real subjects, 6-fold `GroupKFold`, 8 active locomotion & sit-to-stand transition classes).
   - Quantifies **physical 3D $SO(3)$ mounting misalignment (`0°–20°`)** and proves analytically + empirically (`max |Δ| = 0.000e+00` at `90°` yaw!) that **Magnetometer-Free 6-Axis Gravity-Projected Features** suffer **`0.00%` degradation** across `0°–180°` indoor ferromagnetic yaw distortion where heading-dependent 9-axis proxies collapse by **`-25.40%` Macro-F1**.
4. **MCU-Ready Static INT8 QDQ ONNX Deployment (`src/export_quantized_tcn.py`)**:
   - Exact `Conv1d + BatchNorm1d` folding (`max_abs_err = 4.58e-05`), exact mathematical causality verification (`max_past_leakage = 0.0` under `+1e4` future spike), and train-only calibrated Static INT8 QDQ ONNX (`11,121` fused params, **`12.13 KB` INT8 weights**, **`534,400` MACs**, **`6.19 KB` peak activation SRAM**, **`0.0303 ms` ARM64 ORT latency**, **`r = 0.99972` FP32-vs-INT8 parity**).

---

## Repository Structure

```text
05_sparse_imu_gait_knee_biomechanics/
├── README.md
├── INTERVIEW_WALKTHROUGH.md                    # Deep Chinese RA/PhD interview prep & Q&A
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── download_and_audit.py                   # Idempotent downloader + forensic auditor (UCI #278 & HuGaDB v2)
│   ├── dsp_and_features.py                     # Causal sEMG DSP, 100 Hz stream, SO(3) rotations & mag-free 6-axis features
│   ├── models.py                               # CausalDepthwiseSepTCN (+ BN fold), Simple1DCNN, BiGRU
│   ├── knee_angle_regression.py                # 22-subject UCI #278 benchmark + window, channel & cohort-shift ablations
│   ├── sparse_imu_ablation.py                  # 18-subject HuGaDB v2 placement, SO(3) misalignment & yaw invariance
│   ├── cross_sensor_kd_benchmark.py            # 6-IMU -> 2-IMU strictly-causal Cross-Sensor KD + Static INT8 QDQ ONNX
│   ├── export_quantized_tcn.py                 # BN-fused FP32 + Static INT8 QDQ ONNX export, causality & latency profiler
│   └── plot_figures.py                         # Generates publication-grade 300-DPI figures (fig1-fig4)
├── exported_models/
│   ├── causal_tcn_knee_fp32.onnx               # Opset-17 BN-fused FP32 ONNX (55.83 KB, zero BN ops)
│   ├── causal_tcn_knee_int8_qdq.onnx           # Static INT8 QDQ ONNX (53.32 KB, 12.13 KB analytical INT8 weights)
│   ├── hugadb_2imu_kd_student_fp32.onnx        # BN-fused 2-IMU KD Student FP32 ONNX (38.48 KB)
│   ├── hugadb_2imu_kd_student_int8_qdq.onnx    # Per-channel Static INT8 QDQ KD Student (35.58 KB, 7.77 KB weights)
│   └── onnx_parity_report.json                 # Exact BN-fold, PyTorch->ONNX, FP32->INT8, causality & latency telemetry
├── results/
│   ├── dataset_audit.json                      # Complete forensic audit of 66 UCI #278 + 364 HuGaDB v2 files
│   ├── knee_regression_benchmark.json / .csv   # Per-fold, per-subject, per-task & per-cohort UCI #278 metrics
│   ├── knee_ablations.json                     # Window (250/500/1000 ms), channel dropout & Healthy<->Pathology shift
│   ├── sparse_imu_ablation.json / .csv         # HuGaDB placement, confusion matrices, SO(3) & ferromagnetic yaw sweeps
│   └── cross_sensor_kd_benchmark.json / .csv   # 6-fold 6-IMU Teacher -> 2-IMU Causal Student KD + INT8 parity report
├── figures/
│   ├── fig1_uci278_audit_and_trajectories.png
│   ├── fig2_knee_model_and_ablations.png
│   ├── fig3_hugadb_sparse_imu_and_misalignment.png
│   ├── fig4_causal_tcn_quantization_and_latency.png
│   └── fig5_cross_sensor_kd_distillation.png
├── notebooks/
│   └── colab_sparse_imu_knee_biomechanics.ipynb # Validated Google Colab GPU reproduction notebook
└── tests/
    └── test_biomechanics_pipeline.py           # 19/19 passing pytest unit & integrity tests
```

---

## Benchmark A: Continuous Knee-Angle Regression on UCI #278 (22 Subjects)

### Experimental Setup
- **Dataset**: 22 real human subjects (`11` Healthy `N01..N11` + `11` Knee Abnormality `A01..A11`), `64` unique deduplicated recordings across 3 exercises (`sen` seated leg extension, `pie` standing knee flexion, `mar` level gait), `12,346` causally aligned `500 ms` windows (`100 ms` stride, `min_start_ms = 1000 ms`).
- **Validation**: **5-Fold Subject-Independent `GroupKFold`** (`assert set(train_subjs).isdisjoint(set(test_subjs))` on every fold; per-channel normalizers fit strictly on training subjects only).

### 1. Five-Model Cross-Subject Comparison (`results/knee_regression_benchmark.csv`)

| Model | Strictly Causal? | Trainable Params | Fold RMSE (°) | Fold MAE (°) | Fold Pearson *r* | Fold *R*² | Seated Ext *r* (`sen`) | Standing Flex *r* (`pie`) | Level Gait *r* (`mar`) | Healthy OOF RMSE (°) | Pathology OOF RMSE (°) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Ridge` (Multi-bin TD) | Yes | N/A | 24.08 ± 1.98 | 19.93 ± 1.66 | 0.743 ± 0.052 | 0.495 | 0.696 | 0.753 | 0.277 | 20.81 | 25.72 |
| **`RandomForest`** (Multi-bin + Ratio) | Yes | N/A | **21.19 ± 2.08** | 16.63 ± 1.88 | **0.788 ± 0.053** | **0.607** | **0.766** | 0.804 | 0.332 | 18.85 | **22.42** |
| `Simple1DCNN` | No | 28,929 | 22.52 ± 2.35 | 16.78 ± 1.53 | 0.761 ± 0.053 | 0.557 | 0.730 | 0.765 | **0.395** | 19.23 | 24.20 |
| **`CausalDepthwiseSepTCN`** 🏆 *(Edge)* | **Yes** | **11,473** | 22.71 ± 2.47 | **16.48 ± 1.63** | 0.771 ± 0.048 | 0.550 | 0.706 | 0.798 | 0.364 | 19.49 | 24.41 |
| `BiGRU` (2-Layer Non-Causal) | No | 53,441 | 21.80 ± 2.52 | **15.92 ± 1.74** | 0.780 ± 0.054 | 0.584 | 0.724 | **0.814** | 0.385 | **18.72** | 23.41 |

![UCI #278 Forensic Audit and Unseen Continuous Knee-Angle Tracking](figures/fig1_uci278_audit_and_trajectories.png)

### 2. Causal Window Length, Muscle Channel Dropout & Clinical Domain Shift (`results/knee_ablations.json`)

| Ablation Axis | Configuration | Fold RMSE (°) | Fold MAE (°) | Fold Pearson *r* | Fold *R*² | Key Biomechanical Takeaway |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Causal Window** *(Causal DS-TCN, aligned targets)* | `250 ms` (`25` frames) | 23.10 ± 1.79 | 16.85 | 0.753 | 0.535 | Short horizon misses slow extension/swing build-up |
| | **`500 ms`** (`50` frames) | 22.71 ± 2.47 | **16.48** | **0.771** | 0.550 | **Pareto sweet spot**: matches 1000 ms *r* at 0.5× SRAM/MACs |
| | `1000 ms` (`100` frames) | **22.49 ± 2.15** | 16.52 | **0.771** | **0.559** | Marginal `-0.22°` gain; Ridge gait `mar_r` climbs `0.162 → 0.371` |
| **Channel Dropout** *(Causal DS-TCN, 500 ms)* | `4-ch` (`RF+BF+VM+ST`) | **22.71 ± 2.47** | **16.48** | **0.771** | **0.550** | Full agonist + antagonist bilateral muscle coverage |
| | **`2-ch` Agonist/Antag (`RF+BF`)** | **22.87 ± 2.84** | 17.05 | 0.755 | 0.540 | **Only `+0.16°` penalty for 50% fewer electrodes!** (`sen_r=0.726`, `pie_r=0.771`) |
| | `2-ch` Quad Only (`RF+VM`) | 27.04 ± 2.25 | 20.52 | 0.657 | 0.358 | Blind during hamstring-driven standing flexion (`pie_r: 0.798 → 0.605`) |
| | `1-ch` Quad (`RF` only) | 29.46 ± 2.24 | 23.05 | 0.568 | 0.243 | Severe multi-task loss (`mar_r = 0.115`) |
| | `1-ch` Hamstring (`BF` only) | 27.08 ± 2.18 | 20.69 | 0.627 | 0.362 | Mirror anatomy: blind on seated extension (`sen_r: 0.706 → 0.397`) |
| **Clinical Domain Shift** *(Causal DS-TCN)* | `Healthy (11) → Healthy (11)` *(5-fold)* | **20.74** | 16.29 | **0.797** | **0.612** | Clean healthy neuromuscular baseline |
| | **`Healthy (11) → Pathology (11)`** *(0-shot)* | **24.39** | **17.72** | **0.758** | **0.494** | TCN beats Ridge (`28.89°`, `r=0.659`) by **`-4.50°` RMSE** under clinical shift |
| | `Pathology (11) → Healthy (11)` *(0-shot)* | 20.81 | **15.78** | 0.790 | 0.610 | Pathology-trained features transfer cleanly back to healthy kinematics |
| | `Pathology (11) → Pathology (11)` *(5-fold)* | 26.02 | 18.99 | 0.674 | 0.424 | High inter-patient diagnostic heterogeneity inflates small-N variance |

![Continuous Knee-Angle Regression Models and Clinical Generalization Ablations](figures/fig2_knee_model_and_ablations.png)

---

## Benchmark B: Sparse Lower-Limb IMU Placement, 3D *SO*(3) Misalignment & Ferromagnetic Yaw Robustness on HuGaDB v2 (18 Subjects)

### Experimental Setup
- **Dataset**: 18 real subjects (`363` valid files after excluding corrupted `HuGaDB_v2_various_05_00.txt`), **`35,429` contiguous single-activity windows** (`48` samples ≈ `0.82 s`, `50%` overlap) spanning **8 active locomotion & postural-transition classes** (`Walking`, `Running`, `Stairs Up`, `Stairs Down`, `Sitting`, `Sitting Down`, `Standing Up`, `Standing`).
- **Validation**: **6-Fold Subject-Independent `GroupKFold`** (`15` train → `3` unseen test subjects per fold).

### 1. Sparse Lower-Limb Sensor Placement Ablation (`results/sparse_imu_ablation.csv`)

| Sensor Configuration | IMUs | Raw Channels | Fold Accuracy (%) | Fold Macro-F1 (%) | OOF Macro-F1 (%) | Biomechanical Insight |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| **`6_IMU_Bilateral_Full`** (`RF+RS+RT+LF+LS+LT`) | 6 | 36 | **98.39 ± 1.02** | **98.37 ± 0.97** | **98.38** | Full bilateral lower-limb reference ceiling |
| `3_IMU_Unilateral_RightLeg` (`RF+RS+RT`) | 3 | 18 | 97.79 ± 1.03 | 97.73 ± 1.18 | 97.73 | `-0.64%` F1 with 50% fewer sensors |
| **`2_IMU_Knee_Thigh_Shank`** (`RT+RS`) 🏆 | **2** | **12** | **97.29 ± 1.17** | **97.32 ± 1.33** | **97.32** | **Smart knee-brace Pareto sweet spot**: `-1.05%` F1 for `-67%` IMUs |
| `2_IMU_Plus_2_EMG` (`RT+RS + 2 Quad EMG`) | 2 + 2 | 14 | 97.19 ± 1.24 | 97.27 ± 1.36 | 97.26 | Low-rate 60 Hz 8-bit EMG adds no gain over 2-IMU kinematics for steady HAR |
| **`1_IMU_Thigh_Only`** (`RT`) | **1** | **6** | **96.56 ± 0.73** | **96.69 ± 0.87** | **96.77** | Best single sensor (`+8.87%` over shank): ~80° pitch change separates sit vs stand |
| `1_IMU_Shank_Only` (`RS`) | 1 | 6 | 92.98 ± 2.57 | 87.82 ± 4.23 | 87.94 | Vertical-orientation ambiguity between static Sitting & Standing |
| `1_IMU_Foot_Only` (`RF`) | 1 | 6 | 88.16 ± 2.59 | 78.66 ± 4.01 | 79.18 | Weakest postural separability on static/transition classes |

### 2. 3D *SO*(3) Mounting Misalignment (`0° → 20°`) & Indoor Ferromagnetic Yaw (`0° → 180°`)

| Stress Test (Unseen Test Subjects, 6-Fold OOF Macro-F1 %) | Strategy | `0°` | `5°` | `10°` | `15°` | `20°` | `Δ` (`20°` vs `0°`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **3D *SO*(3) Misalignment — 2-IMU Knee (`RT+RS`)** | `Raw 3-Axis (No Aug)` | 97.20 | 96.69 | 96.67 | 94.09 | 91.89 | -5.31% |
| | `Raw 3-Axis + SO(3) Aug (±15°)` | 97.41 | 97.26 | 97.20 | 95.83 | 95.76 | -1.65% |
| | `Gravity-Projected SO(3)-Invariant 6-Axis` | 93.94 | 93.94 | 93.94 | 93.94 | 93.94 | **0.00%** |
| | **`Hybrid SO(3)-Aug (3-Axis + Invariant)`** 🏆 | **97.58** | **97.54** | **97.57** | **97.32** | **96.92** | **-0.66%** |
| **3D *SO*(3) Misalignment — 1-IMU Shank (`RS`)** | `Raw 3-Axis (No Aug)` | 86.54 | 84.72 | 81.87 | 79.34 | 72.18 | -14.36% |
| | `Raw 3-Axis + SO(3) Aug (±15°)` | 86.64 | 86.02 | 84.42 | 83.45 | 79.08 | -7.56% |
| | `Gravity-Projected SO(3)-Invariant 6-Axis` | 81.76 | 81.76 | 81.76 | 81.76 | 81.76 | **0.00%** |
| | **`Hybrid SO(3)-Aug (3-Axis + Invariant)`** 🏆 | **87.94** | **87.28** | **86.23** | **85.59** | **84.72** | **-3.22%** |

| Indoor Ferromagnetic Yaw Sweep (`2-IMU RT+RS`, OOF Macro-F1 %) | `0°` | `15°` | `30°` | `45°` | `60°` | `90°` | `180°` | Worst `Δ` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Heading-Dependent 9-Axis Proxy` | 94.79 | 94.48 | 93.60 | 91.11 | 86.31 | **69.39** | 70.51 | **-25.40%** |
| **`Magnetometer-Free 6-Axis` (`max |Δfeat| = 0.000e+00`)** 🏆 | **93.82** | **93.82** | **93.82** | **93.82** | **93.82** | **93.82** | **93.82** | **0.00%** |

![HuGaDB v2 Sparse IMU Placement, 3D SO(3) Misalignment and Magnetometer-Free Yaw Invariance](figures/fig3_hugadb_sparse_imu_and_misalignment.png)

---

## Benchmark C: Cross-Sensor Knowledge Distillation (6-IMU Teacher → Strictly-Causal 2-IMU Edge Student)

Under the identical 6-fold subject-independent `GroupKFold` split on real 18-subject HuGaDB v2 (`35,429` contiguous windows, 8 locomotion classes; `src/cross_sensor_kd_benchmark.py`, `results/cross_sensor_kd_benchmark.json`), we evaluate transferring bilateral 6-IMU (`36`-ch) knowledge into a **14.1× smaller**, strictly causal (`0.0` future leakage) magnetometer-free 2-IMU (`12`-ch, right thigh + shank) `DepthwiseSepTCN` edge student via Hinton logit KL + cosine penultimate-feature distillation (`T = 3.0`), tested under both `0°` nominal and fixed `20°` 3D $SO(3)$ mounting tilt:

| Model | IMUs (Ch) | Params (Compression) | Nominal `0°` OOF Acc / Macro-F1 (%) | `20°` $SO(3)$ Tilt OOF Acc / Macro-F1 (%) | Key Takeaway |
| :--- | :---: | ---: | :---: | :---: | :--- |
| `Full6IMUTeacherTCN` | 6 (36) | 116,808 (1.0×) | 96.31 / 96.26 | — *(nominal ref)* | Un-augmented bilateral multi-sensor teacher |
| `Causal2IMUStudent` (Standalone CE) | 2 (12) | 8,280 (**14.1×**) | 97.79 / **97.38** | 93.50 / 89.92 | Strictly causal 2-IMU student w/ `±15°` $SO(3)$ aug beats 6-IMU teacher nominally |
| **`Causal2IMUStudent` (+6→2 KD)** | **2 (12)** | **8,280 (14.1×)** | **97.87** / 97.07 (`-0.31%`) | **94.14** (`+0.64%`) / **90.34** (`+0.42%`) | Gains at `20°` tilt (up to **`+9.28%`** on Fold 4), but mixed across folds (`3/6` wins) because the teacher itself lacks $SO(3)$ augmentation |

- **Per-Channel Static INT8 QDQ Export (`exported_models/hugadb_2imu_kd_student_int8_qdq.onnx`)**: After BN folding (`7,960` fused params, **`7.77 KB` theoretical INT8 weights**, `35.58 KB` ONNX file, `max_future_leakage = 0.0`, PyTorch↔ORT FP32 max error `3.99e-6`), stratified 512-window train-only calibration + CMSIS-NN per-channel symmetric weight quantization achieves **`97.59%` Fold-0 unseen Macro-F1** (`+0.33%` vs. `97.27%` FP32, **`97.84%` accuracy**, **`99.79%` FP32-vs-INT8 top-1 agreement**), overcoming a `-17.14%` collapse observed under naive per-tensor / unshuffled calibration.

![Cross-Sensor 6-IMU to 2-IMU Knowledge Distillation and Per-Fold Generalization](figures/fig5_cross_sensor_kd_distillation.png)

---

## Edge Deployment Verification: Causal DS-TCN FP32 → Static INT8 QDQ ONNX

Fold-0 `CausalDepthwiseSepTCN` (`input = [1, 12, 50]`, `100 Hz` real-time exoskeleton control loop, `610 ms` causal receptive field) was mathematically BN-folded (`max_abs_err = 4.58e-05`), exported to opset-17 ONNX (zero `BatchNormalization` ops), and statically quantized (`QDQ`, per-channel symmetric `QInt8` weights + per-tensor asymmetric `QInt8` activations) using **256 Fold-0 training windows only** (`exported_models/onnx_parity_report.json`):

| Variant | Fused Params | Analytical Weights | ONNX File | Analytical MACs | Peak Act. SRAM* | Fold-0 Unseen RMSE (°) | Fold-0 Unseen *r* | FP32 vs INT8 Mean \|Δ\| / *r* | Host ARM64 ORT Latency† |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BN-Fused FP32` | 11,121 | 43.44 KB | 55.83 KB | 534,400 | 24.75 KB | 24.33° | 0.7929 | `0.000°` / `1.00000` | 0.0352 ms (35.2 μs) |
| **`Static INT8 QDQ`** 🏆 | **11,121** | **12.13 KB** | **53.32 KB** | **534,400** | **6.19 KB** | **24.23° (`-0.10°`)** | **0.7945** | **`0.512°` / `0.99972`** | **0.0303 ms (30.3 μs)** |

*\*Analytical ping-pong activation tensor lower bound (`6,336` elements at `blocks.1.dw.conv`); excludes MCU runtime/im2col scratch overhead.*
*†Single-threaded host Apple Silicon ARM64 (`CPUExecutionProvider`) mean latency over 1,000 timed runs after 100 warmups. PyTorch vs FP32 ONNX `max_abs_err = 3.05e-05°`; strict causality proof `max_past_leakage = 0.0e+00` under `+1e4` future perturbation.*

![Causal DepthwiseSepTCN Causality Proof, Static INT8 QDQ Parity, and MCU Footprint](figures/fig4_causal_tcn_quantization_and_latency.png)

---

## Quickstart & Reproduction

```bash
# 1. Install dependencies (Python 3.9+)
pip install -r requirements.txt

# 2. Download & forensically audit UCI #278 + HuGaDB v2 (caches raw data outside repo)
python -m src.download_and_audit --data-dir /tmp/gait_data --out-dir .

# 3. Run UCI #278 22-subject continuous knee-angle benchmark & ablations
python -m src.knee_angle_regression --data-dir /tmp/gait_data --out-dir . --stride-ms 100 --epochs 22 --seed 42

# 4. Run HuGaDB v2 18-subject sparse IMU placement, SO(3) misalignment & yaw invariance benchmark
python -m src.sparse_imu_ablation --data-dir /tmp/gait_data --out-dir . --seed 42

# 5. Export BN-fused FP32 + Static INT8 QDQ ONNX models & generate all 4 figures
python -m src.export_quantized_tcn --ckpt-path /tmp/gait_data/fold0_causal_tcn_ckpt.pt --out-dir .
python -m src.plot_figures --data-dir /tmp/gait_data --out-dir .

# 5b. Run 6-fold 6-IMU -> 2-IMU Cross-Sensor Knowledge Distillation + Static INT8 QDQ export
python -m src.cross_sensor_kd_benchmark --data-dir /tmp/gait_data --out-dir . --seed 42

# 6. Run full automated unit & integrity verification suite (19/19 passing)
pytest -v tests/test_biomechanics_pipeline.py
```

See [`INTERVIEW_WALKTHROUGH.md`](INTERVIEW_WALKTHROUGH.md) for deep Chinese RA/PhD technical Q&A tailored to wearable biomechanics and rehabilitation robotics labs, and [`notebooks/colab_sparse_imu_knee_biomechanics.ipynb`](notebooks/colab_sparse_imu_knee_biomechanics.ipynb) for turnkey Google Colab execution.
