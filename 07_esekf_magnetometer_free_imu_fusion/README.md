# Module 07: Magnetometer-Free 6-Axis Wearable IMU Orientation & Dual-IMU Knee-Joint Fusion (`ES-EKF` + ARM Cortex-M4F C++17)

[![C++17](https://img.shields.io/badge/C%2B%2B-17%20Zero--Heap-00599C.svg)]()
[![ARM Cortex-M4F](https://img.shields.io/badge/ARM-Cortex--M4F%20FPU%20Verified-0091BD.svg)]()
[![Tests](https://img.shields.io/badge/pytest-16%2F16%20PASS-2ea44f.svg)]()
[![Magnetic Immunity](https://img.shields.io/badge/Ferromagnetic%20Drift-0.0000%C2%B0-0072B2.svg)]()

A rigorous, end-to-end research and bare-metal embedded implementation of **magnetometer-free 6-axis wearable IMU attitude & dual-IMU sagittal knee-flexion estimation**, benchmarking five classical and Lie-group estimators across five clinically realistic 500 Hz stress scenarios, paired with a **zero-heap header-only C++17 ES-EKF** verified under **ASan/UBSan** and cross-compiled for **ARM Cortex-M4F (`STM32G474CET6`, `arm-none-eabi-g++ 14.3.1`)**.

---

## Why Magnetometer-Free 6-Axis ES-EKF Matters in Clinical Wearables

In hospital wards, rehabilitation gyms, and smart homes, steel bed frames, wheelchairs, rebar floors, and steel doorframes distort Earth's ~45 µT geomagnetic field by **+45 to +80 µT** with steep spatial gradients between the thigh and shank. Conventional 9-axis MARG filters (`Madgwick9Axis`) suffer catastrophic heading divergence and tilt coupling (**13.73° RMSE, 63.08° peak error, 77.17° peak magnetic corruption** in our benchmark).

This module implements a **6-state Multiplicative Error-State Extended Kalman Filter (`ErrorStateEKF6Axis`)** on $\mathrm{SO}(3) \times \mathbb{R}^3$ (Joan Solà 2017 tangent-space formulation) combined with:
1. **Exact Analytical Hinge-Axis Heading Reset**: Recovers the 1-DOF sagittal knee flexion angle $\theta_k$ with **0.000000° yaw-drift leakage** even under ±225° differential heading divergence between thigh and shank IMUs.
2. **Seel et al. (2014) Magnetometer-Free Functional Hinge-Axis Identification**: Automatically learns sensor-to-segment knee flexion axes $(\mathbf{j}_T, \mathbf{j}_S)$ from raw gyroscope kinematics to eliminate 5°–10° Velcro strap mounting misalignment.
3. **Anti-Rectification Deadzone + Shock-Envelope Adaptive Covariance Gating**: Uses correlated-noise-scaled $R_0$ across normal zero-mean gait cycles (preventing half-cycle rectification bias!) while hard-gating 3–4 g tibial heel-strike impacts (`7.7%` surgical gating in S3) and tightening variance during quiet stance (ZUPT).
4. **Joseph-Form SPD Covariance & Zero-Heap FP32 C++17 Port**: Matches Python FP64 to **0.000779° RMSE** across 30,000 samples while running in **340.6 ns/step** on host and compiling to **6,120 B `.text` / 544 B SRAM** on ARM Cortex-M4F with **0 heap, 0 exception, and 0 RTTI symbols**.

---

## Repository Structure

```text
07_esekf_magnetometer_free_imu_fusion/
├── src/
│   ├── fusion_estimators.py       # 5 estimators: Complementary6Axis, Madgwick6Axis,
│   │                              # Madgwick9Axis, Mahony6Axis, ErrorStateEKF6Axis +
│   │                              # Seel (2014) hinge-axis calibration & yaw-free knee angle
│   ├── run_fusion_benchmark.py    # 5-scenario 500 Hz (60 s) exact 3D kinematics benchmark
│   └── generate_figures.py        # 4 publication-grade 300-DPI figures
├── cpp_esekf/
│   ├── include/esekf_6axis.hpp    # Header-only zero-heap C++17 EsEkf6Axis & DualImuKneeEsEkf
│   ├── tests/test_esekf_host.cpp  # ASan/UBSan parity, yaw-immunity & throughput harness
│   ├── export_parity_vectors.py   # Exports FP32 S1 & S3 streams + Python reference traces
│   ├── arm_m4f/
│   │   ├── esekf_unit.cpp         # Standalone translation unit for symbol/size audit
│   │   ├── esekf_m4f_main.cpp     # Bare-metal STM32G474 entry point
│   │   ├── startup_m4f.c          # Cortex-M4F vector table + CP10/CP11 FPU enable
│   │   ├── stm32g474_m4f.ld       # STM32G474CET6 (512 KB Flash / 128 KB SRAM) linker script
│   │   └── build_and_audit_arm.py # Live arm-none-eabi-g++ / size / nm zero-heap auditor
│   └── Makefile
├── results/
│   ├── fusion_benchmark_results.json
│   ├── fusion_benchmark_results.csv
│   ├── benchmark_traces.npz
│   └── arm_m4f_esekf_footprint.txt
├── figures/
│   ├── fig1_ferromagnetic_9axis_vs_6axis.png
│   ├── fig2_heelstrike_adaptive_gating.png
│   ├── fig3_gyro_bias_and_clock_drift.png
│   └── fig4_benchmark_summary_heatmap.png
├── tests/
│   └── test_imu_fusion.py         # 16 rigorous pytest unit, physics, ARM & C++ parity tests
├── INTERVIEW_WALKTHROUGH.md       # Deep Chinese PhD/RA interview Q&A & math derivations
├── requirements.txt
└── README.md
```

---

## Verified 5-Scenario Stress-Test Benchmark (500 Hz, 60 s = 30,000 samples/scenario)

All datasets use exact continuous-time 3D rigid-body kinematics (0–2 s quiet standing, 2–32 s Winter double-peak walking gait with ±42° corridor turns, 32–60 s 0°–90° rehabilitation squats), exact Newtonian $\mathbf{a} = \ddot{\mathbf{p}}$ linear accelerations, and ICM-42688-P sensor noise with ±2.0 °/s gyroscope biases.

### Knee Flexion Angle RMSE (°) Across All 5 Stress Scenarios

| Scenario | `Complementary6Axis` | `Madgwick6Axis` | `Madgwick9Axis` | `Mahony6Axis` | **`ErrorStateEKF6Axis` (Ours)** | Gain vs. Best Baseline |
|---|---:|---:|---:|---:|---:|---:|
| **S1: Nominal Gait & 0°–90° Squat** | 6.652° | 9.854° | 9.487° | 2.252° | **0.618°** | **3.64× lower** |
| **S2: Indoor Ferromagnetic (+45–80 µT)** | 6.652° | 9.854° | **13.729°** *(Max 63.1°)* | 2.252° | **0.618°** *(0.0000° Δ)* | **3.64× / 22.2× vs 9-axis** |
| **S3: 3–4 g Heel-Strike Shocks** | 6.643° | 18.252° | 17.730° | 4.578° | **0.930°** *(7.7% gated)* | **4.92× lower** |
| **S4: 5–10° Mounting Tilt & Soft-Tissue** | 7.729° | 8.605° | 6.965° | 4.380° | **2.736°** *(Seel hinge)* | **1.60× lower** |
| **S5: +4.17% Uncalibrated Clock Drift** | 6.745° | 10.021° | 9.727° | 2.409° | **1.492°** | **1.61× lower** |

### Auxiliary Metrics Summary (`ErrorStateEKF6Axis` vs. Baselines on S1–S5)

- **Magnetic Corruption Peak Delta `|S2 − S1|`**:
  - `Complementary6Axis` / `Madgwick6Axis` / `Mahony6Axis` / `ErrorStateEKF6Axis`: **`0.000000°`** (exact immunity)
  - `Madgwick9Axis`: **`77.165540°`** peak divergence
- **Yaw-Drift Immunity (`+135°` / `+225°` differential yaw injection)**:
  - All hinge-axis-aligned 6-axis estimators: **`0.000000°`** leakage
  - `Madgwick9Axis` (3D relative quaternion): **`101.2°–149.0°`** leakage
- **Online Gyroscope Bias Estimation (S1 final 10 s)**:
  - `ErrorStateEKF6Axis`: **0.195 °/s** (XY), **0.643 °/s** (3D) vs. `Mahony6Axis` (0.457 / 1.503 °/s) and `Madgwick`/`Complementary` (2.778 / 3.181 °/s, no bias state).
- **Hardware Clock-Drift Calibration Ablation (S5 — STM32H723 `57.29 kHz` vs `55.0 kHz` = `+4.17%` Δt analogue)**:
  - `ErrorStateEKF6Axis` uncalibrated (`+4.17% Δt`): **1.492° RMSE** vs. hardware-calibrated `Δt`: **0.618° RMSE** (**`+0.874°` / `+141.4%` degradation**), demonstrating quantitatively why accurate MCU timer-rate verification is indispensable even with an optimal Lie-group ES-EKF.

---

## Visual Verification

### 1. Indoor Ferromagnetic Anomaly: 9-Axis MARG Collapse vs. 6-Axis ES-EKF
![Ferromagnetic 9-axis vs 6-axis](figures/fig1_ferromagnetic_9axis_vs_6axis.png)

### 2. High-Dynamic 3–4 g Heel-Strike Shock Rejection (Adaptive Covariance Gating)
![Heel-strike adaptive gating](figures/fig2_heelstrike_adaptive_gating.png)

### 3. Online 3-Axis Gyro Bias Observability & +4.17% Hardware Clock-Drift Ablation
![Gyro bias and clock drift](figures/fig3_gyro_bias_and_clock_drift.png)

### 4. Multi-Scenario RMSE Heatmap & Cross-Scenario Tilt / Bias Summary
![Benchmark summary heatmap](figures/fig4_benchmark_summary_heatmap.png)

---

## Zero-Heap C++17 & Real ARM Cortex-M4F Embedded Verification

Implemented in [cpp_esekf/include/esekf_6axis.hpp](cpp_esekf/include/esekf_6axis.hpp) using fixed-size `float[6][6]` matrices, block-structured $F P F^T$, analytic 3×3 SPD cofactor inversion, and Joseph-form covariance updates (`-fno-exceptions -fno-rtti -Wall -Wextra -Werror`).

| Verification Metric | Measured Result (Verbatim Live Tool Output) |
|---|---|
| **C++17 FP32 vs. Python FP64 Parity (S1, 30,000 samples)** | **RMSE = `0.000779°`**, Max = `0.002197°`, `max(\|\|q\|\|−1) = 1.19e-7` |
| **C++17 FP32 vs. Python FP64 Parity (S3, 2,245 shock-gated)** | **RMSE = `0.002356°`**, Max = `0.005852°`, `max(\|\|q\|\|−1) = 1.19e-7` |
| **Host Throughput (`clang++ 17.0 -O2`, Apple Silicon)** | **340.6 ns/step** (2.94 MHz) single-IMU · **699.7 ns/step** dual-IMU knee |
| **Host Throughput (`-fsanitize=address,undefined`)** | **1,729.7 ns/step** single-IMU · **3,626.7 ns/step** dual-IMU (0 ASan/UBSan errors) |
| **Instance Memory (`sizeof`)** | `EsEkf6Axis = 248 B` · `DualImuKneeEsEkf = 544 B` |
| **ARM Cortex-M4F Standalone Unit (`esekf_unit.o`)** | **`.text = 6,120 B`**, **`.data = 544 B`**, **`.bss = 0 B`**, **`.init_array = 0 B`** |
| **ARM Cortex-M4F Linked Bare-Metal ELF (`STM32G474`)** | **Flash = 12,636 B** (`2.41%` of 512 KB), **SRAM = 564 B** (`0.43%` of 128 KB) |
| **Undefined Symbols (`arm-none-eabi-nm -u esekf_unit.o`)** | `atan2f`, `cosf`, `sinf`, `memset` only (**`vsqrt.f32` inlined by FPU**) |
| **Heap / Exception / RTTI Audit (`_sbrk/malloc/_Znw/__cxa`)** | **0 matches in `esekf_unit.o` · 0 matches in `esekf_m4f.elf` (PASS)** |

Full verbatim compiler, `arm-none-eabi-size`, and `arm-none-eabi-nm` outputs are archived in [results/arm_m4f_esekf_footprint.txt](results/arm_m4f_esekf_footprint.txt).

---

## Quick Reproduction

```bash
# 1. Run full 5-scenario, 5-estimator 500 Hz benchmark (generates JSON, CSV, traces)
PYTHONPATH=. python3 -m src.run_fusion_benchmark

# 2. Generate all 4 publication-grade 300-DPI figures
PYTHONPATH=. python3 src/generate_figures.py

# 3. Export FP32 parity vectors, compile & run Host C++17 ASan/UBSan parity + ARM Cortex-M4F audit
PYTHONPATH=. python3 cpp_esekf/export_parity_vectors.py
make -C cpp_esekf host
python3 cpp_esekf/arm_m4f/build_and_audit_arm.py

# 4. Run all 16 pytest verification tests
PYTHONPATH=. pytest -v tests/test_imu_fusion.py
```
