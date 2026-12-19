# MuJoCo Wearable Knee Exoskeleton Control & Magnetometer-Free Dual-IMU Estimation

A physics-grounded **DeepMind MuJoCo 4.2.0** closed-loop rehabilitation robotics benchmark integrating an anthropometric lower-limb + wearable knee exoskeleton model, a **500 Hz magnetometer-free 6-axis Dual-IMU state estimator** with kinematic lever-arm acceleration compensation, and four human-robot interaction (pHRI) control strategies (**Unassisted**, **Rigid PD**, **Fixed Impedance**, and **Assist-as-Needed [AAN] Adaptive Impedance**).

> **Verification Scope & Honesty Note:** All kinematics, dynamics, sensor telemetry, and control metrics reported in this repository are produced by **real DeepMind MuJoCo 4.2.0 multi-body physics simulation** (`RK4`, `1 kHz` physics, `500 Hz` closed-loop control/IMU estimation) with synthetic TDK ICM-42688-P sensor noise, uncalibrated gyro bias drift (`+1.8 / -1.5 deg/s`), realistic actuator lag (`5 ms` delay + `15 ms` 1st-order bandwidth + `±15 N·m` safety clamp), and configurable soft-tissue/strap slippage (`±3°–5°`) — **pending physical exoskeleton bench testing**.

---

## System Architecture

```mermaid
flowchart LR
    subgraph MJ["Real MuJoCo 4.2.0 Multi-Body Plant (RK4 @ 1 kHz)"]
        LEG["Anthropometric Leg + Brace\nThigh 7.0 kg (0.42 m)\nShank 3.2 kg (0.41 m), Foot 1.0 kg\nExo Brace + QDD Hub 0.90 kg\nKnee [0°, 130°], Viscoelastic"]
        IMU_T["Thigh Cuff IMU\n<accelerometer> + <gyro>"]
        IMU_S["Shank Cuff IMU\n<accelerometer> + <gyro>"]
        LEG --> IMU_T
        LEG --> IMU_S
    end

    subgraph SENS["Wearable Sensor Realism & 500 Hz Estimator (No Magnetometer)"]
        NOISE["ICM-42688-P Noise\nGyro Bias +1.8/-1.5 °/s\nStrap Slippage ±3.5°"]
        EST["DualImuKneeEstimator\nLever-Arm Accel Comp.\nAdaptive Accel-Gated PI Observer\nθ_k = φ_shank − φ_thigh"]
        IMU_T --> NOISE
        IMU_S --> NOISE
        NOISE --> EST
    end

    subgraph CTRL["Closed-Loop pHRI Control & Actuator Hardware"]
        REF["Biomechanical Ref\nSquat / Winter Gait / Stumble"]
        AAN["Controller (500 Hz)\nRigid PD | Fixed Imp | AAN K(t)\n±3° Deadband + Forgetting Factor"]
        ACT["Actuator Dynamics\n5 ms Pure Delay\n1st-Order Lag (τ=15 ms)\n±15 N·m Hard Safety Clamp"]
        PAT["Weakened Patient Model\n40–80% Deficit / Fatigue\n40 ms Reflex Delay + Tremor"]
        REF --> AAN
        EST --> AAN
        AAN --> ACT
        ACT -->|"exo_assist_torque"| LEG
        PAT -->|"human_muscle_torque"| LEG
    end
```

### Real MuJoCo 4.2.0 Multi-Phase Visual Keyframes

![Real MuJoCo 4.2.0 Multi-Body Knee Exoskeleton Keyframes](figures/mujoco_exoskeleton_keyframes.png)

---

## Repository Structure

```text
06_mujoco_knee_exoskeleton_control/
├── README.md                                  # Architecture, setup, verified benchmark tables
├── INTERVIEW_WALKTHROUGH.md                   # Technical Q&A & RA interview defense (CN)
├── requirements.txt                           # Python dependencies (MuJoCo, NumPy, SciPy, Matplotlib, Pytest)
├── models/
│   └── knee_exoskeleton.xml                   # Parametric anthropometric lower-limb + wearable brace MJCF
├── src/
│   ├── __init__.py
│   ├── trajectories.py                        # 0–90° squat, Winter (2009) double-peak gait, 8 N·m/80 ms stumble
│   ├── dual_imu_estimator.py                  # ICM-42688-P noise + strap slippage + 500 Hz magnetometer-free observer
│   ├── controllers.py                         # Unassisted, Rigid PD, Fixed Impedance, AAN Adaptive Impedance + actuator
│   ├── sim_runner.py                          # Real MuJoCo 1 kHz physics / 500 Hz closed-loop engine
│   ├── run_control_benchmark.py               # Runs 56-rollout matrix + strap-slip & Pareto sweeps -> JSON/CSV
│   └── generate_figures.py                    # Native MuJoCo 3D keyframes + 3 publication matplotlib figures
├── results/
│   ├── control_benchmark_results.json         # Full machine-readable benchmark, slip sweep & Pareto data
│   └── control_benchmark_results.csv          # Tabular 24-run benchmark matrix (3 tasks × 4 ctrls × 2 feedback modes)
├── figures/
│   ├── mujoco_exoskeleton_keyframes.png       # 2×4 real MuJoCo 4.2.0 3D render strip (Squat & Gait)
│   ├── fig1_tracking_and_dual_imu.png         # Squat/Gait tracking + Dual-IMU error & gyro-bias convergence
│   ├── fig2_torque_power_aan_stiffness.png    # Assist torque, AAN K(t) fatigue ramp, mechanical work & effort sharing
│   └── fig3_stumble_compliance_pareto.png     # 8 N·m / 80 ms stumble response + Compliance–Accuracy Pareto frontier
└── tests/
    └── test_exoskeleton_control.py            # 16 test functions (27 parametrized cases) verifying physics & safety
```

---

## Key Engineering Highlights

1. **Anthropometric Multi-Body MJCF Model (`models/knee_exoskeleton.xml`)**:
   - Exact sagittal coordinate convention matching Module 02 (`edsp::DualImuKneeEstimator`): `+X` anterior, `+Y` lateral, `+Z` superior, so $\theta_{\text{knee}} = \phi_{\text{shank}} - \phi_{\text{thigh}} \ge 0$ with common-mode hip pitch cancelling identically.
   - Winter (2009) 70 kg adult segment parameters: thigh `L = 0.42 m, m = 7.0 kg`, shank `L = 0.41 m, m = 3.2 kg`, foot `m = 1.0 kg`, plus `0.90 kg` carbon/Al-7075 wearable brace & coaxial QDD knee hub.
   - Anatomically bounded knee hinge (`[0°, 130°]`) with passive viscoelastic stiffness (`0.80 N·m/rad`, resting `10°`), viscous damping (`0.40 N·m·s/rad`), and reflected rotor armature (`0.025 kg·m²`).
   - Dual knee actuators (`human_muscle_torque` + `exo_assist_torque` clamped strictly to `±15.0 N·m`) and real on-body `<accelerometer>` + `<gyro>` sensors mounted on both thigh and shank brace cuffs.
2. **Magnetometer-Free 500 Hz Dual-IMU Estimator (`src/dual_imu_estimator.py`)**:
   - **Kinematic Lever-Arm Dynamic Acceleration Compensation**: subtracts centripetal ($\omega \times (\omega \times r)$), tangential ($\alpha \times r$), and rotated knee-joint transport accelerations before gravity inclinometry—reducing clean dynamic gait RMSE from `>5°` down to **`0.52°–0.56°`**!
   - **Adaptive Acceleration-Gated PI Observer**: online gyro-bias estimation converges uncalibrated `+1.8 / -1.5 deg/s` biases within `~2 s` without a magnetometer (100% immune to indoor ferromagnetic steel/motor distortion).
3. **Assist-as-Needed (AAN) Adaptive Impedance Control (`src/controllers.py`)**:
   - Error deadband `±3.0°` with exponential forgetting-factor stiffness decay (`λ = 1.8 s⁻¹`) inside the deadband to prevent patient slacking and absorb wearable strap-slippage residuals.
   - Rate-limited upward stiffness adaptation (`dK/dt ≤ 30 N·m/(rad·s)`, `K(t) ∈ [5, 44] N·m/rad`) with passivity-preserving adaptive damping $B(t) = 2\zeta\sqrt{I_{\text{eff}} K(t)}$—ramps smoothly during progressive patient fatigue while yielding compliantly under sudden `8 N·m, 80 ms` stumble impulses.

---

## Quick Start & Reproduction

```bash
# 1. Create virtual environment & install dependencies
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Run the full 56-rollout MuJoCo closed-loop benchmark -> results/control_benchmark_results.{json,csv}
python3 src/run_control_benchmark.py

# 3. Render real MuJoCo 3D keyframes & 3 publication figures -> figures/*.png
python3 src/generate_figures.py

# 4. Run the full 27-case pytest verification suite
pytest -v tests/test_exoskeleton_control.py
```

---

## Verified MuJoCo 4.2.0 Benchmark Results

All metrics below are verbatim from [`results/control_benchmark_results.json`](results/control_benchmark_results.json) (`MuJoCo 4.2.0`, `Python 3.13.18`, `RK4 1 kHz` physics, `500 Hz` control/IMU, `5 ms` delay, `15 ms` actuator time constant, `±15 N·m` safety clamp).

### 1. Closed-Loop Dual-IMU Feedback (`ICM-42688-P` Noise + `+1.8 / -1.5 °/s` Bias + `±3.5°` Strap Slip)

| Task | Controller | Tracking RMSE (°) | Max Error (°) | Dual-IMU SS RMSE (°) | Peak Exo τ (N·m) | RMS Exo τ (N·m) | Exo Work (J) | Patient Effort Red. (%) | Stumble Peak τ (N·m) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Squat Assist (0–90°)** | `Unassisted` | 13.82 | 30.53 | 1.62 | 0.00 | 0.00 | 0.00 | 0.0% | — |
| **Squat Assist (0–90°)** | `Rigid_PD` | **3.62** | **7.64** | 1.60 | 6.31 | 3.60 | 26.32 | 51.2% | — |
| **Squat Assist (0–90°)** | `Impedance_Fixed` | 6.10 | 12.13 | 1.60 | 4.87 | 2.68 | 18.43 | 37.4% | — |
| **Squat Assist (0–90°)** | `AAN_Adaptive_Impedance` | 6.33 | 10.99 | 1.61 | 5.15 | **2.58** | **16.77** | **34.7%** | — |
| **Cyclic Gait (Winter)** | `Unassisted` | 7.54 | 14.75 | 1.66 | 0.00 | 0.00 | 0.00 | 0.0% | — |
| **Cyclic Gait (Winter)** | `Rigid_PD` | **2.66** | **7.66** | 1.69 | 6.79 | 2.86 | 37.14 | 59.1% | — |
| **Cyclic Gait (Winter)** | `Impedance_Fixed` | 3.75 | 8.53 | 1.67 | 5.26 | 2.15 | 29.18 | 47.9% | — |
| **Cyclic Gait (Winter)** | `AAN_Adaptive_Impedance` | 4.53 | 8.47 | 1.66 | **3.97** | **1.50** | **19.67** | **36.5%** | — |
| **Stumble (8 N·m, 80 ms)** | `Unassisted` | 7.50 | 21.05 | 1.66 | 0.00 | 0.00 | 0.00 | 0.0% | 0.00 |
| **Stumble (8 N·m, 80 ms)** | `Rigid_PD` | **2.62** | **7.42** | 1.65 | 9.30 | 2.98 | 26.17 | 59.9% | **9.30** |
| **Stumble (8 N·m, 80 ms)** | `Impedance_Fixed` | 3.73 | 9.81 | 1.65 | 6.45 | 2.21 | 20.13 | 47.7% | 6.45 |
| **Stumble (8 N·m, 80 ms)** | `AAN_Adaptive_Impedance` | 4.54 | 12.51 | 1.65 | **5.28** | **1.55** | **13.47** | **35.7%** | **5.28** (**−43.2%**) |

### 2. Ground-Truth Encoder Upper Bound (`encoder_gt`)

| Task | Controller | Tracking RMSE (°) | Max Error (°) | Peak Exo τ (N·m) | RMS Exo τ (N·m) | Exo Work (J) | Patient Effort Red. (%) | Stumble Peak τ (N·m) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Squat Assist** | `Rigid_PD` / `Impedance_Fixed` / `AAN` | 3.38 / 6.02 / 6.41 | 6.12 / 11.37 / 11.52 | 6.46 / 5.01 / 5.27 | 3.55 / 2.64 / 2.54 | 25.60 / 17.82 / 16.03 | 51.1% / 37.0% / 33.6% | — |
| **Cyclic Gait** | `Rigid_PD` / `Impedance_Fixed` / `AAN` | 2.31 / 3.75 / 4.60 | 5.29 / 7.39 / 8.43 | 6.41 / 4.86 / 3.87 | 2.80 / 2.08 / 1.44 | 35.54 / 27.74 / 19.00 | 58.5% / 46.5% / 35.3% | — |
| **Stumble Impulse** | `Rigid_PD` / `Impedance_Fixed` / `AAN` | 2.34 / 3.76 / 4.64 | 6.10 / 9.54 / 12.10 | 9.20 / 6.42 / 5.41 | 2.89 / 2.11 / 1.47 | 24.45 / 18.78 / 12.63 | 57.7% / 45.3% / 33.9% | **9.20** / 6.42 / **5.41** |

### 3. Soft-Tissue / Strap-Slippage Robustness Sweep (`0° → ±5.0°`, Closed-Loop Dual-IMU)

| Task | Controller | `±0.0°` Slip (Track / IMU SS) | `±3.0°` Slip (Track / IMU SS) | `±5.0°` Slip (Track / IMU SS) | Degradation (`0° → ±5°`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Squat Assist** | `Rigid_PD` | 3.21° / 0.22° | 3.53° / 1.37° | 3.90° / 2.28° | +0.69° (+21.5%) |
| **Squat Assist** | `Impedance_Fixed` | 5.89° / 0.22° | 6.06° / 1.38° | 6.22° / 2.29° | +0.33° (+5.6%) |
| **Squat Assist** | `AAN_Adaptive_Impedance` | 6.21° / 0.23° | 6.31° / 1.38° | 6.40° / 2.30° | **+0.19° (+3.1%)** |
| **Cyclic Gait** | `Rigid_PD` | 2.30° / 0.56° | 2.58° / 1.47° | 2.91° / 2.32° | +0.61° (+26.5%) |
| **Cyclic Gait** | `Impedance_Fixed` | 3.66° / 0.55° | 3.73° / 1.46° | 3.84° / 2.32° | +0.18° (+4.9%) |
| **Cyclic Gait** | `AAN_Adaptive_Impedance` | 4.48° / 0.52° | 4.52° / 1.45° | 4.57° / 2.32° | **+0.09° (+2.0%)** |

### Key Takeaways & Publication Figures

1. **Tracking & Magnetometer-Free Dual-IMU Estimation**: With zero strap slip, the lever-arm compensated observer achieves **`0.22°–0.23°` SS RMSE on Squat** and **`0.52°–0.56°` SS RMSE on Gait** while converging `+1.8 / -1.5 °/s` gyro biases online with zero magnetometer.
2. **AAN Energy Efficiency & Anti-Slacking**: On Cyclic Gait, AAN cuts exoskeleton mechanical work by **47.0%** (`19.67 J` vs `37.14 J` for `Rigid_PD`) and keeps the patient actively engaged (`34.7%–36.5%` effort reduction vs `51.2%–59.1%` passive hijacking under `Rigid_PD`).
3. **Stumble Compliance & Strap-Slip Immunity**: Under an `8.0 N·m, 80 ms` mid-swing toe-catch stumble, AAN lowers peak reactive interaction torque by **43.2%** vs `Rigid_PD` (`5.28 N·m` vs `9.30 N·m`) and degrades by only **`+0.09°`** across `0° → ±5°` strap slippage.

![Trajectory Tracking and Dual-IMU Estimation](figures/fig1_tracking_and_dual_imu.png)

![Torque, Mechanical Work, Patient Effort Sharing and AAN Stiffness](figures/fig2_torque_power_aan_stiffness.png)

![External Stumble Compliance and Pareto Frontier](figures/fig3_stumble_compliance_pareto.png)

---

## Automated Verification (`pytest`)

All **27 parametrized test cases** across 16 verification functions in [`tests/test_exoskeleton_control.py`](tests/test_exoskeleton_control.py) pass cleanly (`27 passed in 12.29s`):
- MJCF anthropometry, `[0°, 130°]` anatomical joint limits, dual actuators & dual IMU sensors
- Unconstrained RK4 Hamiltonian energy conservation (`< 1e-3 J` drift over 2,000 steps) & monotonic viscoelastic energy dissipation (`dE/dt ≤ 0`)
- Exact `5 ms` actuator delay, `15 ms` 1st-order rise, and strict `|τ_exo| ≤ 15.0 N·m` hardware safety clamp across all 12 closed-loop task/controller combinations
- Online PI gyro-bias convergence (`< 0.25 °/s` error), kinematic lever-arm compensation improvement (`> 50%` RMSE drop on gait), and bounded error under `±5.0°` strap slippage
- AAN deadband forgetting-factor decay, rate-limited upward ramp, stumble peak interaction torque reduction (`> 30%` vs `Rigid_PD`), mechanical work savings (`> 35%`), and native `mujoco.Renderer` RGB verification.
