# Wearable Rehabilitation Robotics, Biosignal Decoding & Embedded Edge-AI Suite

**Author:** Guanxiong Wang — MSc Electronic Communications and Computer Engineering / BEng (Hons, 2:1) Product Design and Manufacture, University of Nottingham Ningbo China (UNNC)  
**Contact:** `sgxgw3@nottingham.edu.cn` · **Related Publication:** *Proceedings of SPIE*, Vol. 14260 (ICCVAA 2026), [`doi:10.1117/12.3117928`](https://doi.org/10.1117/12.3117928)  
**Interactive Verification Dossier (Offline-Safe GitHub Pages):** [`docs/index.html`](./docs/index.html)

---

## Overview

This monorepo contains an **8-module, end-to-end reproducible engineering and research verification suite** spanning **non-invasive biosignal decoding (EEG & sEMG)**, **40-subject lower-limb gait biomechanics & sparse wearable IMU placement**, **DeepMind MuJoCo 4.2.0 knee-exoskeleton Assist-as-Needed (AAN) impedance control**, **magnetometer-free 6-axis $SO(3)$ Error-State Kalman Filtering (ES-EKF)**, **zero-heap Embedded C++17 real-time DSP**, **mixed-signal wearable PCB & 3D/2D mechanical co-design (`KiCad 8.0.9` + `Ngspice 44.2` + `Build123d` / OpenCASCADE)**, **Static INT8 Edge-AI quantization with standalone pure-C11 ARM Cortex-M7 deployment**, and **programmatic 138-study open-world IoT intrusion-detection reproducibility auditing with analytical gateway–edge resource-budget modeling**.

Every numerical metric reported in this repository is produced directly by native simulation/compiler kernels and verified by **88/88 automated `pytest` checks**, **12/12 C++17 AddressSanitizer / UndefinedBehaviorSanitizer (`ASan/UBSan`) & Hardware-in-the-Loop (`HIL`) suites**, and **4 bare-metal ST `arm-none-eabi-gcc/g++ 14.3.1` Cortex-M4F/M7 ELF symbol audits (`0` heap / exception / RTTI symbols)**.

| Native KiCad 8 Rev 2.0 2-Layer Wearable Node | OpenCASCADE 8-Solid 3D Enclosure Cross-Section |
| :---: | :---: |
| <img src="./docs/assets/kicad_native_top.svg" alt="Rev 2.0 Wearable Dual-IMU STM32G474 Top Copper Layout" width="440"/> | <img src="./docs/assets/wearable_knee_enclosure_assembly_section_views.png" alt="Parametric Build123d 3D Knee-Brace Enclosure Cross-Section" width="440"/> |
| **40-Subject Sparse-IMU & $SO(3)$ Misalignment Study** | **MuJoCo 4.2.0 Knee Exoskeleton & 6-Axis ES-EKF** |
| <img src="./docs/assets/fig3_hugadb_sparse_imu_and_misalignment.png" alt="HuGaDB v2 Sparse IMU Placement and SO(3) Tilt Robustness" width="440"/> | <img src="./docs/assets/mujoco_exoskeleton_keyframes.png" alt="MuJoCo 4.2.0 Knee Exoskeleton Closed-Loop Simulation Keyframes" width="440"/> |

---

## Architecture & Measured Verification Summary

| Module | Engineering Scope & Toolchain | Automated Verification | Key Measured Results |
| :--- | :--- | :--- | :--- |
| **[`01_biosignal_semg_eeg_decoding`](./01_biosignal_semg_eeg_decoding/)** | Subject-independent EEG & sEMG DSP + deep decoding (`PyTorch`, `MNE`, `SciPy`, `PyWavelets`) | `pytest` **14/14 PASSED** · [Colab](./01_biosignal_semg_eeg_decoding/notebooks/colab_biosignal_eeg_semg.ipynb) | **PhysioNet EEGBCI** (20 subj, 64-ch, 5-fold `GroupKFold`): 60 Hz notch **61.98 dB**, `ShallowConvNet` **58.11% ± 4.48%** (OOF AUC 61.39%). **UCI #481 sEMG** (36 subj, 8-ch): diagnosed 961.9 Hz logger vs. 104.3 Hz BLE zero-order-hold jitter → 200 Hz intra-bout resample → `Hudgins+DWT+RF` **83.50% ± 3.68%** (AUC **97.64%**), `1D-CNN` **83.30%**. |
| **[`02_embedded_cpp17_dsp_imu`](./02_embedded_cpp17_dsp_imu/)** | Header-only zero-heap Embedded C++17 DSP & dual-IMU framing (`-fno-exceptions -fno-rtti`, `ARM GCC 14.3`) | `ASan/UBSan` **7/7 PASS** · `0` heap (`operator new` + `nm -u`) | SPSC lock-free ring buffer, 32B-aligned ping-pong DMA, FP32 & Q15 DF2T biquads, 65-tap FIR, CRC-16/CCITT framing: 50 Hz notch **96.79 dB**, FIR stopband **65.20 dB**, Q15 SNR **80.93 dB**, synthetic squat steady RMSE **0.812°** ($r = 0.9996$); bare-metal ELF **25.8 KB / 16.9 KB Flash** (Cortex-M4F / M7), **4.1 KB SRAM**. |
| **[`03_kicad_wearable_imu_pcb`](./03_kicad_wearable_imu_pcb/)** | Rev 2.0 `STM32G474` + `ICM-42688-P` 2L PCB, `Ngspice 44.2`, `Build123d` 3D/2D enclosure & G474 firmware bridge | `kicad-cli` **0 ERC / 0 DRC** · **0** B-Rep overlap · **6/6 RSS** · HIL **5/5 PASS** | `54 × 36 mm` 2L PCB (53 parts, `1,603.8 mm²` `B.Cu` GND plane, JLCPCB Gerbers/BOM/CPL/STEP); Ngspice `R16 = 1 Ω` damps `VDDA` ferrite peak **+7.86 → −0.05 dB** @ 150 kHz (−73.41 dB @ 24 MHz); `60 × 42 × 22 mm` 3D knee-brace pod (**0 FDM DFM defects**, ISO 2D DXF drawings); unified G474 C++17 firmware ELF **24.8 KB Flash / 3.5 KB SRAM** (*pending physical fabrication & bench bring-up*). |
| **[`04_edge_ai_quantization_benchmark`](./04_edge_ai_quantization_benchmark/)** | `PyTorch` → `ONNX` Static INT8 PTQ/QAT & standalone pure-C11 ARM Cortex-M7 inference kernel | `pytest` **8/8 PASSED** · **2,947/2,947 (100.00%)** ORT INT8 parity · [Colab](./04_edge_ai_quantization_benchmark/notebooks/colab_edge_ai_quantization.ipynb) | **30-subject UCI HAR** (9 unseen test subjects, 2,947 windows): `DepthwiseSepTCN` Static INT8 QDQ achieves **95.89%** accuracy (−0.07% vs. FP32) at **20.26 KB** INT8 weights; zero-heap pure-C11 kernel compiles to **34.96 KB (`35,800 B`) Flash / 9.19 KB (`9,408 B`) SRAM** on Cortex-M7 (`0` external symbols; *on-target STM32H723 `DWT->CYCCNT` cycle run pending*). |
| **[`05_sparse_imu_gait_knee_biomechanics`](./05_sparse_imu_gait_knee_biomechanics/)** | 40-subject continuous knee-flexion regression, sparse IMU / $SO(3)$ robustness & 6→2 Cross-Sensor KD (`PyTorch`, `ONNX`) | `pytest` **19/19 PASSED** · `0.0` causal future leakage · [Colab](./05_sparse_imu_gait_knee_biomechanics/notebooks/colab_sparse_imu_knee_biomechanics.ipynb) | **UCI #278** (22 subj: caught 2 SHA-256 duplicates & 20 inverted goniometers): RF **21.19° RMSE** ($r = 0.788$), strictly causal **12.13 KB INT8 DS-TCN** beats Ridge by **−4.50°** on zero-shot healthy→pathology shift. **HuGaDB v2** (18 subj, 6-IMU): 2-IMU thigh–shank retains **97.32% Macro-F1** (−1.05% vs. 6-IMU), Hybrid $SO(3)$-Aug holds **96.92%** @ 20° tilt, 6-axis magnetometer-free shows **0.00% yaw drop** (vs. −25.4% 9-axis collapse). **6→2 Cross-Sensor KD**: 14.1× compressed causal 2-IMU TCN (`8,280` params, **7.77 KB** INT8 weights) reaches **97.87% OOF Acc** / **90.34% F1 @ 20° tilt** (`+0.42%` over CE, `99.79%` INT8/FP32 top-1 parity). |
| **[`06_mujoco_knee_exoskeleton_control`](./06_mujoco_knee_exoskeleton_control/)** | Closed-loop dual-IMU knee exoskeleton impedance & AAN control (`DeepMind MuJoCo 4.2.0`) | `pytest` **27/27 PASSED** · 56 rollouts `\|τ\| ≤ 15 N·m` | 1 kHz RK4 physics + 500 Hz magnetometer-free dual-IMU estimator (`0.22°` squat / `0.52°` gait steady-state RMSE): **Assist-as-Needed (AAN)** adaptive impedance reduces `8 N·m, 80 ms` stumble peak interaction torque by **−43.2%** vs. Rigid PD (`5.28` vs. `9.30 N·m`), saves **47.0%** gait mechanical work, and degrades only `+0.09°` across `±5°` strap slip. |
| **[`07_esekf_magnetometer_free_imu_fusion`](./07_esekf_magnetometer_free_imu_fusion/)** | 6-state multiplicative $SO(3)$ ES-EKF across 5 clinical stress scenarios + ARM Cortex-M4F C++17 port | `pytest` **16/16 PASSED** · `0.00078°` Python/C++17 parity | Ranks **#1 across all 5 stress tests** (500 Hz, 60 s): **0.618°** nominal & `+80 µT` hospital steel (**0.0000° magnetic delta** vs. `13.73°` / `77.17°` peak 9-axis MARG collapse), **0.930°** under 3–4g heel-strike shocks, **1.492°** under `+4.17%` clock drift; ARM Cortex-M4F ELF **12.3 KB (`12,636 B`) Flash / 564 B SRAM** (`0` heap). |
| **[`08_open_world_iot_nids_edge_audit`](./08_open_world_iot_nids_edge_audit/)** | Programmatic 138-study open-world IoT NIDS corpus audit & analytical gateway–edge resource-budget model (`Python`, `NumPy`, `Matplotlib`) | `pytest` **4/4 PASSED** · `326/326` raw PDF parity | Bit-exact FlateDecode parser over publicly released `Table S1` (`138` primary studies × `22` columns from `Markus2025/open-world-ids-survey`): **`0/138 (0.0%)`** full reporting on 7 operational governance/recovery requirements (`A1, A2, A4, B1, D1, D3, D4`) and **`0/14`** joint-cost/rollback reporting among experimental closed loops; analytical volatile-RAM & label-delay model ($M_{\mathrm{cand}} \approx \lambda_q \Delta s_c$) quantifies **`6.34×`** (`279 KB`) and **`5.01×`** (`641 KB`) closed-loop SRAM amplification overflowing `256–512 KB` IoT gateways. |

---

## Bare-Metal ARM Cortex-M4F / Cortex-M7 Footprint Summary

All bare-metal firmware targets were cross-compiled with STMicroelectronics **`arm-none-eabi-gcc / g++ 14.3.1`** (`-O2/-O3 -Wall -Wextra -Werror -fno-exceptions -fno-rtti -ffunction-sections -fdata-sections -Wl,--gc-sections`) and audited via `arm-none-eabi-size` and `arm-none-eabi-nm` ($1\text{ KB} = 1024\text{ B}$):

| Bare-Metal Image / Subsystem | Target MCU Core | Flash (`text + data`) | Static SRAM (`data + bss`) | Heap / EH / RTTI Symbols | Audit Report |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `edsp_full_pipeline` (7 DSP + IMU modules) | Cortex-M4F (`STM32G474`) | `26,464 B` (25.84 KB) | `4,220 B` (4.12 KB) | `0` | [`arm_baremetal_footprint_report.txt`](./02_embedded_cpp17_dsp_imu/results/arm_baremetal_footprint_report.txt) |
| `edsp_full_pipeline` (7 DSP + IMU modules) | Cortex-M7 (`STM32H723`) | `17,312 B` (16.91 KB) | `4,220 B` (4.12 KB) | `0` | [`arm_baremetal_footprint_report.txt`](./02_embedded_cpp17_dsp_imu/results/arm_baremetal_footprint_report.txt) |
| `stm32g474_wearable_node.elf` (Rev 2.0 bridge) | Cortex-M4F (`STM32G474`) | `25,400 B` (24.80 KB) | `3,548 B` (3.46 KB) | `0` | [`stm32g474_firmware_audit.txt`](./03_kicad_wearable_imu_pcb/firmware_stm32g474/results/stm32g474_firmware_audit.txt) |
| `stm32h723_tcn_int8_kernel_only.elf` (Pure C11) | Cortex-M7 (`STM32H723`) | `35,800 B` (34.96 KB) | `9,408 B` (9.19 KB) | `0` | [`arm_cortex_m7_footprint_report.txt`](./04_edge_ai_quantization_benchmark/results/arm_cortex_m7_footprint_report.txt) |
| `esekf_m4f.elf` (6-Axis $SO(3)$ ES-EKF) | Cortex-M4F (`STM32G474`) | `12,636 B` (12.34 KB) | `564 B` (0.55 KB) | `0` | [`arm_m4f_esekf_footprint.txt`](./07_esekf_magnetometer_free_imu_fusion/results/arm_m4f_esekf_footprint.txt) |

---

## Scientific & Hardware Verification Ledger

To uphold strict experimental transparency, this repository explicitly separates **completed native-kernel / bench verifications** from **scheduled physical hardware steps**:

- **Verified on Native Kernels & Automated Suites:**
  - Open-access human datasets in Modules 01, 04, and 05 (**PhysioNet EEGBCI**, **UCI #481 sEMG**, **UCI HAR**, **UCI #278 Lower-Limb Gait/sEMG**, **HuGaDB v2**) are evaluated strictly under subject-independent `GroupKFold` or official unseen-subject splits (`0` window overlap leakage across subjects).
  - Module 03 PCB and mechanical files pass native **`kicad-cli 8.0.9` ERC/DRC**, native **`Ngspice 44.2`** AC/transient circuit verification, **OpenCASCADE** 8-solid B-Rep interference checks (`0.0 mm³` overlap), per-part **FDM DFM** checks (`0` defects), and **6/6 RSS** $3\sigma$ mechanical tolerance stack-up loops.
  - Module 06 uses the real **DeepMind MuJoCo 4.2.0** physics engine (1 kHz RK4 integration) rather than simplified kinematic curves.
- **Pending Physical Fabrication & On-Target Cycle Profiling:**
  - **Rev 2.0 PCB & 3D Enclosure Bring-Up:** JLCPCB Gerbers, BOM, CPL, and watertight STLs in [`03_kicad_wearable_imu_pcb/`](./03_kicad_wearable_imu_pcb/) are release-ready; physical SMT board assembly, 3D-printed fit check, SWD flashing, and oscilloscope rail verification follow [`BRINGUP_CHECKLIST.md`](./03_kicad_wearable_imu_pcb/BRINGUP_CHECKLIST.md).
  - **Physical STM32H723 Cycle Timing:** While static Cortex-M7 Flash/SRAM footprints and 100.00% host C11-vs-ONNX Runtime INT8 bit-exactness are verified, all 54 physical MCU cycle/latency cells in [`STM32H723_HARDWARE_BENCHMARK_TEMPLATE.csv`](./04_edge_ai_quantization_benchmark/results/STM32H723_HARDWARE_BENCHMARK_TEMPLATE.csv) remain explicitly marked `PENDING_STM32H723_HARDWARE_RUN` until measured on hardware via `DWT->CYCCNT`.

---

## Quickstart & Reproducibility

### 1. Run Embedded C++17 Zero-Heap & Firmware HIL Suites
```bash
# Module 02: 7/7 ASan+UBSan suites, runtime operator-new hook, and static nm -u 0-heap audit
cd 02_embedded_cpp17_dsp_imu && make clean && make test && cd ..

# Module 03: 5/5 Rev 2.0 STM32G474 firmware bridge HIL suite (2,000 CRC-16 frames + 50 Hz DMA notch)
cd 03_kicad_wearable_imu_pcb/firmware_stm32g474 && make clean && make test && cd ../..
```

### 2. Run All 88 Python Unit & Parity Tests
```bash
pip install numpy scipy scikit-learn matplotlib PyWavelets mne torch onnx onnxruntime mujoco pytest nbformat
for mod in 01_biosignal_semg_eeg_decoding \
           04_edge_ai_quantization_benchmark \
           05_sparse_imu_gait_knee_biomechanics \
           06_mujoco_knee_exoskeleton_control \
           07_esekf_magnetometer_free_imu_fusion \
           08_open_world_iot_nids_edge_audit; do
  pytest -q "$mod/tests"
done
```

### 3. Explore Interactive Simulators & 19-Figure Evidence Dossier
Open [`docs/index.html`](./docs/index.html) directly in any modern browser (100% offline, zero external CDNs) to interact with the **Live `VDDA` Ferrite Resonance Bode Simulator**, **Dual-IMU / 6-Axis $SO(3)$ Ferromagnetic Stress Simulator**, **19-Figure Verification Gallery**, and **6/6 RSS Tolerance & ARM ELF Tables**.

---

## License & Citation

Released under the [MIT License](./LICENSE). Citation metadata is provided in [`CITATION.cff`](./CITATION.cff).
