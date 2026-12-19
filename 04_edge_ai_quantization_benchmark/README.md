# Wearable IMU Edge AI Quantization & Cortex-M7 Profiler Benchmark

**End-to-End Reproducible PyTorch → ONNX (`opset=17`, BN-Fused) → Static INT8 PTQ / QAT (`QDQ`) → ARM Cortex-M7 (STM32H723) Deployment Pipeline**

Evaluated on the real **30-subject UCI Human Activity Recognition (HAR)** wearable IMU benchmark (official subject-independent split: **21 training subjects [7,352 windows]** → **9 unseen test subjects [2,947 windows]**, `9 inertial channels × 128 samples @ 50 Hz`, 6 locomotion/posture classes), with turnkey drop-in support for custom wearable sensors such as a **dual-IMU smart knee brace (`12 channels × 128 samples`)**.

> **Strict Measurement Integrity Policy (Zero Fabricated MCU Numbers)**
> - Every **PC / PyTorch / ONNX Runtime** metric reported below (test accuracy, Macro-F1, exact Δ% quantization drop, logit error, `.onnx` file size, analytical MACs/weight KB/lower-bound peak activation SRAM, and host ARM64 ONNX Runtime latency) is **100% real and measured** from running `python -m src.run_quantization_benchmark` (source of truth: [`results/quantization_benchmark.json`](results/quantization_benchmark.json)).
> - The **real ARM Cortex-M7 compiled Flash & Static SRAM footprint** in Section 3.5 is **100% real and measured** directly via **STMicroelectronics `arm-none-eabi-gcc 14.3.1` + `arm-none-eabi-size` + `arm-none-eabi-nm`** on our standalone pure-C INT8 reference kernel (`stm32_deploy/c_int8_kernel/`; source of truth: [`results/arm_cortex_m7_footprint_report.json`](results/arm_cortex_m7_footprint_report.json)).
> - All **physical STM32H723 board wall-clock timing & STEdgeAI on-target** columns (`Cycles_DWT_CYCCNT`, `Board_Latency_ms`, `STEdgeAI_Measured_Flash_KB`, `STEdgeAI_Measured_RAM_KB`, `OnTarget_Top1_Match_10Vec`) remain explicitly **`PENDING_STM32H723_HARDWARE_RUN`** in [`results/STM32H723_HARDWARE_BENCHMARK_TEMPLATE.csv`](results/STM32H723_HARDWARE_BENCHMARK_TEMPLATE.csv) until the physical Nucleo-H723ZG / STM32H723 board is flashed with the included `DWT->CYCCNT` C harness.

---

## 1. Benchmark Results (Real UCI HAR — 9 Unseen Human Subjects, 2,947 Windows)

All models use **strictly train-only per-channel z-score standardization** (21 training subjects, zero test leakage; exported to [`results/norm_stats.json`](results/norm_stats.json) and [`stm32_deploy/inc/norm_stats.h`](stm32_deploy/inc/norm_stats.h)), explicit mathematical `Conv1d + BatchNorm1d` folding prior to ONNX export, static `[1, 9, 128]` tensor shapes for STEdgeAI compatibility, and Static INT8 `QDQ` quantization (`QuantType.QInt8` per-channel symmetric weights + `QuantType.QInt8` per-tensor asymmetric activations) calibrated on **256 class-stratified real training windows**.

| Model | Variant | Params | Analytical Weights (KB) | ONNX File (KB) | Analytical MACs | Peak Act. Est.* (KB) | Test Acc (%) | Δ Acc vs FP32 | Test Macro-F1 (%) | Mean \|ΔLogit\| | Host ORT ARM64 (ms)† | STM32H723 Board Latency (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **UltraTiny1DCNN** | `FP32` | 6,966 | 27.21 | 29.47 | 153,792 | 8.50 | 93.89% | 0.00% | 93.99% | 0.0000 | 0.0105 | `PENDING_STM32H723_HARDWARE_RUN` |
| **UltraTiny1DCNN** | `PTQ-INT8` | 6,966 | 6.80 | 18.73 | 153,792 | 2.12 | 93.72% | -0.17% | 93.82% | 0.0226 | 0.0098 | `PENDING_STM32H723_HARDWARE_RUN` |
| **UltraTiny1DCNN** | `QAT-INT8` | 6,966 | 6.80 | 18.73 | 153,792 | 2.12 | 93.79% | -0.10% | 93.86% | 0.0261 | 0.0089 | `PENDING_STM32H723_HARDWARE_RUN` |
| **DepthwiseSepTCN** | `FP32` | 20,742 | 81.02 | 86.18 | 713,600 | 36.00 | **95.96%** | 0.00% | **95.96%** | 0.0000 | 0.0519 | `PENDING_STM32H723_HARDWARE_RUN` |
| **DepthwiseSepTCN** | `PTQ-INT8` 🏆 | 20,742 | **20.26** | 54.66 | **713,600** | 9.00 | **95.89%** | **-0.07%** | **95.89%** | 0.0592 | 0.0382 | `PENDING_STM32H723_HARDWARE_RUN` |
| **DepthwiseSepTCN** | `QAT-INT8` | 20,742 | 20.26 | 54.67 | 713,600 | 9.00 | 95.45% | -0.51% | 95.46% | 0.0551 | 0.0328 | `PENDING_STM32H723_HARDWARE_RUN` |
| **CompactRes1DCNN** | `FP32` | 58,390 | 228.09 | 232.19 | 1,841,536 | 24.00 | 92.77% | 0.00% | 92.82% | 0.0000 | 0.0547 | `PENDING_STM32H723_HARDWARE_RUN` |
| **CompactRes1DCNN** | `PTQ-INT8` | 58,390 | 57.02 | 84.19 | 1,841,536 | 6.00 | 92.87% | +0.10% | 92.91% | 0.0244 | 0.0370 | `PENDING_STM32H723_HARDWARE_RUN` |
| **CompactRes1DCNN** | `QAT-INT8` | 58,390 | 57.02 | 84.19 | 1,841,536 | 6.00 | 92.16% | -0.61% | 92.19% | 0.0350 | 0.0369 | `PENDING_STM32H723_HARDWARE_RUN` |

*\*Analytical lower-bound peak activation tensor-pair SRAM under ping-pong buffering (`max_layer(sum(in_elems) + out_elems)`), BEFORE STEdgeAI graph memory planning, CMSIS-NN `im2col` scratch buffers, and C runtime overhead. Not a physical STM32H723 measurement.*
*†Single-threaded host Apple Silicon ARM64 (`CPUExecutionProvider`) mean latency over 1,000 timed runs (after 100 warmup runs).*

### Key Engineering Takeaways

1. **Clear Pareto Winner (`DepthwiseSepTCN PTQ-INT8`)**: Reaches **95.89% unseen-subject accuracy (95.89% Macro-F1)** with only **20.26 KB INT8 weights** (`22.01 KB` accounting for CMSIS-NN `int32` biases) and **0.714M MACs** — outperforming the **2.8× larger** `CompactRes1DCNN` (58,390 params, 1.842M MACs, 92.87%) by **+3.02%** while losing just **-0.07%** relative to FP32 (`95.96%`). Dilated depthwise-separable convolutions expand the temporal receptive field across the 2.56 s gait window without overfitting to the 21 training subjects.
2. **Ultra-Tight Footprint Option (`UltraTiny1DCNN QAT-INT8`)**: At **6,966 params (6.80 KB INT8 weights, 153,792 MACs, 2.12 KB analytical peak activation)**, `UltraTiny1DCNN` still achieves **93.79% accuracy**; here, STE QAT fine-tuning recovers **+0.07%** over PTQ (`93.72% → 93.79%`) and shrinks worst-case logit quantization error from `1.465` to `0.866`.
3. **Honest PTQ vs QAT Behavior on Small-Subject Wearable Data**: On `DepthwiseSepTCN`, QAT reduces mean FP32→INT8 logit quantization noise (`0.0592 → 0.0551`) and improves logit cosine similarity (`0.9976 → 0.9983`), yet because Static INT8 PTQ with per-channel symmetric weights + exact BN folding is already near-lossless (`Δ = -0.07%`), running 18 extra post-BN-fold fine-tuning epochs on only 21 subjects introduces mild cross-subject overfitting (`95.89% → 95.45%`). Similarly, `CompactRes1DCNN PTQ-INT8` gains `+0.10%` from mild INT8 weight regularization. Measuring and reporting this honestly demonstrates empirical rigor over cherry-picking.
4. **Cortex-M7 Peak SRAM Insight**: Even though `DepthwiseSepTCN` has **2.8× fewer parameters** than `CompactRes1DCNN`, its analytical lower-bound peak activation SRAM (**9.00 KB INT8** at `block1.add`) exceeds `CompactRes1DCNN` (**6.00 KB INT8** at `stage1.add`), because `block1` expands `32 → 48` channels at full `L=64` temporal resolution before pooling, holding `3 × (48 × 64) = 9,216` bytes live across the residual `Add`. Both remain well inside STM32H723ZG's 564 KB total SRAM (320 KB AXI SRAM + 128 KB DTCM).

---

## 2. Visual Diagnostics

### Footprint & Compute Pareto Frontier
![Pareto Footprint and Compute vs Accuracy](figures/pareto_footprint_vs_accuracy.png)

### FP32-vs-INT8 Logit Quantization Error & Best INT8 Confusion Matrix
![Quantization Error and Confusion Matrix](figures/quantization_error_and_cm.png)

*On 2,947 unseen-subject windows, `DepthwiseSepTCN PTQ-INT8` achieves **100.0%** recall on Walking Downstairs (420/420) and Laying (537/537), **96.2%** on Walking Upstairs, **96.1%** on Standing, **95.6%** on Walking, and **87.8%** on Sitting (with the sole primary confusion being Sitting ↔ Standing due to static waist-IMU gravity ambiguity).*

---

## 3. PyTorch → ONNX Numerical Verification & Analytical Cortex-M7 Profile

Every exported FP32 ONNX graph (`opset=17`, `do_constant_folding=True`, zero `BatchNormalization` ops) is verified across all **2,947 unseen test windows**:

| Model | BN Fusion `max_abs_err` | PyTorch vs ONNX `max_abs_err` | PyTorch vs ONNX `mean_abs_err` | Cosine Sim | Argmax Match | CMSIS-NN INT8 Wt + INT32 Bias (KB) | Peak Activation Layer (Elems) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **UltraTiny1DCNN** | `1.67e-06` | `7.15e-07` | `4.26e-08` | `1.000000` | **100.0%** | 7.10 KB | `features.0.conv` (2,176) |
| **DepthwiseSepTCN** | `4.41e-06` | `2.74e-06` | `2.17e-07` | `1.000000` | **100.0%** | 22.01 KB | `block1.add` (9,216) |
| **CompactRes1DCNN** | `1.91e-06` | `1.19e-06` | `1.16e-07` | `1.000000` | **100.0%** | 58.30 KB | `stage1.add` (6,144) |

---

## 3.5 Standalone Pure-C INT8 Kernel & Real ARM Cortex-M7 Compiled Footprint (`stm32_deploy/c_int8_kernel/`)

To verify true bare-metal deployability independently of STEdgeAI, we implemented a **standalone, zero-heap C11 integer inference kernel** (`tcn_int8_infer.c`) for the Pareto-winning **`DepthwiseSepTCN PTQ-INT8`** model using weights/biases/Q31 fixed-point multipliers exported verbatim from `exported_models/depthwisesep_tcn_int8_qdq.onnx` (`export_c_weights.py` → `depthwise_sep_tcn_weights.h`), and cross-compiled it with **STMicroelectronics `arm-none-eabi-gcc 14.3.1` (`-mcpu=cortex-m7 -mthumb -mfpu=fpv5-d16 -mfloat-abi=hard -O3 -Wall -Wextra -Werror`)**. Full verbatim audit in [`results/arm_cortex_m7_footprint_report.txt`](results/arm_cortex_m7_footprint_report.txt) & [`.json`](results/arm_cortex_m7_footprint_report.json).

### A. Host Full-Dataset Parity Across All 2,947 Real Unseen UCI HAR Windows (ASan + UBSan Clean)

| Verification Metric | Pure-C INT8 Kernel (`tcn_int8_infer.c`) | Host ONNX Runtime INT8 (`QDQ`) | Notes |
| :--- | ---: | ---: | :--- |
| **Unseen-Subject Accuracy (2,947 windows)** | **95.89%** | 95.89% | Identical accuracy (`0.00%` delta) |
| **Unseen-Subject Macro-F1 (2,947 windows)** | **95.89%** | 95.89% | Identical Macro-F1 |
| **Top-1 Prediction Agreement vs ORT INT8** | **2,947 / 2,947 (`100.00%`)** | — | Zero classification mismatches across entire test set |
| **Mean / Max `\|ΔLogit\|` vs ORT INT8** | **`0.001419` / `0.030309`** | — | Max error across 17,682 logits = exactly **1 INT8 LSB** |
| **Mean Logit Cosine Similarity vs ORT INT8** | **`0.999994`** | — | Verified under `-fsanitize=address,undefined` (`0` errors) |
| **10 Embedded `sample_test_vectors.h` Match** | **`10 / 10` (`100%`)** | `10 / 10` | `8/10` bit-identical, `2/10` within 1 LSB (`0.03031`) |

### B. Real Bare-Metal ARM Cortex-M7 (`STM32H723ZG`) Compiled Flash & SRAM Footprint

| Compiled Cortex-M7 Target (`arm-none-eabi-gcc 14.3.1 -O3`) | `.text` (B) | `.rodata` (B) | `.data` (B) | `.bss` (B) | **Total Flash** | **Total Static SRAM** | `nm` Heap Symbols | STM32H723 `DWT->CYCCNT` (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| **`tcn_int8_infer.o`** (Pure-C INT8 kernel + weights + arena) | 10,504 | 25,526 | 0 | 8,192 | **36,030 B (`35.19 KB`)** | **8,192 B (`8.00 KB`)** | **0 PASS** (`0` undef) | — |
| **`stm32h723_tcn_int8_kernel_only.elf`** (Deployable bare-metal ELF) | 10,272† | 25,528 | 0 | 9,408 | **35,800 B (`34.96 KB`, `3.41%` Flash)** | **9,408 B (`9.19 KB`, `2.87%` AXI)** | **0 PASS** (`71` syms) | `PENDING_STM32H723_HARDWARE_RUN` |
| **`stm32h723_tcn_int8_bench_harness.elf`** (Kernel + `DWT` harness + 10× FP32 test vectors) | 11,160† | 71,860‡ | 0 | 9,416 | **83,020 B (`81.07 KB`)** | **9,416 B (`9.20 KB`)** | **0 PASS** (`78` syms) | `PENDING_STM32H723_HARDWARE_RUN` |

*†Includes `64 B` `.isr_vector` + startup; `--gc-sections` strips unused FP32 boundary wrappers in the pure-quantized deployable ELF.*
*‡Includes `25,526 B` INT8 weights/biases/Q31 multipliers + `46,080 B` embedded 10-window FP32 verification fixture (`sample_test_vectors.h`).*
*`tcn_int8_infer.o` compiles with **0 undefined external symbols** (`nm -u` empty — zero `libm`, zero `libc`, zero `malloc`/`free`/`_sbrk`).*

---

## 4. Repository Structure

```text
04_edge_ai_quantization_benchmark/
├── README.md                                        # Engineering summary & exact measured tables
├── INTERVIEW_WALKTHROUGH.md                         # Deep Chinese Q&A (PTQ/QAT, QDQ, CMSIS-NN, DWT)
├── requirements.txt                                 # Python dependencies
├── src/
│   ├── uci_har_loader.py                            # Real 30-subject UCI HAR loader + C header exporter
│   ├── edge_models.py                               # UltraTiny1DCNN, DepthwiseSepTCN, CompactRes1DCNN + BN folding
│   ├── m7_profiler.py                               # Forward-hook exact MACs/FLOPs & ping-pong SRAM profiler
│   ├── qat_utils.py                                 # STE per-channel weight + per-tensor activation INT8 QAT
│   └── run_quantization_benchmark.py                # End-to-end training, ONNX export, PTQ/QAT, plots, headers
├── exported_models/                                 # 12 verified opset-17 ONNX models (FP32, PTQ, QAT-FP32, QAT-INT8)
├── results/
│   ├── norm_stats.json                              # Train-only per-channel mean/std/inv_std
│   ├── quantization_benchmark.json                  # Full telemetry, per-layer M7 profiles, confusion matrix
│   ├── quantization_benchmark.csv                   # Flat 9-row benchmark table
│   ├── arm_cortex_m7_footprint_report.{txt,json}    # Real ARM GCC 14.3 M7 Flash/SRAM + 2,947-win C parity audit
│   └── STM32H723_HARDWARE_BENCHMARK_TEMPLATE.csv    # Hardware log template (strictly PENDING_STM32H723_HARDWARE_RUN)
├── figures/
│   ├── pareto_footprint_vs_accuracy.png
│   └── quantization_error_and_cm.png
├── stm32_deploy/
│   ├── run_stedgeai.sh                              # STEdgeAI Core CLI v2.x analyze & generate automation
│   ├── c_int8_kernel/
│   │   ├── export_c_weights.py                      # Extracts INT8 weights, INT32 biases, Q31 mults from ONNX QDQ
│   │   ├── depthwise_sep_tcn_weights.h              # Auto-generated 25,526 B ROM weights/biases/Q31 header
│   │   ├── tcn_int8_infer.{h,c}                     # Standalone 0-heap pure-C11 INT8 kernel (8.00 KB static arena)
│   │   ├── host_parity_eval.c                       # ASan/UBSan host verifier (2,947 windows + 10 sample vectors)
│   │   ├── run_m7_audit_and_parity.py               # Automated 2,947-window parity + ARM GCC 14.3 M7 ELF audit
│   │   └── arm/                                     # STM32H723 linker script, startup & minimal/harness mains
│   ├── inc/
│   │   ├── norm_stats.h                             # Auto-generated C99 z-score normalization constants
│   │   └── sample_test_vectors.h                    # 10 real unseen UCI HAR test windows + host INT8 reference logits
│   └── src/
│       └── stm32h723_bench_harness.c                # Ready-to-flash Cortex-M7 DWT->CYCCNT harness (STEdgeAI & C-INT8)
├── notebooks/
│   └── colab_edge_ai_quantization.ipynb             # Turnkey Google Colab reproduction notebook
└── tests/
    └── test_edge_pipeline.py                        # Pytest suite (ONNX checks, parity, zero-fabrication guard)
```

---

## 5. Quickstart & Reproducibility

### A. Run Benchmark & Automated Verification Locally
```bash
pip install -r requirements.txt
PYTHONPATH=. python -m src.run_quantization_benchmark
PYTHONPATH=. pytest -v tests/test_edge_pipeline.py
```

### B. Run in Google Colab
Upload and execute [`notebooks/colab_edge_ai_quantization.ipynb`](notebooks/colab_edge_ai_quantization.ipynb) — zero local setup required.

### C. Deploy & Measure on Physical STM32H723ZG (Nucleo-H723ZG @ 550 MHz)
1. Preview or execute STEdgeAI Core CLI v2.x analysis & C code generation:
   ```bash
   ./stm32_deploy/run_stedgeai.sh --dry-run   # Inspect exact commands
   ./stm32_deploy/run_stedgeai.sh             # Run stedgeai analyze + generate --target stm32h7
   ```
2. Copy the generated `network.{c,h}` and `network_data.{c,h}` plus `stm32_deploy/inc/{norm_stats.h,sample_test_vectors.h}` and `stm32_deploy/src/stm32h723_bench_harness.c` into STM32CubeIDE (with I-Cache & D-Cache enabled at `550 MHz` SYSCLK).
3. Call `edge_ai_benchmark_run()` from `main.c` after UART initialization. The harness:
   - Verifies top-1 prediction & logit parity across **10 real unseen UCI HAR test windows**;
   - Executes **100 warmup + 500 timed `ai_network_run()` calls** via ARMv7E-M `CoreDebug->DEMCR` + `DWT->CYCCNT` (with Cortex-M7 `DWT->LAR = 0xC5ACCE55` unlock and `__DSB()/__ISB()` barriers);
   - Prints a ready-to-paste `CSV_ROW` to populate [`results/STM32H723_HARDWARE_BENCHMARK_TEMPLATE.csv`](results/STM32H723_HARDWARE_BENCHMARK_TEMPLATE.csv).

---

## 6. Adapting to Dual-IMU Smart Knee Brace Data `(12, 128)`

All 3 models are channel- and class-agnostic. To deploy on a dual-IMU smart knee brace (e.g., thigh 6-axis IMU + shank 6-axis IMU = **12 channels × 128 samples**):

```python
from src.edge_models import DepthwiseSepTCN, fuse_model_bn
from src.m7_profiler import profile_model_m7

model = DepthwiseSepTCN(in_channels=12, num_classes=5)  # e.g., 5 rehab exercises / gait phases
# Train with leave-one-subject-out (LOSO) split, compute train-only norm_stats, then:
fused = fuse_model_bn(model.eval())
profile = profile_model_m7(fused, "KneeBrace_DepthwiseSepTCN", input_shape=(1, 12, 128))
```

Simply swap `IMU_NUM_CHANNELS` from `9U` to `12U` (auto-exported by `save_norm_stats`) and re-run `run_stedgeai.sh` to generate STM32H723 firmware with zero changes to the C benchmark harness.
