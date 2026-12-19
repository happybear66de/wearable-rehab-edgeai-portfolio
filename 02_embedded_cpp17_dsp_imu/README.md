# EDSP: Zero-Allocation Embedded C++17 Real-Time DSP & Dual-IMU Kinematics

A deterministic, header-only **Embedded C++17** signal processing and wearable biomechanics library built for bare-metal Cortex-M / STM32H7-class microcontrollers and real-time wearable AIoT systems.

Designed directly from hands-on STM32H723 circular-DMA DSP pipelines and dual-IMU 12-channel smart knee-brace instrumentation, this library enforces strict embedded firmware discipline: **zero dynamic heap allocation (`new`/`malloc`)**, **`-fno-exceptions -fno-rtti`**, **zero compiler warnings under `-Wall -Wextra -Werror`**, and **AddressSanitizer + UndefinedBehaviorSanitizer clean verification**.

---

## System Architecture

```mermaid
flowchart LR
    subgraph ADC["Biosignal Front-End (1 kHz sEMG/ECG)"]
        TIM["TIM6 / ADC Circular DMA"] --> PP["PingPongDmaBuffer&lt;float, 128&gt;\nHT (Ping) / TC (Pong) ISRs\n32-byte D-Cache aligned"]
        PP --> NOTCH["BiquadCascade&lt;1&gt;\n50 Hz IIR Notch (DF2T)"]
        NOTCH --> BP["BiquadCascade&lt;2&gt;\n4th-Order Butterworth BP\n20–150 Hz (DF2T)"]
        PP -.-> Q15["BiquadCascadeQ15&lt;2&gt;\nCMSIS-DSP Style DF1 Q15"]
        PP -.-> FIR["FirFilter&lt;65&gt;\nMirrored Circular Delay Line\nBlackman-Harris Window"]
    end

    subgraph IMU["Dual-IMU Knee Brace Link (200 Hz, 12-ch)"]
        UART["UART / SPI Byte Stream\n58B Frame: 0xAA 0x55 + Payload + CRC-16"] --> PARSER["ImuPacketParser\nStreaming FSM + ROM LUT\nCRC-16/CCITT-FALSE"]
        PARSER --> RB["RingBuffer&lt;T, N&gt;\nLock-Free SPSC\nAcquire/Release Atomics"]
        RB --> KIN["DualImuKneeEstimator\nThigh + Shank Complementary\nFilters + PI Gyro-Bias Observer"]
        KIN --> OUT["Knee Flexion Angle (deg)\n& Angular Velocity (deg/s)"]
    end
```

---

## Repository Structure

```text
02_embedded_cpp17_dsp_imu/
├── CMakeLists.txt                       # Standard CMake build + CTest targets
├── Makefile                             # Zero-dependency clang++ build, audit, test & bench
├── README.md                            # Architecture, build commands, verified results
├── BENCHMARK_RESULTS.md                 # Detailed measured verification & latency report
├── INTERVIEW_WALKTHROUGH.md             # Technical deep-dive & RA interview prep (CN)
├── include/edsp/
│   ├── ring_buffer.hpp                  # Lock-free SPSC RingBuffer + PingPongDmaBuffer
│   ├── biquad_cascade.hpp               # FP32 DF2T BiquadCascade, bilinear factories, Q15 DF1 Biquad
│   ├── fir_filter.hpp                   # Mirrored-buffer FirFilter + windowed-sinc LP/BP factories
│   └── dual_imu_kinematics.hpp          # 58B binary IMU framing + CRC-16/CCITT + knee estimator
├── src/
│   └── realtime_stream_demo.cpp         # End-to-end streaming CLI demo (CSV + throughput)
├── tests/
│   ├── test_edsp_suite.cpp              # 7-suite unit, accuracy, sanitizer & microbenchmark harness
│   └── static_zero_alloc_audit.cpp      # Library object for `nm -u` symbol-table audit
├── arm_cross_compile/
│   ├── stm32g474_minimal.ld             # Bare-metal Cortex-M4F linker script (512 KB Flash / 128 KB SRAM)
│   ├── stm32h723_minimal.ld             # Bare-metal Cortex-M7 linker script (1024 KB Flash / 320 KB AXI SRAM)
│   ├── startup_minimal.c                # Minimal Cortex-M vector table + CP10/CP11 FPU init
│   ├── units/*.cpp                      # Per-module bare-metal compilation units (7 modules)
│   ├── edsp_baremetal_main.cpp          # Full integrated bare-metal ELF harness
│   └── run_arm_audit.py                 # Real arm-none-eabi-g++ 14.3 cross-compile, size & nm audit
└── results/
    ├── test_and_benchmark_log.txt       # Verbatim compiler, audit, ASan/UBSan & -O2 logs
    ├── arm_baremetal_footprint_report.{txt,json} # Real ARM GCC 14.3 Cortex-M4F & M7 Flash/SRAM audit
    └── stream_demo_output.csv           # Synchronized 10 s demo telemetry export (2,023 frames)
```

---

## Key Embedded C++17 Engineering Invariants

| Invariant | Enforcement Mechanism | Verification Result |
| :--- | :--- | :--- |
| **Strict Embedded Flags** | `-std=c++17 -O2 -Wall -Wextra -Werror -fno-exceptions -fno-rtti` | **0 warnings, 0 errors** across all targets |
| **Zero Dynamic Heap (Runtime)** | Global `operator new` / `operator new[]` / aligned `new` interceptor in `-O2` suite | **`alloc_count = 0`, `alloc_bytes = 0`** (self-check probe = 1) |
| **Zero Dynamic Heap (Static)** | `nm -u build/static_zero_alloc_audit.o` linker audit | **0** `malloc`/`free`/`operator new`/`__cxa_throw` symbols |
| **Memory & UB Safety** | `-fsanitize=address,undefined` (`build/test_edsp_suite_asan`) | **0 ASan/UBSan errors**, all 7 suites PASS |
| **Deterministic Struct Layout** | `static_assert(sizeof(DualImuFrame) == 56)` & `memcpy` serialization | Zero implicit padding, zero strict-aliasing UB |

---

## Build, Audit & Run

### Using `make` (macOS / Linux with `clang++`)

```bash
# 1. Build all targets (-O2 demo, -O2 benchmark suite, ASan/UBSan suite, static audit object)
make all

# 2. Run static symbol audit + ASan/UBSan suite + -O2 benchmark suite + stream demo
make test

# 3. Run the streaming CLI demo and export 10 seconds of synchronized CSV telemetry
./build/edsp_stream_demo --seconds 10 --csv results/stream_demo_output.csv

# 4. Real bare-metal ARM cross-compilation & Flash/SRAM/symbol audit (Cortex-M4F + Cortex-M7)
make arm-audit
```

### Using `CMake`

```bash
cmake -B build -DCMAKE_CXX_COMPILER=clang++ -DEDSP_ENABLE_SANITIZERS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

---

## Verified Test & Benchmark Results

All numbers below are copied **verbatim** from actual execution on **Apple M4 (`arm64-apple-darwin24.3.0`)** with **Apple clang 17.0.0** (full raw transcript in [`results/test_and_benchmark_log.txt`](results/test_and_benchmark_log.txt)).

### 1. Functional & Numerical Accuracy Verification (7 / 7 Suites PASS)

| Test Suite | Verification Scenario | Exact Measured Result |
| :--- | :--- | :--- |
| **Test 1: Zero-Heap Audit** | All `edsp` modules constructed, designed & executed under global `operator new` hook + `nm -u` audit | **`alloc_count = 0`**, **`alloc_bytes = 0`**, **0** heap/EH/RTTI symbols |
| **Test 2: SPSC & DMA** | 100,000-sample block + 2-thread concurrent SPSC `RingBuffer<uint32_t, 256>`; 100,096-sample `PingPongDmaBuffer<uint32_t, 128>` (391 HT + 391 TC) | **0 mismatches**, **0 order errors**, **0 half-alternation errors**, overrun detection exact (`50/50`) |
| **Test 3a: 50 Hz Notch** | Bilinear 2nd-order notch (`fs = 1 kHz, Q = 20`) | **96.79 dB** attenuation at 50 Hz (`-96.79 dB`); `-0.000 dB` at 10 Hz, `-0.001 dB` at 200 Hz |
| **Test 3b: 4th-Ord Butter LP** | Bilinear 4th-order lowpass (`fs = 1 kHz, fc = 100 Hz`) | **`-3.010 dB`** at 100 Hz; `+0.000 dB` at 10 Hz; `-50.16 dB` at 300 Hz; `-78.12 dB` at 400 Hz |
| **Test 3c: 4th-Ord Butter BP** | Exact LP-to-BP bilinear 4th-order (`fs = 1 kHz, 20–150 Hz`) | **`-0.000 dB`** at 55 Hz; **`-3.010 dB`** at both 20 Hz & 150 Hz; `-42.29 dB` at 2 Hz; `-33.47 dB` at 400 Hz |
| **Test 3d: 65-Tap FIR LP** | Windowed-sinc Blackman-Harris (`fs = 8 kHz, fc = 700 Hz`) | **`-0.0001 dB`** at 200 Hz; **`65.20 dB`** stopband attenuation at **1100 Hz** (`-65.20 dB`); `-119.40 dB` at 2000 Hz |
| **Test 4: Q15 vs FP32** | Butterworth LP (`fs = 200 Hz, fc = 25 Hz`), 2nd-order & 4th-order cascades | 2nd-order: **`r = 1.000000`**, `RMSE = 0.000026 (0.87 LSB)`, **`SNR = 80.93 dB`**<br>4th-order: **`r = 1.000000`**, `RMSE = 0.000033 (1.08 LSB)`, **`SNR = 79.07 dB`** |
| **Test 5: Framing & CRC-16** | `CRC-16/CCITT-FALSE("123456789")`; 1,000 valid packets w/ `0xAA` resync stress; 1,000 bit-flip/burst corrupted packets | Vector = **`0x29B1`**; **`1000 / 1000`** bit-exact valid; **`1000 / 1000` (100.00%)** corrupted rejected (`0` false accepts) |
| **Test 6: Dual-IMU Knee** | 20 s 0°–90° squat (`200 Hz`), `sigma_a = 0.12 g`, uncalibrated gyro biases `+1.8 / -1.5 deg/s`, ±5° common-mode sway | Raw accel RMSE: `9.819 deg`; Raw gyro RMSE: `38.262 deg` (`66.25 deg` drift)<br>**Estimator Full RMSE: `0.909 deg`**, **Steady-State RMSE (`t>=3s`): `0.812 deg`**, **Pearson `r = 0.999598`** |

### 2. `-O2` Microbenchmark Throughput (Apple M4, `clang++ 17.0.0`)

| Kernel | Iterations | Latency | Throughput |
| :--- | ---: | ---: | ---: |
| `BiquadCascade<2>` (4th-order DF2T FP32) | 5,000,000 | **3.31 ns/sample** | **302.53 M samples/sec** |
| `BiquadCascadeQ15<2>` (4th-order DF1 Q15) | 5,000,000 | **4.60 ns/sample** | **217.47 M samples/sec** |
| `FirFilter<65>` (65-tap mirrored circular FP32) | 2,000,000 | **10.82 ns/sample** | **92.40 M samples/sec** |
| `DualImuKneeEstimator::update` (2×6-axis -> knee) | 2,000,000 | **5.72 ns/frame** | **174.95 M frames/sec** |
| `ImuPacketParser` (58B streaming FSM + CRC-16) | 500,000 | **191.20 ns/packet** | **5.23 M packets/sec** |

### 3. End-to-End Real-Time Stream Demo (`./build/edsp_stream_demo --seconds 10`)

- **Biosignal DMA + Notch + 4th-Order BP Pipeline**: 10,112 samples (40 HT + 39 TC ISRs, **0 overruns**), **64.22 dB** live 50 Hz rejection (steady-state DFT ratio), **6.27 ns/sample (159.55 M samples/sec)**.
- **Dual-IMU Framed UART + CRC-16 + Knee Estimator**: 2,023 packets sent, **2,003 valid**, **20/20 injected bit-flips rejected**, **0.816 deg** knee angle RMSE (`t >= 2s`), **241.15 ns/frame (4.15 M frames/sec)**.

### 4. Real Bare-Metal ARM Cross-Compilation Footprint (`make arm-audit`)

Compiled directly with **STMicroelectronics GNU Tools for STM32 `arm-none-eabi-g++ 14.3.1` (`14.3.rel1`)** using `-std=c++17 -O2 -Wall -Wextra -Werror -fno-exceptions -fno-rtti -fno-threadsafe-statics -ffunction-sections -fdata-sections` and linked with `--specs=nano.specs --specs=nosys.specs -Wl,--gc-sections`. Full verbatim output in [`results/arm_baremetal_footprint_report.txt`](results/arm_baremetal_footprint_report.txt) & [`.json`](results/arm_baremetal_footprint_report.json).

| EDSP Module / Target Image | M4F Flash (B) | M4F SRAM (B) | M7 Flash (B) | M7 SRAM (B) | ARM `nm` Heap/EH/RTTI |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `RingBuffer<float, 256>` (SPSC Lock-Free) | 412 | 1,216 | 408 | 1,216 | **0 PASS** |
| `PingPongDmaBuffer<float, 128>` (32B Aligned) | 560 | 1,152 | 548 | 1,152 | **0 PASS** |
| `BiquadCascade<1,2>` FP32 (Notch + BP4 + LP4) | 2,904 | 140 | 1,980 | 140 | **0 PASS** |
| `BiquadCascadeQ15<2>` (DF1 Fixed-Point) | 2,028 | 40 | 1,852 | 40 | **0 PASS** |
| `FirFilter<65>` (Mirrored Circular + Design) | 1,048 | 800 | 816 | 800 | **0 PASS** |
| `ImuPacketParser` + 58B Framer + CRC-16 LUT (512B ROM) | 1,064 | 80 | 1,064 | 80 | **0 PASS** |
| `DualImuKneeEstimator` (Comp. + PI Gyro-Bias) | 536 | 72 | 536 | 72 | **0 PASS** |
| **Full Linked Bare-Metal `.elf` (All 7 + Startup + `libm`)** | **26,464** (`5.05%` of 512 KB) | **4,220** (`3.22%` of 128 KB) | **17,312** (`1.65%` of 1024 KB) | **4,220** (`1.29%` of 320 KB) | **0 PASS** |

*Targets: **ARM Cortex-M4F (`STM32G474CET6`)** (`-mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard`) and **ARM Cortex-M7 (`STM32H723ZG`)** (`-mcpu=cortex-m7 -mthumb -mfpu=fpv5-d16 -mfloat-abi=hard`). Notice M7 saves **9,152 bytes of Flash** over M4F because `fpv5-d16` executes the `double`-precision bilinear/windowed-sinc filter design helpers natively in hardware FPU instead of linking software FP64 emulation helpers. Zero warnings and zero `_sbrk`/`malloc`/`free`/`_Znw`/`__cxa_throw` symbols across every `.o` and both linked `.elf` binaries.*

---

## Documentation

- [`BENCHMARK_RESULTS.md`](BENCHMARK_RESULTS.md): Full quantitative analysis, static symbol table, ASan/UBSan vs `-O2` timing comparison, and exact reproducibility instructions.
- [`INTERVIEW_WALKTHROUGH.md`](INTERVIEW_WALKTHROUGH.md): Technical architecture deep-dive and high-frequency embedded DSP / wearable AIoT RA interview Q&A (Chinese).
