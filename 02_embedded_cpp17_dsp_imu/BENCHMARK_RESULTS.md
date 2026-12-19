# EDSP Benchmark & Verification Results

Every metric, frequency response, accuracy figure, and timing measurement in this report was generated verbatim by compiling and running the actual C++17 binaries on this machine. The unedited raw console transcript is archived in [`results/test_and_benchmark_log.txt`](results/test_and_benchmark_log.txt).

---

## 1. Test Environment & Build Matrix

- **Host CPU**: Apple M4 (`arm64-apple-darwin24.3.0`)
- **OS / Kernel**: macOS Darwin 24.3.0 (`RELEASE_ARM64_T8132`)
- **Compiler**: Apple clang version `17.0.0` (`clang-1700.0.13.5`), POSIX thread model
- **Build Targets (0 warnings, 0 errors across all targets)**:
  1. `build/edsp_stream_demo`: `clang++ -std=c++17 -O2 -Wall -Wextra -Werror -fno-exceptions -fno-rtti -Iinclude`
  2. `build/test_edsp_suite_opt`: `clang++ -std=c++17 -O2 -Wall -Wextra -Werror -fno-exceptions -fno-rtti -Iinclude -pthread`
  3. `build/test_edsp_suite_asan`: `clang++ -std=c++17 -O1 -g -Wall -Wextra -Werror -fno-exceptions -fno-rtti -fsanitize=address,undefined -fno-omit-frame-pointer -Iinclude -pthread`
  4. `build/static_zero_alloc_audit.o`: `clang++ -std=c++17 -O2 -Wall -Wextra -Werror -fno-exceptions -fno-rtti -Iinclude -c`

---

## 2. Zero Dynamic Heap Allocation & Sanitizer Verification

### 2.1 Static Symbol-Table Audit (`nm -u build/static_zero_alloc_audit.o`)

All four headers (`ring_buffer.hpp`, `biquad_cascade.hpp`, `fir_filter.hpp`, `dual_imu_kinematics.hpp`) are instantiated and exercised inside `tests/static_zero_alloc_audit.cpp`. Undefined external symbols emitted in the compiled object file:

```text
___divdc3
___muldc3
___sincos_stret
___stack_chk_fail
___stack_chk_guard
_atan
_atan2
_atan2f
_bzero
_cos
_hypot
_memcpy
_sin
_tan
```

- **Heap allocator symbols (`malloc`, `calloc`, `realloc`, `free`, `_Znw*`, `_Zna*`, `_Zdl*`, `_Zda*`)**: **0**
- **C++ exception / RTTI symbols (`__cxa_throw`, `__gxx_personality*`, `typeinfo`)**: **0**
- **Static local init guards (`__cxa_guard_*`)**: **0**

### 2.2 Runtime `operator new` Hook Audit (`build/test_edsp_suite_opt`)

- Interceptor self-check (`new char[16]` outside audited DSP region): **`1 alloc`** (confirms linker did not strip global `operator new` overrides)
- Audited DSP/DMA/IMU lifecycle (instantiation, bilinear/windowed-sinc filter design, 512 iterations of SPSC ring buffer, Ping-Pong DMA, DF2T Biquads, Q15 Biquads, 65-tap FIRs, CRC-16 framing & dual-IMU estimation):
  - **`alloc_count = 0`**
  - **`alloc_bytes = 0`**

### 2.3 AddressSanitizer + UndefinedBehaviorSanitizer (`build/test_edsp_suite_asan`)

- **Result**: `ALL 7 TEST SUITES PASSED (0 failed assertions)` with **0 ASan errors** and **0 UBSan errors** (including zero signed overflow in Q15 fixed-point MAC arithmetic and zero data races in concurrent 2-thread SPSC stress testing).

---

## 3. Transport & DMA Buffering Verification (Test 2)

| Component | Workload | Integrity & Timing Result |
| :--- | :--- | :--- |
| `RingBuffer<uint32_t, 256>` (block mode) | 100,000 samples (37-sample unaligned wrap chunks) | `mismatches = 0`, `overruns = 0` |
| `RingBuffer<uint32_t, 256>` (overrun check) | Fill 256 slots + 50 excess pushes | `overrun_count = 50`, head item `0` preserved |
| `RingBuffer<uint32_t, 256>` (2-thread SPSC) | Concurrent `pthread` producer + consumer, 100,000 items | `order_errors = 0`, exact 64-bit checksum match |
| `PingPongDmaBuffer<uint32_t, 128>` | 100,096 samples (391 HT + 391 TC ISRs) | `mismatches = 0`, `alt_errors = 0`, overrun detection verified |

---

## 4. Digital Filter Frequency Response Verification (Test 3)

Steady-state sinusoidal RMS gain measurements (`20 * log10(rms_out / rms_in)`):

### 4.1 50 Hz Bilinear IIR Notch (`fs = 1000 Hz`, `Q = 20`)

| Test Frequency | Measured Gain | Passband / Rejection Evaluation |
| ---: | ---: | :--- |
| 10 Hz | `-0.000 dB` | Flat passband |
| 25 Hz | `-0.005 dB` | Flat passband |
| **50 Hz** | **`-96.79 dB`** | **96.79 dB mains attenuation** (exceeds 40 dB target) |
| 100 Hz | `-0.004 dB` | Flat passband |
| 200 Hz | `-0.001 dB` | Flat passband |

### 4.2 4th-Order Butterworth Lowpass (`fs = 1000 Hz`, `fc = 100 Hz`)

| Test Frequency | Measured Gain | Notes |
| ---: | ---: | :--- |
| 10 Hz | `+0.000 dB` | Maximally flat passband |
| 50 Hz | `-0.014 dB` | Passband flatness `< 0.02 dB` |
| **100 Hz** | **`-3.010 dB`** | Exact `-3.0103 dB` Butterworth cutoff |
| 300 Hz | `-50.16 dB` | Sharp 4th-order rolloff |
| 400 Hz | `-78.12 dB` | Deep stopband suppression |

### 4.3 4th-Order Butterworth Bandpass (`fs = 1000 Hz`, `20–150 Hz`)

| Test Frequency | Measured Gain | Notes |
| ---: | ---: | :--- |
| 2 Hz | `-42.29 dB` | DC / motion-artifact stopband rejection |
| **20 Hz** | **`-3.010 dB`** | Exact lower `-3.01 dB` cutoff edge |
| **55 Hz** | **`-0.000 dB`** | Unity center passband gain |
| **150 Hz** | **`-3.010 dB`** | Exact upper `-3.01 dB` cutoff edge |
| 350 Hz | `-25.58 dB` | Exact analytical 2nd-order upper-skirt match (`-25.58 dB`) |
| 400 Hz | `-33.47 dB` | High-frequency stopband rejection |

### 4.4 65-Tap Windowed-Sinc FIR Lowpass (`fs = 8000 Hz`, `fc = 700 Hz`, Blackman-Harris)

| Test Frequency | Measured Gain | Notes |
| ---: | ---: | :--- |
| 200 Hz | `-0.0001 dB` | Ultra-flat linear-phase passband |
| 300 Hz | `-0.0048 dB` | Passband ripple `< 0.005 dB` |
| 700 Hz | `-6.02 dB` | Exact theoretical `-6.02 dB` linear-phase FIR cutoff |
| **1100 Hz** | **`-65.20 dB`** | **65.20 dB stopband attenuation** (exceeds 60 dB target) |
| 2000 Hz | `-119.40 dB` | Deep Blackman-Harris stopband floor |

---

## 5. Fixed-Point Q15 vs FP32 Biquad Quantization Analysis (Test 4)

Multi-tone biomechanical test waveform (`2 Hz + 8 Hz + 18 Hz + 55 Hz`, `fs = 200 Hz`, `fc = 25 Hz`, 1,900 steady-state samples):

| Filter Configuration | Pearson `r` | RMSE (full-scale) | RMSE (LSB) | Max Abs Error | SQNR (dB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 2nd-Order Butterworth LP (`BiquadQ15` vs `BiquadCascade<1>`) | **`1.000000`** | `0.000026` | `0.87 LSB` | `0.000065` | **`80.93 dB`** |
| 4th-Order Butterworth LP (`BiquadCascadeQ15<2>` vs `BiquadCascade<2>`) | **`1.000000`** | `0.000033` | `1.08 LSB` | `0.000075` | **`79.07 dB`** |

---

## 6. Binary Framing, CRC-16/CCITT & Dual-IMU Knee Kinematics (Tests 5 & 6)

### 6.1 Binary Framing & CRC-16/CCITT-FALSE Integrity (Test 5)

- Standard test vector `CRC-16/CCITT-FALSE("123456789")`: **`0x29B1`** (exact specification match)
- Valid 12-channel packets (with leading junk bytes + `0xAA 0xAA 0x55` sync-collision stress): **`1000 / 1000`** bit-exact decoded
- Corrupted packets (single-bit flips sweeping every meta/payload/CRC byte + multi-bit bursts): **`1000 / 1000` rejected (`100.00%`)**, **`false_accepts = 0`**

### 6.2 Dual-IMU Knee Flexion Estimation on 0°–90° Squat Trajectory (Test 6)

20-second synthetic squat sequence (`200 Hz`, 4,000 samples, 5 reps, ±5° common-mode sway, accelerometer white noise `sigma_a = 0.12 g`, gyroscope white noise `0.5 deg/s`, uncalibrated gyro biases `+1.800 deg/s` thigh & `-1.500 deg/s` shank):

| Method | Full-Window RMSE | Steady-State RMSE (`t >= 3s`) | Max Abs Error (SS) | Pearson `r` | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Raw Accelerometer-Only | `9.819 deg` | — | — | — | Severe vibration noise |
| Raw Gyroscope-Only | `38.262 deg` | — | — | — | Unbounded drift (`66.25 deg` at `t = 20s`) |
| **`DualImuKneeEstimator`** | **`0.909 deg`** | **`0.812 deg`** | **`2.129 deg`** | **`0.999598`** | Online converged biases: thigh `+2.022 deg/s`, shank `-1.458 deg/s` |

---

## 7. Microbenchmark Latency & Throughput (Test 7)

Measured with `std::chrono::steady_clock` using anti-DCE volatile sinks and per-iteration input variation (disassembly verified via `otool -tV` to confirm no LICM hoisting of `_atan2f` or filter loops):

| Kernel | `-O2` Latency | `-O2` Throughput | ASan+UBSan (`-O1`) Latency | ASan+UBSan Throughput |
| :--- | ---: | ---: | ---: | ---: |
| `BiquadCascade<2>` (4th-ord FP32) | **`3.31 ns/sample`** | **`302.53 M samples/sec`** | `4.88 ns/sample` | `204.84 M samples/sec` |
| `BiquadCascadeQ15<2>` (4th-ord Q15) | **`4.60 ns/sample`** | **`217.47 M samples/sec`** | `13.72 ns/sample` | `72.90 M samples/sec` |
| `FirFilter<65>` (65-tap FP32) | **`10.82 ns/sample`** | **`92.40 M samples/sec`** | `78.03 ns/sample` | `12.82 M samples/sec` |
| `DualImuKneeEstimator::update` | **`5.72 ns/frame`** | **`174.95 M frames/sec`** | `21.91 ns/frame` | `45.64 M frames/sec` |
| `ImuPacketParser` (58B + CRC-16) | **`191.20 ns/packet`** | **`5.23 M packets/sec`** | `312.68 ns/packet` | `3.20 M packets/sec` |

---

## 8. End-to-End Real-Time Stream Demo (`build/edsp_stream_demo`)

Command: `./build/edsp_stream_demo --seconds 10 --csv results/stream_demo_output.csv`

- **Biosignal Pipeline (`PingPongDmaBuffer<128>` -> 50 Hz Notch -> 4th-Order Butterworth BP 20–150 Hz)**:
  - Samples processed: `10,112` (`40 HT ISRs`, `39 TC ISRs`, `0 overruns`)
  - Live 50 Hz rejection (steady-state DFT ratio): **`64.22 dB`**
  - Pipeline DSP throughput: **`6.27 ns/sample`** (**`159.55 M samples/sec`**)
- **Dual-IMU Pipeline (`58B Framed UART + CRC-16` -> `DualImuKneeEstimator`)**:
  - Packets sent: `2,023` | Valid decoded: `2,003` | Injected bit-flip corruptions: `20` | CRC rejected: **`20` (100%)**
  - Knee angle RMSE (`t >= 2s`): **`0.816 deg`**
  - Converged gyro biases: `thigh = 1.319 deg/s` (true `+1.500`), `shank = -1.161 deg/s` (true `-1.200`)
  - End-to-end frame throughput (decode + CRC + fusion): **`241.15 ns/frame`** (**`4.15 M frames/sec`**)
- **Exported CSV**: [`results/stream_demo_output.csv`](results/stream_demo_output.csv) (`2,024` lines including header).
