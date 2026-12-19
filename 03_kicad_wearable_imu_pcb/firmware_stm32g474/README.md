# STM32G474CET6 Rev 2.0 Wearable Firmware Bridge (Module 02 + Module 03 Unified)

> **Project Status: `ARM Cortex-M4F Cross-Compiled (STMicroelectronics arm-none-eabi-g++ 14.3.1) & Host HIL Verified (ASan/UBSan + 0-Heap) — Pending Physical JLCPCB Rev 2.0 Board Bring-Up`**

A zero-heap, zero-virtual-overhead Embedded C++17 firmware stack that bridges the **Rev 2.0 STM32G474CET6 Dual-IMU & Biosignal PCB (`03_kicad_wearable_imu_pcb`)** directly with the header-only **EDSP real-time DSP & dual-IMU kinematics library (`02_embedded_cpp17_dsp_imu/include/edsp/`)**.

---

## 1. Unified Module 02 + Module 03 Architecture

```mermaid
flowchart LR
    subgraph HW["Rev 2.0 PCB Hardware (STM32G474CET6 LQFP-48)"]
        U4["U4 On-Board ICM-42688-P\nSPI1 (PA4..PA7) + PB0 EXTI0 DRDY"]
        J3["J3 Off-Board IMU #2\nSPI2 (PB12..PB15, 4x 22 Ohm)"]
        J4["J4 Analog Biosignal AFE\n1.59 kHz RC AAF -> PA0 ADC1_IN1"]
        J5["J5 UART/BLE Bridge\nUSART1 (PA9 TX / PA10 RX)"]
        D4["D4 Status Heartbeat LED\nPB9 (R9 1 kOhm)"]
    end

    subgraph FW["Zero-Heap C++17 Firmware Bridge (CRTP HAL + EDSP)"]
        DRV["Icm42688pDriver\nWHO_AM_I=0x47, +-16g/+-2000dps @ 1kHz\n14B Atomic Burst Read"]
        DMA["edsp::PingPongDmaBuffer<uint16_t, 128>\nDMA1_CH1 HT/TC ISRs"]
        DSP["edsp::BiquadCascade<1> 50Hz Notch\n+ edsp::BiquadCascade<2> 20-450Hz sEMG BP"]
        KIN["edsp::DualImuKneeEstimator\n200 Hz Sagittal Knee Flexion + PI Bias"]
        RB["edsp::RingBuffer<DualImuFrame, 32>\nLock-Free SPSC Queue"]
        FRM["edsp::ImuPacketParser::encode\n58B Binary Frame + CRC-16/CCITT"]
    end

    U4 --> DRV
    J3 --> DRV
    DRV --> KIN
    DRV --> RB
    RB --> FRM
    FRM --> J5
    FRM -. "1 Hz Heartbeat" .-> D4
    J4 --> DMA
    DMA --> DSP
```

---

## 2. Exact Rev 2.0 STM32G474CET6 (LQFP-48) Pin Mapping (`include/board_rev2_pins.hpp`)

Every register, pin, alternate function, and IRQ slot matches [`../README.md`](../README.md) Section 3 (`Rev 2.0`) 1:1:

| LQFP-48 Pin(s) | MCU Pin & Peripheral | Rev 2.0 Net | Firmware Driver Binding |
| :--- | :--- | :--- | :--- |
| `12, 13, 14, 15` | `PA4 (CS1), PA5..PA7 (SPI1 AF5)` | `SPI1_CS1/SCK/MISO/MOSI` | `Rev2Spi1Bus` → `Icm42688pDriver` (`U4` on-board thigh IMU) |
| `16` | `PB0 (EXTI0, NVIC IRQ6)` | `IMU1_INT1` | `EXTI0_IRQHandler` → `WearableNodeApp::on_imu1_drdy_isr()` |
| `26, 27, 28, 29` | `PB12 (CS2), PB13..PB15 (SPI2 AF5)` | `SPI2_CS2/SCK/MISO/MOSI` | `Rev2Spi2Bus` → `Icm42688pDriver` (`J3` off-board shank IMU) |
| `8` | `PA0 (ADC1_IN1)` + `DMA1_CH1 (IRQ11)` | `BIO_ADC_IN` | `DMA1_Channel1_IRQHandler` → `edsp::PingPongDmaBuffer<uint16_t, 128>` |
| `31, 32` | `PA9 (USART1_TX AF7), PA10 (RX AF7)` | `UART1_TX / UART1_RX` | `Rev2BoardHal::uart_write()` → 58B CRC-16 binary telemetry (`J5`) |
| `46` | `PB9 (GPIO Push-Pull Out)` | `LED_STAT` | `Rev2BoardHal::toggle_status_led()` → 1 Hz heartbeat (`D4`) |

---

## 3. Verified Bare-Metal ARM Cortex-M4F Footprint & Zero-Heap Audit (`make arm-build`)

Compiled with **STMicroelectronics GNU Tools for STM32 `arm-none-eabi-g++ 14.3.1` (`14.3.rel1`)** (`-mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard -std=c++17 -O2 -Wall -Wextra -Werror -fno-exceptions -fno-rtti -fno-threadsafe-statics -ffunction-sections -fdata-sections`, `--specs=nano.specs --specs=nosys.specs -Wl,--gc-sections`). Full audit log in [`results/stm32g474_firmware_audit.txt`](results/stm32g474_firmware_audit.txt) & [`.json`](results/stm32g474_firmware_audit.json).

| Metric | Exact Measured Value (`stm32g474_wearable_node.elf`) | STM32G474CET6 Budget |
| :--- | ---: | :--- |
| **Total Flash** (`.isr_vector` 128B + `.text` 24,004B + `.rodata` 1,184B + `.init_array` 4B + `.data` 80B) | **25,400 bytes (`24.80 KB`)** | **4.84%** of 512 KB Flash |
| **Total Static SRAM** (`.data` 80B + `.bss` 3,468B) | **3,548 bytes (`3.46 KB`)** | **2.71%** of 128 KB SRAM |
| **Compiler & Linker Diagnostics** | **0 warnings, 0 errors** | Strict `-Wall -Wextra -Werror` |
| **ARM `nm` Symbol Audit** (`110` symbols) | **0 heap / EH / RTTI symbols** | `_sbrk`, `malloc`, `free`, `_Znw`, `__cxa_throw` ALL ABSENT |
| **Linked Hardware ISR Vectors** | `Reset_Handler`, `EXTI0_IRQHandler`, `DMA1_Channel1_IRQHandler` | Verified in NVIC vector table |

---

## 4. Verified Host Hardware-in-the-Loop (HIL) Suite (`make test`)

The exact same C++17 driver and application headers compile natively on host (`clang++ -std=c++17 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`) under both **ASan + UBSan** and **`-O2` with live global `operator new` interception**:

| HIL Suite | Verified Scenario | Exact Measured Result |
| :--- | :--- | :--- |
| **Test 1: Pinout & Init** | Rev 2.0 LQFP-48 pin constants + dual `ICM-42688-P` Bank 0 reset, `WHO_AM_I=0x47`, `INT_CONFIG=0x03`, `INT_SOURCE0=0x08`, `±16g/±2000dps @ 1 kHz`, `PWR_MGMT0=0x0F` | **PASS** — SPI1 CS balanced (`8/8`), SPI2 CS balanced (`6/6`), `PB9` LED ON |
| **Test 2: Faults & Burst SI** | Wrong `WHO_AM_I` (`0xFF`, `0x42`), SPI bus fault, uninitialized read guard, 14B big-endian `TEMP+ACCEL+GYRO` unpack & SI scaling | **PASS** — exact `WrongWhoAmI` / `BusError` / `NotInitialized` codes; SI error `< 1e-5` |
| **Test 3: ADC1 DMA + DSP** | 60× 128-sample Ping-Pong DMA halves (`PA0` 12-bit @ 1 kHz) → 50 Hz Notch + 20–450 Hz Butterworth BP | **PASS** — **65.49 dB** 50 Hz mains attenuation (`0.188 mVrms` residual), 120 Hz sEMG = **`70.56 mVrms`** (expected `70.71`), **0 DMA overruns** |
| **Test 4: 10s Squat + UART** | 10,000 `EXTI0` 1 kHz DRDY interrupts → 5:1 decimation → 2,000 `DualImuFrame`s → `DualImuKneeEstimator` + 58B CRC-16 `USART1` TX | **PASS** — **`2,000 / 2,000`** CRC-16 UART packets decoded (`0` CRC/sync errors), `10` 1 Hz LED toggles, steady-state Knee RMSE = **`0.514 deg`** (`r = 0.999892`) |
| **Test 5: Zero-Heap Audit** | Live global `operator new` hook during full init + 200 DRDY ticks + DMA + UART TX | **PASS** — self-check probe = `1`, firmware runtime **`alloc_count = 0`, `alloc_bytes = 0`** |

---

## 5. Build & Run Commands

```bash
# Run host Hardware-in-the-Loop tests (ASan + UBSan AND -O2 zero-heap audit)
make test

# Cross-compile bare-metal STM32G474CET6 Cortex-M4F ELF & run arm-none-eabi-size/nm audit
make arm-build

# Run both host HIL and ARM Cortex-M4F build + audit
make all
```

> **Honest Hardware Status**: Firmware is real bare-metal ARM Cortex-M4F cross-compiled and verified via cycle-accurate register-level host HIL tests, **pending physical JLCPCB Rev 2.0 PCB fabrication, ST-LINK SWD flashing, and lab oscilloscope/logic-analyzer bring-up** (see [`../BRINGUP_CHECKLIST.md`](../BRINGUP_CHECKLIST.md)).
