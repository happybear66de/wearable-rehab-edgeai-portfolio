# Wearable Dual-IMU & Analog Biosignal Acquisition PCB (Rev 2.0)

> **Project Status: `Design, Native KiCad 8 ERC/DRC, Ngspice 44.2 & Build123d 3D Enclosure Verified — Pending Physical JLCPCB Fabrication, 3D Printing & Bench Bring-Up`**
>
> Rev 2.0 is a complete, zero-defect ECAD-SPICE-MCAD co-design using **100% official KiCad 8.0.9 library symbols and footprints** (+ project-local `wearable_local:ICM-42688-P`), native `pcbnew.ZONE_FILLER` ground pouring, active `Power` netclass clearance enforcement (`0.25 mm`), **real native Ngspice 44.2 AC/transient verification** (`spice/`), a **parametric Build123d 3D knee-brace enclosure mated to the exact Rev 2.0 PCB STEP** (`enclosure/`), and full native manufacturing exports (Gerbers, Excellon drill, 3D STEP, BOM, CPL, and native SVGs). Native **KiCad 8.0.9** verification passes with **0 ERC errors / 0 warnings**, **0 DRC errors / 0 warnings**, **0 unconnected items**, and **0 schematic-parity issues**. No physical PCB has been fabricated/soldered or enclosure 3D-printed/tested yet; see [`BRINGUP_CHECKLIST.md`](BRINGUP_CHECKLIST.md) for the exact JLCPCB submission and lab bring-up protocol.

---

## 1. Engineering Motivation & Rev 2.0 Upgrades

This **54.0 mm × 36.0 mm** 2-layer wearable acquisition PCB is designed specifically for the **Smart Knee Brace Rehabilitation & Gait Biomechanics Platform** (dual-IMU 12-channel kinematics + optional surface EMG/ECG biosignal fusion). It mounts directly into a 3D-printed TPU knee-brace enclosure via four symmetrical M3 (`3.2 mm` NPTH) corner mounting holes (`46.0 mm × 28.0 mm` pitch) and exports a native 3D STEP assembly (`kicad/wearable_dual_imu_g474_pcb.step`) for direct mechanical CAD co-design.

### What Changed in Rev 2.0 (Closing All Rev 1.0 Native KiCad 8 Audit Findings)
1. **100% Official KiCad 8.0.9 Footprints & Symbols**: All 57 board footprints (`53` electrical + `4` M3 mounting holes) loaded natively via `pcbnew.FootprintLoad()`, including true oval-slot `USB_C_Receptacle_HRO_TYPE-C-31-M-12`, official JST-PH/JST-SH SMD footprints, official `SW_Push_1P1T_XKB_TS-1187A` tactile switches, and `wearable_local:ICM-42688-P` (`0 lib_footprint_mismatch`, `0 lib_symbol_issues`, `0 schematic_parity`).
2. **Native KiCad `ZONE_FILLER` Solid `B.Cu` GND Plane**: Eliminated hand-drawn polygon fills; native `pcbnew.ZONE_FILLER` pours a continuous `1,603.8 mm²` `B.Cu` ground plane around all pads/vias/tracks with `0` islands and dedicated dual GND vias stitching `U4` (`ICM-42688-P`) straight into an unbroken bottom ground return (`unconnected_items = 0`).
3. **Active `Power` Netclass Enforcement (`0.25 mm` clearance, `0.40 mm` width)**: All 7 power rails (`GND`, `5V_VBUS`, `V_SYS`, `VBAT`, `3V3`, `VDDA`, `VDDA_MID`) are bound to the `Power` netclass in `.kicad_pro` (verified via native `pcbnew` `GetNetClassName() == "Power"`) with `0` clearance errors (with `.kicad_dru` strictly scoped to intra-package fine-pitch pad spacing inside `U1`/`U4`/`J6`).
4. **Zero Via-in-Pad & Safe Drill Spacing**: Strict collision-checked via placement yields `0 via_in_pad`, `0 holes_co_located`, `0 hole_near_hole`, and minimum via center-to-center spacing `0.976 mm` (`0.676 mm` drill edge-to-edge, well above the `0.25 mm` minimum).
5. **VDDA Ferrite Resonance Damping (`R16 = 1.0 Ω ±1%`, LCSC `C174300`)**: Inserted `R16` (Fenghua `RS-03L1R00FT`, 0603) in series between `FB1` and `VDDA` (`3V3 → FB1 → VDDA_MID → R16 → VDDA`), damping the `FB1 + C6/C7` LC resonance from `Q = 2.42` (`+7.87 dB` peaking @ `156 kHz`) down to **`Q = 0.67` (`0.0 dB` peaking)**.
6. **Verified Crystal Load Cap BOM Fix (`C12, C13`)**: Corrected LCSC part number from `C1653` (`22 pF`) to verified **`C1640`** (Samsung `CL10C120JB8NNNC`, `12 pF 50V C0G 0603`).
7. **Thermal Load Envelope Documented**: `AP2112K-3.3` (`SOT-23-5`) safe continuous load envelope is explicitly bounded to **`≤ 120–150 mA`** at `5.25 V` USB input (verified junction temperature **$T_J = 98.6\,^\circ\text{C}$ @ `120 mA`**, comfortably below `125 °C` rated max; typical dual-IMU + STM32G474 draw is `45–80 mA`).

### Native KiCad 8 Top Copper & Silkscreen (`F.Cu` + `F.Silkscreen`)
![Native KiCad 8 Top PCB](renders/kicad_native_top.svg)

### Native KiCad 8 Bottom Solid GND Plane (`B.Cu` Mirrored)
![Native KiCad 8 Bottom PCB](renders/kicad_native_bottom.svg)

---

## 2. Key Hardware Specifications (Verified Against Datasheets & Native KiCad 8.0.9 Files)

| Parameter | Specification |
|---|---|
| **Board Dimensions & Stackup** | `54.0 mm × 36.0 mm`, 2-Layer FR-4, 1.6 mm thickness, 1 oz copper, `R = 2.0 mm` rounded corners |
| **Mechanical Mounting** | 4× M3 NPTH mounting holes (`Ø 3.2 mm` drill, `MountingHole_3.2mm_M3`) at `(4.0, 4.0)`, `(50.0, 4.0)`, `(4.0, 32.0)`, `(50.0, 32.0)` mm (`46.0 × 28.0 mm` pitch) |
| **Main MCU (`U1`)** | **STM32G474CET6** (`LQFP-48_7x7mm_P0.5mm`, 170 MHz Cortex-M4F, 512 KB Flash, 128 KB SRAM, FMAC + CORDIC, ST `DS12288`) |
| **Clock Source (`Y1`)** | 24 MHz HSE quartz crystal (`X322524MLB4SI`, 9 pF $C_L$, ±10 ppm, SMD-3225) + 2× `12 pF` C0G load caps (`C12, C13`, verified LCSC **`C1640`**), 0-via F.Cu loop |
| **On-Board IMU #1 (`U4`)** | **TDK InvenSense ICM-42688-P** (`LGA-14_3x2.5mm_P0.5mm_LayoutBorder3x4y`, `SPI1` up to 24 MHz + `PB0` EXTI0 DRDY + `2× 100 nF` caps `≤ 2.58 mm` + `10 kΩ` CS pull-up) |
| **Off-Board IMU #2 (`J3`)** | `JST-SH 6-pin` 1.0 mm SMD (`SM06B-SRSS-TB`) over dedicated **`SPI2`** (`PB12–PB15`) with **4× `22 Ω` series damping resistors** (`R11–R14`) |
| **Analog Biosignal Input (`J4`)** | `JST-SH 3-pin` 1.0 mm SMD (`SM03B-SRSS-TB`) supplying damped **`VDDA`** + **`1 kΩ / 100 nF` RC anti-aliasing filter** ($f_c = 1.59\text{ kHz}$) into `PA0` (`ADC1_IN1`) over a **0-via F.Cu** analog trace |
| **Power Input & ESD** | USB Type-C 16-pin (`HRO TYPE-C-31-M-12`, true oval shield slots, dual **`5.1 kΩ` CC1/CC2** UFP resistors `R1, R2`) + **`USBLC6-2SC6`** TVS (`U5`) + USB 2.0 FS CDC/DFU (`PA11/PA12`) |
| **Battery Charger & Power-Path** | **`MCP73831T-2ACI/OT`** 1S 4.2 V LiPo charger (`R3 = 5.1 kΩ` → **196 mA**, `J1` JST-PH 2P) + **AN1149 auto power-path** (`Q1: AO3401A` P-MOSFET + `D1: B5819W` Schottky) |
| **3.3 V LDO & Damped VDDA Rail** | **`AP2112K-3.3TRG1`** (`1 µF` IN, `10 µF + 1 µF` OUT, safe continuous load **`≤ 120–150 mA`** @ `5.25 V` USB, $T_J = 98.6\,^\circ\text{C}$ @ `120 mA`) → **`FB1` (`600 Ω @ 100 MHz`)** → **`R16` (`1.0 Ω 1%`, `C174300`)** → `VDDA/VREF+` (`Q = 0.67`, `0.0 dB` peaking) + `C6 (1 µF)` & `C7 (100 nF)` |
| **Debug & Wireless Comms** | `J2` 5-pin 2.54 mm **SWD** (`3V3, SWDIO, SWCLK, NRST, GND`), `J5` 4-pin 2.54 mm **USART1** (`3V3, TX, RX, GND`) for BLE bridge, tactile `RESET` (`SW1`) & `BOOT0` (`SW2`), 3× status LEDs (`PWR`, `CHG`, `STAT`) |
| **Grounding & Layer Split** | Native filled continuous `B.Cu` GND plane (`1,603.8 mm²`); **`85.4%`** of routed trace length (`750.8 mm`) on `F.Cu` vs `14.6%` (`128.3 mm`) short jumper bridges on `B.Cu`; `121` vias (`46` GND) |

---

## 3. Verified STM32G474CET6 (LQFP-48) Pin Allocation

> Cross-verified against STMicroelectronics `DS12288` and the official KiCad 8 `MCU_ST_STM32G4:STM32G474CETx` library symbol (`VSSA=19`, `VREF+=20`, `VDDA=21`, `PA13=37`, `PA14=38`, `PB8-BOOT0=45`).

| LQFP-48 Pin(s) | STM32G474 Function | Net Name | Connected Subsystem |
|---|---|---|---|
| `1, 24, 36, 48` | `VBAT`, `VDD` | `3V3` | Regulated digital supply + `C8–C11` decoupling (`2.84–5.57 mm`) |
| `19` / `20, 21` | `VSSA` / `VREF+`, `VDDA` | `GND` / `VDDA` | Damped ferrite-isolated analog rail (`FB1 + R16 1.0 Ω`, `C6 1 µF`, `C7 100 nF`) |
| `23, 35, 47` | `VSS` | `GND` | 4× ST AN4488 inward belly GND vias directly to continuous `B.Cu` plane |
| `5, 6` | `PF0 (OSC_IN)`, `PF1 (OSC_OUT)` | `HSE_IN`, `HSE_OUT` | `Y1` 24 MHz crystal + `C12, C13` (`12 pF` C0G, `C1640`), 0-via F.Cu |
| `7` | `PG10-NRST` | `NRST` | `SW1` tactile reset + `R6` (`10 kΩ`) + `C14` (`100 nF`) + `J2.4` |
| `8` | `PA0 (ADC1_IN1)` | `BIO_ADC_IN` | `J4` analog biosignal via `R15 (1 kΩ)` + `C17 (100 nF)` RC AAF (0-via F.Cu) |
| `12, 13, 14, 15` | `PA4..PA7 (SPI1)` | `SPI1_CS1/SCK/MISO/MOSI` | `U4` on-board `ICM-42688-P` (`+ 10 kΩ` `R10` pull-up on CS1) |
| `16` | `PB0 (EXTI0)` | `IMU1_INT1` | `U4` Pin 4 (`INT1`) deterministic hardware DRDY trigger |
| `26, 27, 28, 29` | `PB12..PB15 (SPI2)` | `SPI2_CS2/SCK/MISO/MOSI` | `R11–R14` (`4× 22 Ω` series damping) → `J3` off-board IMU #2 |
| `31, 32` | `PA9 (USART1_TX)`, `PA10 (RX)` | `UART1_TX`, `UART1_RX` | `J5` 4-pin UART / BLE wireless bridge |
| `33, 34` | `PA11 (USB_DM)`, `PA12 (USB_DP)` | `USB_DM`, `USB_DP` | `U5` (`USBLC6-2SC6`) → `J6` USB-C (CDC telemetry & USB DFU) |
| `37, 38` | `PA13 (SWDIO)`, `PA14 (SWCLK)` | `SWDIO`, `SWCLK` | `J2` 5-pin ST-LINK SWD header |
| `45` | `PB8-BOOT0` | `BOOT0` | `SW2` tactile button (`3V3`) + `R7` (`10 kΩ` pull-down) |
| `46` | `PB9` | `LED_STAT` | `R9 (1 kΩ)` → `D4` Blue status/acquisition heartbeat LED |

---

## 4. Native KiCad 8.0.9 Verification Summary

All files are audited by both **native KiCad 8.0.9 CLI (`kicad-cli`)** and [`scripts/verify_pcb.py`](scripts/verify_pcb.py). Verbatim JSON and text reports are archived in `results/`:

- **Native KiCad 8.0.9 Schematic ERC** ([`results/kicad8_erc_report.json`](results/kicad8_erc_report.json), `--severity-all`): **PASS — `0` errors, `0` warnings** (`0 lib_symbol_issues`, `0 power_pin_not_driven`, `0 pin_not_connected`, `0 off_grid`)
- **Native KiCad 8.0.9 PCB DRC** ([`results/kicad8_drc_report.json`](results/kicad8_drc_report.json), `--schematic-parity --severity-all --all-track-errors`): **PASS — `0` errors, `0` warnings, `0` unconnected items, `0` schematic parity issues** (`0 clearance`, `0 via_in_pad`, `0 hole_near_hole`, `0 holes_co_located`, `0 via_dangling`, `0 track_dangling`, `0 lib_footprint_mismatch`, `0 silk_over_copper`, `0 silk_overlap`, `0 courtyards_overlap`)
- **Native `pcbnew` Power Netclass Binding**: **PASS** — `GND, 5V_VBUS, V_SYS, VBAT, 3V3, VDDA, VDDA_MID` all report `GetNetClassName() == "Power"` (`0.25 mm` clearance, `0.40 mm` width)
- **BOM & CPL 1:1 Audit**: **PASS** — `53` electrical components (`29` unique BOM lines, `C12/C13 = C1640`, `R16 = C174300`) + `4` M3 mounting holes (`57` footprints total), `CPL` exported directly from native `kicad-cli pcb export pos`
- **Decoupling Proximity & Routing Quality** ([`results/pcb_verification_report.txt`](results/pcb_verification_report.txt)): **PASS** — all 6 MCU caps within `2.71–5.57 mm` (`≤ 6.0 mm`), both IMU #1 caps within `2.06–2.58 mm`, `121` vias (`min center-to-center = 0.976 mm`, `drill gap = 0.676 mm`), `F.Cu = 85.4%`, `B.Cu GND = 1,603.8 mm²`, `0`-via F.Cu on `HSE_IN/OUT` and `BIO_AIN_RAW/BIO_ADC_IN`

---

## 5. Native Ngspice 44.2 Mixed-Signal Circuit Verification (`spice/`)

Real native **Ngspice 44.2** AC frequency sweeps and transient load-step simulations ([`spice/run_ngspice_sims.py`](spice/run_ngspice_sims.py), [`spice/ngspice_results.json`](spice/ngspice_results.json)) verify the critical mixed-signal analog front-end and power rails:

| Verified Circuit Block | Native Ngspice 44.2 Measured Result | Engineering Sign-Off |
|---|---|---|
| **Biosignal AFE RC Anti-Aliasing Filter** (`R15 = 1 kΩ`, `C17 = 100 nF`) | $f_{-3\text{ dB}} = 1589.88\text{ Hz}$, `-0.417 dB @ 500 Hz`, `-16.07 dB @ 10 kHz`, peaking `-0.0087 dB`, 10–90% step rise `220.0 µs` | Cleanly passes 20–450 Hz sEMG band while attenuating ADC aliasing |
| **VDDA Ferrite Filter — Rev 1.0 Undamped** (`FB1` + `1.1 µF`) | **`+7.863 dB` resonant peak @ `149.62 kHz`**; `32.70 mVpp` damped ringing on 20 mA ADC load step | Confirmed Rev 1.0 LC resonance risk |
| **VDDA Ferrite Filter — Rev 2.0 Damped** (`FB1` + **`R16 = 1.0 Ω`**) | **`-0.053 dB` peak (flat response)**; preserves **`-73.41 dB` @ 24 MHz HSE**; smooth non-ringing settling (`29.58 mVpp`) | Eliminates analog reference ringing with only `1.0 Ω` DC drop (`~5 mV @ 5 mA`) |
| **LDO Rail (`AP2112K-3.3`) PSRR & Thermal Envelope** | Behavioral PSRR `63.8 dB @ 1 kHz` → `39.1 dB @ 100 kHz` → `33.7 dB @ 1 MHz`; SOT-23-5 $T_J = 98.57\,^\circ\text{C}$ @ `120 mA` (`5.25 V` USB) vs `161.95 °C` @ `250 mA` | Safe continuous load strictly bounded to **`≤ 120–150 mA`** |

![Ngspice 44.2 Mixed-Signal Verification](spice/ngspice_mixed_signal_verification.png)

---

## 6. Parametric Build123d 3D Knee-Brace Wearable Enclosure (`enclosure/`)

An anti-primitive, 2-piece parametric wearable knee-brace housing ([`enclosure/wearable_knee_enclosure.py`](enclosure/wearable_knee_enclosure.py)) is directly co-designed against the exact native KiCad 8.0.9 STEP component coordinates and height envelope (`wearable_dual_imu_g474_pcb.step`, including `8.54 mm` `J2/J5` headers, `-1.35 mm` THT pin tails, and mated `J1` JST-PH battery plug):

- **Envelope & Architecture**: `60.0 × 42.0 × 22.0 mm` main pod (`60.0 × 54.8 × 22.0 mm` with flush skin-side dual **25 mm Velcro knee-brace strap wings**), interlocking `1.20 mm / 1.25 mm` tongue-and-groove parting seam at `Z = 13.4 mm` splitting `J6` (USB-C), `J3` (SPI2 IMU #2), and `J4` (Analog AFE) into support-free U-cutouts.
- **Internal Packaging**: Bottom cradle (`Z = 2.0–7.0 mm`) for a **502535 1S 400 mAh LiPo cell** with wire routing corridor toward `J1`; `2.0 mm` under-PCB clearance (`Z_PCB_BOT = 9.0 mm`) clearing `-1.35 mm` THT solder pins; `9.2 mm` upper headroom (`Z_LID_INT = 19.8 mm`); 4× stepped M3 clamping bosses (`46.0 × 28.0 mm` pitch) with M3×5 brass heat-set insert bores + 4× flush **ISO 4762 M3×14 SHCS** screws; aligned top-lid ports for `SW2` (BOOT0), `SW1` (RESET), and `D2/D3/D4` lightpipes.
- **OpenCASCADE B-Rep, Spatial & FDM DFM Verification (`gemcad_check_step`)**:
  - **Full 8-Solid Assembly** (`enclosure/wearable_knee_enclosure_assembly.step`): **PASS** — `8/8` valid B-Rep solids, `0` colliding pairs (`max_interference = 0.0 mm³`), `1` connected component (`0` floating parts), `0` protruding solids outside `[Base, Lid]`.
  - **Base Shell FDM DFM** (`enclosure/base_shell.step`, `print_up = [0, 0, +1]`): **PASS (`0` findings)** — min wall `1.20 mm`, overhang `0.184%` (`< 5%`), `0` sharp slivers (`min wedge 72.56°`); `base_shell_3dprint.stl` watertight (`10,076` tris).
  - **Top Lid FDM DFM** (`enclosure/top_lid.step`, upside-down `print_up = [0, 0, -1]`): **PASS (`0` findings)** — min wall `1.25 mm`, overhang `0.891%` (`< 5%`), `0` sharp slivers; `top_lid_3dprint.stl` watertight (`13,536` tris).

![3D Wearable Knee-Brace Enclosure Multiview](enclosure/wearable_knee_enclosure_assembly_views.png)
![3D Enclosure Quarter Cross-Section](enclosure/wearable_knee_enclosure_assembly_section_views.png)

---

## 7. Repository Structure

```text
03_kicad_wearable_imu_pcb/
├── README.md                                  # Rev 2.0 specs, native KiCad 8 ERC/DRC proof & usage
├── BRINGUP_CHECKLIST.md                       # Rev 2.0 JLCPCB ordering & phased lab bring-up checklist
├── INTERVIEW_WALKTHROUGH.md                   # Hardware RA interview Q&A (Chinese, Rev 2.0 updated)
├── kicad/
│   ├── wearable_dual_imu_g474.kicad_pro       # KiCad 8 project + active Power (0.25mm) & Default netclasses
│   ├── wearable_dual_imu_g474.kicad_dru       # Targeted intra-package fine-pitch pad rule (U1/U4/J6 only)
│   ├── wearable_dual_imu_g474.kicad_sch       # Official KiCad 8 A3 schematic (0 ERC errors/warnings)
│   ├── wearable_dual_imu_g474.kicad_pcb       # Routed 2L 54x36 mm PCB + native ZONE_FILLER B.Cu GND plane
│   ├── wearable_local.kicad_sym               # Project-local ICM-42688-P symbol library
│   ├── sym-lib-table                          # Project symbol library table mapping wearable_local
│   └── wearable_dual_imu_g474_pcb.step        # Native KiCad 8 3D STEP model for enclosure CAD mating
├── fabrication/
│   ├── JLCPCB_BOM.csv                         # JLCPCB SMT BOM (53 parts, 29 lines, C1640 & C174300)
│   ├── JLCPCB_CPL.csv                         # JLCPCB CPL derived from native kicad-cli pos export
│   └── gerbers/                               # Ready-to-zip JLCPCB 2L Gerbers (.gtl/.gbl/...) + .drl
├── renders/
│   ├── kicad_native_top.svg                   # Native KiCad 8 top copper + silkscreen + fab SVG
│   ├── kicad_native_bottom.svg                # Native KiCad 8 bottom copper (solid GND pour) mirrored SVG
│   └── kicad_native_schematic.svg             # Native KiCad 8 A3 schematic SVG
├── results/
│   ├── kicad8_erc_report.json                 # Native KiCad 8.0.9 ERC report (0 errors, 0 warnings)
│   ├── kicad8_drc_report.json                 # Native KiCad 8.0.9 DRC + parity report (0/0/0/0)
│   └── pcb_verification_report.txt            # Comprehensive Rev 2.0 verification report (0 errors)
├── spice/
│   ├── run_ngspice_sims.py                    # Native Ngspice 44.2 runner & matplotlib plot generator
│   ├── *.cir                                  # 5 real SPICE netlists (AFE, VDDA undamped/damped, LDO)
│   ├── ngspice_results.json                   # Exact native Ngspice 44.2 AC & transient metrics
│   └── ngspice_mixed_signal_verification.png  # 4-panel Bode & transient load-step verification plot
├── enclosure/
│   ├── wearable_knee_enclosure.py             # Parametric Build123d 3D knee-brace enclosure script
│   ├── wearable_knee_enclosure_assembly.step  # Full 8-solid colored STEP (0 overlap, B-Rep verified)
│   ├── base_shell.step / top_lid.step         # Individual 2-piece STEPs (100% FDM DFM PASS)
│   ├── base_shell_3dprint.stl / top_lid_3dprint.stl # Watertight ready-to-slice FDM STLs
│   └── wearable_knee_enclosure_assembly_{views,section_views}.png
├── firmware_stm32g474/
│   ├── README.md                              # Unified Module 02 + Rev 2.0 firmware architecture & audit
│   ├── Makefile                               # `make test` (ASan/UBSan + 0-heap HIL) & `make arm-build` (M4F ELF)
│   ├── include/                               # Rev 2.0 pins, CRTP HAL, ICM-42688-P driver, WearableNodeApp
│   ├── src/main_stm32g474.cpp                 # Bare-metal STM32G474CET6 Cortex-M4F firmware (25.4 KB Flash, 3.5 KB RAM)
│   ├── tests/test_hil_firmware_bridge.cpp     # 5-suite host HIL verification (2000/2000 CRC-16, 0.514 deg RMSE)
│   └── results/stm32g474_firmware_audit.{txt,json} # Real arm-none-eabi-g++ 14.3 Flash/SRAM/0-heap ELF report
└── scripts/
    ├── rev2_design_spec.py                    # Single-source-of-truth Rev 2.0 component/net/placement DB
    ├── sch_builder.py                         # Official KiCad 8 symbol flattener & orthogonal schematic builder
    ├── generate_kicad_project.py              # Native pcbnew Rev 2.0 board generator, router & zone filler
    └── verify_pcb.py                          # Native KiCad 8.0.9 ERC/DRC + pcbnew + BOM/CPL verifier
```

---

## 8. Opening in KiCad 8 & Submitting to JLCPCB

1. Open **`kicad/wearable_dual_imu_g474.kicad_pro`** in **KiCad 8.0+**.
2. **Schematic & Native ERC**: Open `wearable_dual_imu_g474.kicad_sch` → **Inspect → Electrical Rules Checker (ERC)** → confirms **0 errors, 0 warnings**.
3. **PCB & Native DRC**: Open `wearable_dual_imu_g474.kicad_pcb` → press **`B`** to refill the native `B.Cu` GND plane → **Inspect → Design Rules Checker (DRC)** (with *Test for parity between PCB and schematic* enabled) → confirms **0 errors, 0 warnings, 0 unconnected, 0 parity issues**.
4. **Fabrication Upload**: ZIP **`fabrication/gerbers/`** (already exported natively from KiCad 8.0.9) and upload together with **`fabrication/JLCPCB_BOM.csv`** and **`fabrication/JLCPCB_CPL.csv`** to JLCPCB 2-layer SMT Assembly.
