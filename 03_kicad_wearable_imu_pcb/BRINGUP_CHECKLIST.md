# JLCPCB Fabrication & Hardware Bring-Up Checklist (`wearable_dual_imu_g474` Rev 2.0)

> **HONEST HARDWARE STATUS: `Design & Native KiCad 8 ERC/DRC Verified — Pending Physical JLCPCB Fabrication & Bench Bring-Up`**
>
> All native **KiCad 8.0.9** pre-flight gates have passed (**0 ERC errors/warnings**, **0 DRC errors/warnings**, **0 unconnected items**, **0 schematic-parity issues**; reports saved in `results/kicad8_erc_report.json` and `results/kicad8_drc_report.json`). All physical checkboxes below are **unexecuted lab verification steps** prepared for first-article bring-up once JLCPCB prototypes arrive. Do **not** treat blank test slots as measured results until physically verified on the bench.

---

## Phase 1: Native KiCad 8 Pre-Flight & JLCPCB Ordering

- [x] **1.1 Native KiCad 8.0.9 Schematic ERC (`--severity-all`)**: Verified **0 errors, 0 warnings** (`results/kicad8_erc_report.json`; all official symbols + `wearable_local:ICM-42688-P`, `PWR_FLAG`, and exact `no_connect` markers).
- [x] **1.2 Native KiCad 8.0.9 Zone Fill & PCB DRC (`--schematic-parity --severity-all`)**: Verified **0 errors, 0 warnings, 0 unconnected items, 0 schematic-parity issues** (`results/kicad8_drc_report.json`) with active `Power` netclass (`0.25 mm` clearance, `0.40 mm` width) and native `ZONE_FILLER` continuous `B.Cu` GND plane (`1,603.8 mm²`).
- [x] **1.3 Native Gerber, Drill & 3D STEP Generation**: Exported JLCPCB 2-layer Gerbers (`fabrication/gerbers/*.gtl/.gbl/.gts/.gbs/.gto/.gbo/.gtp/.gm1`), Excellon drill (`wearable_dual_imu_g474.drl`, including true oval USB-C slots), and 3D STEP (`kicad/wearable_dual_imu_g474_pcb.step`).
- [ ] **1.4 ZIP & Upload Bare-Board Gerbers to JLCPCB**:
  - Board outline: **`54.0 mm × 36.0 mm`** (`R = 2.0 mm` corners, 4× M3 `3.2 mm` NPTH holes at `46.0 × 28.0 mm` pitch).
  - Recommended JLCPCB bare-board specs: **2 Layers, FR-4 TG155, 1.6 mm, 1 oz Cu, Lead-Free HASL or ENIG** (ENIG strongly recommended for flat `LGA-14` `ICM-42688-P` solder joints!).
- [ ] **1.5 Upload SMT Assembly Files (`fabrication/JLCPCB_BOM.csv` & `fabrication/JLCPCB_CPL.csv`)**:
  - Enable **PCBA → Top Side** (all **53** electrical components across **29** BOM lines are single-sided Top mount!).
  - Double-check Rev 2.0 critical BOM lines in JLCPCB parts matching:
    - [ ] `C12, C13` (`12 pF 50V C0G 0603`): **`C1640`** (Samsung `CL10C120JB8NNNC` — fixed from Rev 1.0!).
    - [ ] `R16` (`1.0 Ω ±1% 0603` VDDA damping resistor): **`C174300`** (Fenghua `RS-03L1R00FT`).
  - Inspect **JLCPCB 3D Placement Preview** and verify pin-1 / cathode rotation on every polarized part:
    - [ ] `U1` (`STM32G474CET6`, `C730125`): Pin 1 dot at Bottom-Left (`rot = 90°` in KiCad).
    - [ ] `U4` (`ICM-42688-P`, `C1850418`): Pin 1 (`AP_SDO`) at Top-Left (`rot = 0°`).
    - [ ] `U2` (`MCP73831`, `C424093`), `U3` (`AP2112K-3.3`, `C51118`), `U5` (`USBLC6-2SC6`, `C7519`), `Q1` (`AO3401A`, `C15127`): Pin 1 matches silkscreen dot.
    - [ ] `D1` (`B5819W`, `C8598`): Cathode band on Pin 1 (`V_SYS`, right side at `rot = 180°`).
    - [ ] `D2`, `D3`, `D4` (`0603 LEDs`): Cathode green mark aligns with Pin 1.
    - [ ] `J6` (`TYPE-C-31-M-12`, `C165948`): Receptacle opening faces Left board edge (`rot = 270°`, true oval shield slots).
    - [ ] `J1` (`S2B-PH-SM4-TB`, top edge `rot = 180°`), `J3` (`SM06B-SRSS-TB`, right edge `rot = 90°`), `J4` (`SM03B-SRSS-TB`, right edge `rot = 90°`): Shrouded cable openings face outward toward board edges.
  - Note: `J2` (`1×5 2.54 mm SWD`) and `J5` (`1×4 2.54 mm UART`) are through-hole headers (can be hand-soldered in lab to reduce PCBA fee).

---

## Phase 2: Visual Inspection & Unpowered Continuity Screening (BEFORE Applying Power!)

Perform under magnification (stereo microscope / loupe) and with a digital multimeter (DMM) in resistance/diode mode:

- [ ] **2.1 Solder-Bridge Inspection**: Inspect `U1` LQFP-48 (`0.50 mm` pitch), `J6` USB-C rear pins (`0.50 mm` pitch), and `U4` LGA-14 perimeter fillets for solder bridges or tombstoned `0603` passives (`R16`, `FB1`, `C12`, `C13`).
- [ ] **2.2 Rail-to-GND Resistance Check (Unpowered, No Battery, No USB)**:
  - [ ] `5V_VBUS` to `GND`: `_______ kΩ` (Expected: `~10 kΩ` due to `R4` pull-down; must NOT be `< 100 Ω`!)
  - [ ] `VBAT` (`J1.1`) to `GND` (`J1.2`): `_______ kΩ` (Expected: `> 10 kΩ` / open)
  - [ ] `V_SYS` (`D1` cathode) to `GND`: `_______ kΩ` (Expected: `> 10 kΩ`)
  - [ ] `3V3` (`J2.1`) to `GND` (`J2.5`): `_______ kΩ` (Expected: `> 1 kΩ`; diode-mode red-on-GND drops `~0.45–0.65 V`)
  - [ ] `VDDA` (`J4.1`) to `GND` (`J4.3`): `_______ kΩ` (Expected: `> 1 kΩ`)
  - [ ] **`3V3` to `VDDA` series path (`FB1 + R16`)**: `_______ Ω` (Expected: **`~1.3–1.6 Ω`** = `FB1` DCR `~0.35 Ω` + **`R16 = 1.00 Ω ±1%`**! Confirms `R16` is soldered and not open/wrong value!)
- [ ] **2.3 USB-C CC Pull-Down Check**:
  - [ ] `USB_CC1` (`R1.1`) to `GND`: `_______ kΩ` (Expected: `5.10 kΩ ± 2%`)
  - [ ] `USB_CC2` (`R2.1`) to `GND`: `_______ kΩ` (Expected: `5.10 kΩ ± 2%`)

---

## Phase 3: Phased Power-On, Thermal Envelope & Rail Verification

> **Safety Rule**: Power first via a USB-C power meter or current-limited `5.0 V` bench supply capped at **`100 mA`** with **NO LiPo battery attached**.
>
> **Thermal Envelope (`U3: AP2112K-3.3` in `SOT-23-5`)**: Keep continuous `3V3` total board + expansion load **`≤ 120–150 mA`** when powered from `5.25 V` USB (`T_J = 98.6 °C` @ `120 mA` continuous; typical MCU + dual ICM-42688-P draw is `45–80 mA`). Do NOT power high-current Wi-Fi bursts (`> 200 mA` continuous) from `J5` `3V3` while on `5 V` USB without external regulation.

- [ ] **3.1 USB-C Only Power-Up (No LiPo)**:
  - [ ] Quiescent input current (blank MCU): `_______ mA` (Expected: `~12–25 mA` including green `D2` PWR LED)
  - [ ] `5V_VBUS` rail: `_______ V` (Expected: `5.00 V ± 0.25 V`)
  - [ ] `V_SYS` (`D1` cathode): `_______ V` (Expected: `4.55–4.75 V`, one Schottky drop below `5V_VBUS`)
  - [ ] `3V3` (`J2.1`): `_______ V` (Expected: `3.30 V ± 0.06 V`)
  - [ ] `VDDA` (`J4.1`): `_______ V` (Expected: `3.30 V ± 0.06 V`, within `5–10 mV` of `3V3` under `< 5 mA` analog draw)
  - [ ] Green PWR LED (`D2`) illuminates steadily; `U3` (`AP2112K-3.3`) and `U1` (`STM32G474`) stay cool to the touch (`< 40 °C` at idle).
- [ ] **3.2 Oscilloscope Noise, VDDA Damping & Reset Verification**:
  - [ ] Probe `3V3` and `VDDA` (AC-coupled, 20 MHz BW limit, short ground spring): peak-to-peak ripple `_______ mVpp` (Target: `< 20 mVpp` on `3V3`, `< 10 mVpp` on `VDDA`; confirm zero `~156 kHz` ringing thanks to `R16 = 1.0 Ω` damping!).
  - [ ] Probe `NRST` (`J2.4`): reads `3.30 V` idle, drops cleanly to `0.0 V` while holding `SW1` (`RESET`), rises monotonically on release (`τ ≈ 1 ms`).
  - [ ] Probe `BOOT0` (`R7.1`): reads `0.0 V` idle, rises to `3.30 V` while holding `SW2` (`BOOT0`).
- [ ] **3.3 1S LiPo Battery & AN1149 Power-Path Verification**:
  - [ ] **DOUBLE-CHECK LIPO POLARITY BEFORE PLUGGING INTO `J1`**! (`J1 Pin 1 = VBAT (+)`, `J1 Pin 2 = GND (-)` — verify your battery pigtail matches before mating!)
  - [ ] Battery-only test (USB unplugged): `V_SYS` = `_______ V` (Expected: `VBAT - < 10 mV` across `Q1` `AO3401A`), `3V3` = `_______ V` (`3.30 V`), `5V_VBUS` = `_______ V` (`< 0.05 V`, zero reverse leakage through `D1`).
  - [ ] USB + partially discharged LiPo (`< 4.0 V`): Amber `D3` CHG LED illuminates; measured LiPo charge current = `_______ mA` (Expected: `196 mA ± 10%` set by `R3 = 5.1 kΩ`). Confirm `D3` extinguishes automatically at `4.20 V` termination.

---

## Phase 4: SWD Debug, Clock & Peripheral Bring-Up (`STM32CubeIDE`)

### 4.1 ST-LINK SWD Connection (`J2`)
Connect ST-LINK V2/V3 to `J2`:
- `J2.1` → `3V3` (`VAPP` target voltage sense)
- `J2.2` → `SWDIO` (`PA13`)
- `J2.3` → `SWCLK` (`PA14`)
- `J2.4` → `NRST` (`PG10-NRST`)
- `J2.5` → `GND`

- [ ] Open **STM32CubeProgrammer** → **Connect (SWD, Hardware Reset)** → verify Device ID matches **`STM32G474xx` (`0x469`)**, Flash size `512 KB`.
- [ ] Flash minimal blinky firmware toggling `PB9` (`D4` Blue STAT LED) at `2 Hz` with **HSE 24 MHz → PLL 170 MHz** clock tree. Verify `D4` blinks cleanly and HSE locks reliably with `12 pF` C0G load caps (`C12, C13`, `C1640`).

### 4.2 On-Board IMU #1 (`U4: ICM-42688-P`) `WHO_AM_I` Bring-Up Test (`SPI1`)
Configure `SPI1`: Full-Duplex Master, **8-bit**, **Mode 3** (CPOL=1, CPHA=1) or Mode 0, prescaler `/32` (`~5.3 MHz` initial bring-up; up to `24 MHz`), `PA5=SCK`, `PA6=MISO`, `PA7=MOSI`, `PA4=CS1` (GPIO output idle HIGH), `PB0=EXTI0` (Rising-edge DRDY).

```c
/* Minimal ICM-42688-P SPI1 WHO_AM_I Bring-Up Check (Expected Return: 0x47) */
#define ICM42688_REG_WHO_AM_I  0x75U
#define ICM42688_WHO_AM_I_VAL  0x47U

uint8_t icm42688_read_reg(SPI_HandleTypeDef *hspi, uint8_t reg) {
    uint8_t tx[2] = { (uint8_t)(reg | 0x80U), 0x00U };
    uint8_t rx[2] = { 0x00U, 0x00U };

    HAL_GPIO_WritePin(GPIOA, GPIO_PIN_4, GPIO_PIN_RESET);   // CS1 LOW
    HAL_SPI_TransmitReceive(hspi, tx, rx, 2U, 10U);
    HAL_GPIO_WritePin(GPIOA, GPIO_PIN_4, GPIO_PIN_SET);     // CS1 HIGH
    return rx[1];
}

void bringup_verify_imu1(SPI_HandleTypeDef *hspi1) {
    HAL_Delay(10); // > 1 ms POR settling time per TDK DS-000347
    uint8_t id = icm42688_read_reg(hspi1, ICM42688_REG_WHO_AM_I);
    if (id == ICM42688_WHO_AM_I_VAL) {
        HAL_GPIO_WritePin(GPIOB, GPIO_PIN_9, GPIO_PIN_SET); // PASS: Blue STAT LED ON
    } else {
        while (1) {
            HAL_GPIO_TogglePin(GPIOB, GPIO_PIN_9);          // FAIL: fast blink
            HAL_Delay(100);
        }
    }
}
```

- [ ] **SPI1 `WHO_AM_I` (`0x75`)**: Read value = `0x____` (Expected: **`0x47`**).
- [ ] **IMU #1 `INT1` DRDY (`PB0`)**: Enable `1 kHz` UI Data Ready on `INT1` → verify clean `1.000 kHz` interrupt pulse on `PB0`.
- [ ] **Gravity Sanity Check**: Board flat on bench → verify `accel_z ≈ +1.00 g` (`±0.05 g`), gyro bias `< ±2 dps`.

### 4.3 Off-Board Dual-IMU #2 (`J3`, `SPI2`) & Analog Biosignal (`J4`, `PA0`) Bring-Up
- [ ] Connect external shank `ICM-42688-P` breakout to **`J3`** (`JST-SH 6P`: `1=3V3, 2=GND, 3=CS2, 4=SCK2, 5=MISO2, 6=MOSI2`) → verify `SPI2` `WHO_AM_I == 0x47` and probe `SPI2_SCK_EXT` at `J3.4` to confirm `22 Ω` series damping (`R11–R14`) keeps overshoot `< 10%`.
- [ ] Inject `1.65 V DC + 0.5 Vpp` sine sweep (`50 Hz`, `500 Hz`, `1.59 kHz`, `10 kHz`) into **`J4.2`** (`BIO_AIN_RAW`) → sample `PA0` (`ADC1_IN1`) at `10 kSPS` and verify `-3 dB` cutoff near **`1.59 kHz`** (`R15 = 1 kΩ`, `C17 = 100 nF`).
- [ ] Verify **`USART1`** (`J5`: `PA9 TX / PA10 RX`) and native **USB-C CDC** (`PA11/PA12`) stream synchronized dual-IMU + ADC frames cleanly to host PC.

---

## Phase 5: 3D-Printed Knee-Brace Enclosure Trial Fit (`enclosure/`)

> Print directly from the OpenCASCADE FDM-DFM-verified watertight STLs (`0` findings, `< 1%` overhang):

- [ ] **5.1 Slice & Print 2-Piece Housing (PETG or PLA+, 0.4 mm nozzle, 0.2 mm layer, 3 perimeters, 20% gyroid infill, NO supports required)**:
  - [ ] `enclosure/base_shell_3dprint.stl` — flat bottom (`Z = 0`) on build plate (`10,076` tris, watertight).
  - [ ] `enclosure/top_lid_3dprint.stl` — upside-down (`Z_LID_TOP` flat roof on build plate; `13,536` tris, watertight).
- [ ] **5.2 Hardware Installation & Mechanical Fit Check**:
  - [ ] Press **4× M3×5 mm brass heat-set inserts** (`OD 4.6 mm` / `Ø 4.0 mm` boss bore) flush into the 4 base bosses (`46.0 × 28.0 mm` pitch) using a soldering iron at `210–230 °C`.
  - [ ] Seat **1S 400 mAh `502535` LiPo pouch cell** (`35 × 25 × 5 mm`) inside the bottom cradle (`Z = 2.0–7.0 mm`), routing its JST-PH lead cleanly through the `-X/+Y` wire corridor to `J1`.
  - [ ] Mount Rev 2.0 PCB (`54 × 36 mm`) onto the 4 base bosses; verify zero interference between `J2/J5` THT pin tails and LiPo pouch, and verify USB-C (`J6`), `J3` (SPI2), and `J4` (Analog) align cleanly with side wall cutouts.
  - [ ] Close top lid onto interlocking tongue-and-groove lip (`Z = 13.4 mm`); install **4× ISO 4762 M3×14 SHCS** flush into top counterbores (`0.2 mm` recess); test tactile actuation of `SW1` (RESET) / `SW2` (BOOT0) and visibility of `D2/D3/D4` LEDs.
  - [ ] Thread **25 mm anti-slip elastic Velcro knee-brace straps** through both `+Y/-Y` strap loops and verify comfortable skin-side chamfer clearance during knee flexion.
