#!/usr/bin/env python3
"""
Single Source of Truth for Wearable Dual-IMU & Analog Biosignal PCB (Rev 2.0)
- Board: 54.0 mm x 36.0 mm, R = 2.0 mm corners, 4x M3 (3.2 mm NPTH) at 46.0 x 28.0 mm pitch
- 53 electrical components (29 unique BOM lines) + 4 mechanical M3 mounting holes = 57 footprints
- 100% official KiCad 8.0.9 footprints & symbols (+ project-local wearable_local:ICM-42688-P)
- Key Rev 2.0 fixes:
    * C12, C13 (12 pF 50V C0G 0603): fixed LCSC C1640 (Samsung CL10C120JB8NNNC)
    * R16 (1.0R 1% 0603): added LCSC C174300 (Fenghua RS-03L1R00FT) between FB1 and VDDA (Q=0.67, 0 dB peaking)
    * SW1, SW2: official Switch:SW_Push + Button_Switch_SMD:SW_Push_1P1T_XKB_TS-1187A
    * J6: official Connector:USB_C_Receptacle_USB2.0_16P + USB_C_Receptacle_HRO_TYPE-C-31-M-12 (shield S1, true oval slots)
    * J1/J3/J4: official Connector_Generic_MountingPin + official JST SMD footprints
    * Power netclass (0.25 mm clearance, 0.40 mm track width) bound to GND, 5V_VBUS, V_SYS, VBAT, 3V3, VDDA, VDDA_MID
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

PROJECT_NAME = "wearable_dual_imu_g474"

# Board outline in KiCad A4/sheet coordinates
BOARD_X0 = 100.0
BOARD_Y0 = 80.0
BOARD_W = 54.0
BOARD_H = 36.0
CORNER_R = 2.0

POWER_NETS = {"GND", "5V_VBUS", "V_SYS", "VBAT", "3V3", "VDDA", "VDDA_MID"}

# Mounting hole centers (board-local mm): symmetrical 46.0 x 28.0 mm pitch, 4.0 mm inset from edges
MOUNTING_HOLES = [
    ("H1", 4.0, 4.0),
    ("H2", 50.0, 4.0),
    ("H3", 4.0, 32.0),
    ("H4", 50.0, 32.0),
]


@dataclass
class ComponentSpec:
    ref: str
    value: str
    sch_sym: str
    fp_name: str
    lcsc: str
    comment: str
    bx: float
    by: float
    rot: float
    pins: Dict[str, str]
    description: str = ""
    jlcpcb_tier: str = "Basic"
    exclude_bom: bool = False
    jlcpcb_rot_offset: float = 0.0  # Rotation correction from KiCad footprint orientation to JLCPCB CPL


def get_components() -> List[ComponentSpec]:
    # Exact verified STM32G474CET6 LQFP-48 pinout (ST DS12288 & KiCad 8 MCU_ST_STM32G4:STM32G474CETx)
    u1_pins: Dict[str, str] = {str(i): "" for i in range(1, 49)}
    u1_pins.update(
        {
            "1": "3V3",          # VBAT -> 3V3
            "5": "HSE_IN",       # PF0-OSC_IN
            "6": "HSE_OUT",      # PF1-OSC_OUT
            "7": "NRST",         # PG10-NRST
            "8": "BIO_ADC_IN",   # PA0 / ADC1_IN1 (sEMG/ECG analog front-end)
            "12": "SPI1_CS1",    # PA4 / SPI1_NSS (On-board ICM-42688-P)
            "13": "SPI1_SCK",    # PA5 / SPI1_SCK
            "14": "SPI1_MISO",   # PA6 / SPI1_MISO
            "15": "SPI1_MOSI",   # PA7 / SPI1_MOSI
            "16": "IMU1_INT1",   # PB0 / EXTI0 DRDY hardware interrupt
            "19": "GND",         # VSSA
            "20": "VDDA",        # VREF+ -> VDDA
            "21": "VDDA",        # VDDA (damped ferrite-filtered 3.3V analog rail)
            "23": "GND",         # VSS
            "24": "3V3",         # VDD
            "26": "SPI2_CS2",    # PB12 / SPI2_NSS (Off-board IMU #2)
            "27": "SPI2_SCK",    # PB13 / SPI2_SCK
            "28": "SPI2_MISO",   # PB14 / SPI2_MISO
            "29": "SPI2_MOSI",   # PB15 / SPI2_MOSI
            "31": "UART1_TX",    # PA9 / USART1_TX (BLE/UART telemetry)
            "32": "UART1_RX",    # PA10 / USART1_RX
            "33": "USB_DM",      # PA11 / USB_DM (USB 2.0 FS CDC / DFU)
            "34": "USB_DP",      # PA12 / USB_DP
            "35": "GND",         # VSS
            "36": "3V3",         # VDD
            "37": "SWDIO",       # PA13 / SWDIO
            "38": "SWCLK",       # PA14 / SWCLK
            "45": "BOOT0",       # PB8-BOOT0
            "46": "LED_STAT",    # PB9 / Status heartbeat LED
            "47": "GND",         # VSS
            "48": "3V3",         # VDD
        }
    )

    # Verified ICM-42688-P LGA-14 pinout (TDK DS-000347)
    u4_pins = {
        "1": "SPI1_MISO",  # AP_SDO
        "2": "GND",        # RESV -> GND
        "3": "GND",        # RESV -> GND
        "4": "IMU1_INT1",  # INT1 DRDY -> PB0
        "5": "3V3",        # VDDIO
        "6": "GND",        # GND
        "7": "GND",        # RESV -> GND
        "8": "3V3",        # VDD
        "9": "GND",        # INT2/FSYNC unused -> GND
        "10": "GND",       # RESV -> GND
        "11": "GND",       # RESV -> GND
        "12": "SPI1_CS1",  # AP_CS
        "13": "SPI1_SCK",  # AP_SCLK
        "14": "SPI1_MOSI", # AP_SDI
    }

    comps: List[ComponentSpec] = [
        # ---- SUBSYSTEM 1: USB-C, ESD, LiPo Charger & Auto Power-Path + LDO ----
        ComponentSpec(
            ref="J6",
            value="TYPE-C-31-M-12",
            sch_sym="Connector:USB_C_Receptacle_USB2.0_16P",
            fp_name="Connector_USB:USB_C_Receptacle_HRO_TYPE-C-31-M-12",
            lcsc="C165948",
            comment="USB-C 16P Receptacle (HRO TYPE-C-31-M-12)",
            bx=4.7,
            by=18.0,
            rot=270.0,
            pins={
                "A1": "GND", "B12": "GND", "A12": "GND", "B1": "GND", "S1": "GND",
                "A4": "5V_VBUS", "B9": "5V_VBUS", "A9": "5V_VBUS", "B4": "5V_VBUS",
                "A5": "USB_CC1", "B5": "USB_CC2",
                "A6": "USB_DP_RAW", "B6": "USB_DP_RAW",
                "A7": "USB_DM_RAW", "B7": "USB_DM_RAW",
                "A8": "", "B8": "",
            },
            description="USB Type-C 2.0 16-pin receptacle (true oval shield slots)",
            jlcpcb_tier="Extended",
            jlcpcb_rot_offset=0.0,
        ),
        ComponentSpec(
            ref="R1",
            value="5.1k",
            sch_sym="Device:R",
            fp_name="Resistor_SMD:R_0603_1608Metric",
            lcsc="C23186",
            comment="5.1k 1% 0603",
            bx=13.2,
            by=14.2,
            rot=0.0,
            pins={"1": "USB_CC1", "2": "GND"},
            description="USB-C CC1 5V UFP pull-down resistor",
        ),
        ComponentSpec(
            ref="R2",
            value="5.1k",
            sch_sym="Device:R",
            fp_name="Resistor_SMD:R_0603_1608Metric",
            lcsc="C23186",
            comment="5.1k 1% 0603",
            bx=13.2,
            by=21.8,
            rot=0.0,
            pins={"1": "USB_CC2", "2": "GND"},
            description="USB-C CC2 5V UFP pull-down resistor",
        ),
        ComponentSpec(
            ref="U5",
            value="USBLC6-2SC6",
            sch_sym="Power_Protection:USBLC6-2SC6",
            fp_name="Package_TO_SOT_SMD:SOT-23-6",
            lcsc="C7519",
            comment="USBLC6-2SC6 ESD TVS SOT-23-6",
            bx=14.0,
            by=18.0,
            rot=0.0,
            pins={
                "1": "USB_DP_RAW",
                "2": "GND",
                "3": "USB_DM_RAW",
                "4": "USB_DM",
                "5": "5V_VBUS",
                "6": "USB_DP",
            },
            description="USB 2.0 low-capacitance ESD protection array",
            jlcpcb_rot_offset=180.0,  # JLCPCB SOT-23-6 Pin 1 orientation offset
        ),
        ComponentSpec(
            ref="J1",
            value="JST-PH-2P",
            sch_sym="Connector_Generic_MountingPin:Conn_01x02_MountingPin",
            fp_name="Connector_JST:JST_PH_S2B-PH-SM4-TB_1x02-1MP_P2.00mm_Horizontal",
            lcsc="C295747",
            comment="JST-PH 2P 2.0mm SMD (S2B-PH-SM4-TB)",
            bx=13.0,
            by=5.8,
            rot=180.0,
            pins={"1": "VBAT", "2": "GND", "MP": "GND"},
            description="1S 3.7V LiPo battery header",
            jlcpcb_tier="Extended",
            jlcpcb_rot_offset=180.0,
        ),
        ComponentSpec(
            ref="U2",
            value="MCP73831-2-OT",
            sch_sym="Battery_Management:MCP73831-2-OT",
            fp_name="Package_TO_SOT_SMD:SOT-23-5",
            lcsc="C424093",
            comment="MCP73831T-2ACI/OT LiPo Charger SOT-23-5",
            bx=18.6,
            by=13.4,
            rot=0.0,
            pins={
                "1": "CHG_STAT",
                "2": "GND",
                "3": "VBAT",
                "4": "5V_VBUS",
                "5": "CHG_PROG",
            },
            description="1S 4.2V CC/CV LiPo linear battery charger (196 mA)",
            jlcpcb_tier="Extended",
            jlcpcb_rot_offset=180.0,
        ),
        ComponentSpec(
            ref="C1",
            value="4.7uF",
            sch_sym="Device:C",
            fp_name="Capacitor_SMD:C_0805_2012Metric",
            lcsc="C1779",
            comment="4.7uF 25V X5R 0805",
            bx=18.6,
            by=17.4,
            rot=0.0,
            pins={"1": "5V_VBUS", "2": "GND"},
            description="LiPo charger VBUS input bypass capacitor",
        ),
        ComponentSpec(
            ref="C2",
            value="4.7uF",
            sch_sym="Device:C",
            fp_name="Capacitor_SMD:C_0805_2012Metric",
            lcsc="C1779",
            comment="4.7uF 25V X5R 0805",
            bx=19.8,
            by=8.6,
            rot=0.0,
            pins={"1": "VBAT", "2": "GND"},
            description="LiPo charger VBAT output stability capacitor",
        ),
        ComponentSpec(
            ref="R3",
            value="5.1k",
            sch_sym="Device:R",
            fp_name="Resistor_SMD:R_0603_1608Metric",
            lcsc="C23186",
            comment="5.1k 1% 0603",
            bx=21.8,
            by=13.2,
            rot=90.0,
            pins={"1": "CHG_PROG", "2": "GND"},
            description="MCP73831 charge current set resistor (196 mA)",
        ),
        ComponentSpec(
            ref="R5",
            value="1k",
            sch_sym="Device:R",
            fp_name="Resistor_SMD:R_0603_1608Metric",
            lcsc="C21190",
            comment="1k 1% 0603",
            bx=6.4,
            by=11.0,
            rot=0.0,
            pins={"1": "5V_VBUS", "2": "LED_CHG_A"},
            description="Charge status LED current limiter",
        ),
        ComponentSpec(
            ref="D3",
            value="LED_AMBER",
            sch_sym="Device:LED",
            fp_name="LED_SMD:LED_0603_1608Metric",
            lcsc="C72038",
            comment="Yellow/Amber LED 0603 (19-213/Y2C)",
            bx=11.6,
            by=12.1,
            rot=180.0,
            pins={"1": "CHG_STAT", "2": "LED_CHG_A"},
            description="LiPo charging indicator LED (active low)",
            jlcpcb_rot_offset=180.0,
        ),
        ComponentSpec(
            ref="D1",
            value="B5819W",
            sch_sym="Device:D_Schottky",
            fp_name="Diode_SMD:D_SOD-123",
            lcsc="C8598",
            comment="B5819W 40V 1A Schottky SOD-123",
            bx=11.0,
            by=25.4,
            rot=180.0,
            pins={"1": "V_SYS", "2": "5V_VBUS"},
            description="USB power-path OR-ing Schottky diode",
            jlcpcb_rot_offset=180.0,
        ),
        ComponentSpec(
            ref="Q1",
            value="AO3401A",
            sch_sym="Transistor_FET:AO3401A",
            fp_name="Package_TO_SOT_SMD:SOT-23",
            lcsc="C15127",
            comment="AO3401A P-MOSFET -30V -4A SOT-23",
            bx=17.0,
            by=25.4,
            rot=0.0,
            pins={"1": "5V_VBUS", "2": "V_SYS", "3": "VBAT"},
            description="AN1149 auto USB/LiPo load-sharing P-MOSFET",
            jlcpcb_rot_offset=180.0,
        ),
        ComponentSpec(
            ref="R4",
            value="10k",
            sch_sym="Device:R",
            fp_name="Resistor_SMD:R_0603_1608Metric",
            lcsc="C25804",
            comment="10k 1% 0603",
            bx=11.0,
            by=28.2,
            rot=0.0,
            pins={"1": "5V_VBUS", "2": "GND"},
            description="Q1 gate pull-down when USB unplugged",
        ),
        ComponentSpec(
            ref="U3",
            value="AP2112K-3.3",
            sch_sym="Regulator_Linear:AP2112K-3.3",
            fp_name="Package_TO_SOT_SMD:SOT-23-5",
            lcsc="C51118",
            comment="AP2112K-3.3TRG1 3.3V 600mA LDO SOT-23-5",
            bx=14.4,
            by=32.4,
            rot=0.0,
            pins={"1": "V_SYS", "2": "GND", "3": "V_SYS", "4": "", "5": "3V3"},
            description="Low-noise 3.3V LDO (safe <=120-150 mA @ 5.25V USB)",
            jlcpcb_rot_offset=180.0,
        ),
        ComponentSpec(
            ref="C3",
            value="1uF",
            sch_sym="Device:C",
            fp_name="Capacitor_SMD:C_0603_1608Metric",
            lcsc="C15849",
            comment="1uF 25V X5R 0603",
            bx=10.2,
            by=32.4,
            rot=90.0,
            pins={"1": "V_SYS", "2": "GND"},
            description="LDO input decoupling capacitor",
        ),
        ComponentSpec(
            ref="C4",
            value="10uF",
            sch_sym="Device:C",
            fp_name="Capacitor_SMD:C_0603_1608Metric",
            lcsc="C19702",
            comment="10uF 10V X5R 0603",
            bx=18.2,
            by=32.8,
            rot=90.0,
            pins={"1": "3V3", "2": "GND"},
            description="LDO main 3.3V output bulk capacitor",
        ),
        ComponentSpec(
            ref="C5",
            value="1uF",
            sch_sym="Device:C",
            fp_name="Capacitor_SMD:C_0603_1608Metric",
            lcsc="C15849",
            comment="1uF 25V X5R 0603",
            bx=18.2,
            by=29.2,
            rot=0.0,
            pins={"1": "3V3", "2": "GND"},
            description="LDO high-frequency output bypass capacitor",
        ),
        ComponentSpec(
            ref="R8",
            value="1k",
            sch_sym="Device:R",
            fp_name="Resistor_SMD:R_0603_1608Metric",
            lcsc="C21190",
            comment="1k 1% 0603",
            bx=6.4,
            by=25.4,
            rot=0.0,
            pins={"1": "3V3", "2": "LED_PWR_A"},
            description="3.3V power indicator LED resistor",
        ),
        ComponentSpec(
            ref="D2",
            value="LED_GREEN",
            sch_sym="Device:LED",
            fp_name="LED_SMD:LED_0603_1608Metric",
            lcsc="C72043",
            comment="Green LED 0603 (19-217/GHC)",
            bx=6.4,
            by=27.6,
            rot=0.0,
            pins={"1": "GND", "2": "LED_PWR_A"},
            description="3.3V rail power-good indicator LED",
            jlcpcb_rot_offset=180.0,
        ),

        # ---- SUBSYSTEM 2: Damped Analog VDDA Filter (FB1 + R16 + C6 + C7) ----
        ComponentSpec(
            ref="FB1",
            value="600R@100MHz",
            sch_sym="Device:FerriteBead",
            fp_name="Inductor_SMD:L_0603_1608Metric",
            lcsc="C1002",
            comment="Ferrite Bead 600R@100MHz 200mA 0603 (GZ1608D601TF)",
            bx=36.6,
            by=12.6,
            rot=0.0,
            pins={"1": "3V3", "2": "VDDA_MID"},
            description="Ferrite bead isolating analog VDDA from digital 3V3",
        ),
        ComponentSpec(
            ref="R16",
            value="1.0R",
            sch_sym="Device:R",
            fp_name="Resistor_SMD:R_0603_1608Metric",
            lcsc="C174300",
            comment="1.0R 1% 0603 (Fenghua RS-03L1R00FT)",
            bx=40.0,
            by=12.6,
            rot=0.0,
            pins={"1": "VDDA_MID", "2": "VDDA"},
            description="Series damping resistor (damps FB1+C6/C7 Q 2.42->0.67, 0 dB peaking)",
        ),
        ComponentSpec(
            ref="C6",
            value="1uF",
            sch_sym="Device:C",
            fp_name="Capacitor_SMD:C_0603_1608Metric",
            lcsc="C15849",
            comment="1uF 25V X5R 0603",
            bx=38.0,
            by=15.4,
            rot=0.0,
            pins={"1": "VDDA", "2": "GND"},
            description="VDDA analog supply bulk decoupling",
        ),
        ComponentSpec(
            ref="C7",
            value="100nF",
            sch_sym="Device:C",
            fp_name="Capacitor_SMD:C_0603_1608Metric",
            lcsc="C14663",
            comment="100nF 50V X7R 0603",
            bx=34.8,
            by=15.6,
            rot=90.0,
            pins={"1": "VDDA", "2": "GND"},
            description="VDDA/VREF+ high-frequency decoupling (<4 mm from U1.20/21)",
        ),

        # ---- SUBSYSTEM 3: MCU Core (STM32G474CET6 @ rot=90 deg + Decoupling + HSE + UI) ----
        ComponentSpec(
            ref="U1",
            value="STM32G474CET6",
            sch_sym="MCU_ST_STM32G4:STM32G474CETx",
            fp_name="Package_QFP:LQFP-48_7x7mm_P0.5mm",
            lcsc="C730125",
            comment="STM32G474CET6 Cortex-M4F 170MHz LQFP-48",
            bx=28.0,
            by=16.5,
            rot=90.0,
            pins=u1_pins,
            description="Main MCU: 170 MHz Cortex-M4F, FMAC/CORDIC, 512KB Flash",
            jlcpcb_tier="Extended",
            jlcpcb_rot_offset=270.0,  # JLCPCB LQFP-48 Pin 1 offset
        ),
        ComponentSpec(
            ref="C8",
            value="100nF",
            sch_sym="Device:C",
            fp_name="Capacitor_SMD:C_0603_1608Metric",
            lcsc="C14663",
            comment="100nF 50V X7R 0603",
            bx=22.4,
            by=22.6,
            rot=180.0,
            pins={"1": "3V3", "2": "GND"},
            description="MCU VDD/VBAT (Pin 1/48) decoupling capacitor",
        ),
        ComponentSpec(
            ref="C9",
            value="100nF",
            sch_sym="Device:C",
            fp_name="Capacitor_SMD:C_0603_1608Metric",
            lcsc="C14663",
            comment="100nF 50V X7R 0603",
            bx=35.2,
            by=10.0,
            rot=0.0,
            pins={"1": "3V3", "2": "GND"},
            description="MCU VDD (Pin 24) decoupling capacitor",
        ),
        ComponentSpec(
            ref="C10",
            value="100nF",
            sch_sym="Device:C",
            fp_name="Capacitor_SMD:C_0603_1608Metric",
            lcsc="C14663",
            comment="100nF 50V X7R 0603",
            bx=24.4,
            by=8.6,
            rot=180.0,
            pins={"1": "3V3", "2": "GND"},
            description="MCU VDD (Pin 36) decoupling capacitor",
        ),
        ComponentSpec(
            ref="C11",
            value="4.7uF",
            sch_sym="Device:C",
            fp_name="Capacitor_SMD:C_0805_2012Metric",
            lcsc="C1779",
            comment="4.7uF 25V X5R 0805",
            bx=32.6,
            by=8.2,
            rot=0.0,
            pins={"1": "3V3", "2": "GND"},
            description="MCU VDD bulk decoupling capacitor",
        ),
        ComponentSpec(
            ref="Y1",
            value="24MHz",
            sch_sym="Device:Crystal_GND24",
            fp_name="Crystal:Crystal_SMD_3225-4Pin_3.2x2.5mm",
            lcsc="C5210646",
            comment="24MHz 9pF 10ppm SMD3225 (X322524MLB4SI)",
            bx=27.2,
            by=25.4,
            rot=0.0,
            pins={"1": "HSE_IN", "2": "GND", "3": "HSE_OUT", "4": "GND"},
            description="24 MHz HSE quartz crystal resonator",
            jlcpcb_tier="Extended",
        ),
        ComponentSpec(
            ref="C12",
            value="12pF",
            sch_sym="Device:C",
            fp_name="Capacitor_SMD:C_0603_1608Metric",
            lcsc="C1640",
            comment="12pF 50V C0G 0603 (Samsung CL10C120JB8NNNC)",
            bx=23.0,
            by=25.6,
            rot=0.0,
            pins={"1": "HSE_IN", "2": "GND"},
            description="24 MHz crystal HSE_IN load capacitor (verified C1640)",
        ),
        ComponentSpec(
            ref="C13",
            value="12pF",
            sch_sym="Device:C",
            fp_name="Capacitor_SMD:C_0603_1608Metric",
            lcsc="C1640",
            comment="12pF 50V C0G 0603 (Samsung CL10C120JB8NNNC)",
            bx=31.4,
            by=25.6,
            rot=180.0,
            pins={"1": "HSE_OUT", "2": "GND"},
            description="24 MHz crystal HSE_OUT load capacitor (verified C1640)",
        ),
        ComponentSpec(
            ref="SW2",
            value="BOOT0",
            sch_sym="Switch:SW_Push",
            fp_name="Button_Switch_SMD:SW_Push_1P1T_XKB_TS-1187A",
            lcsc="C318884",
            comment="Tactile Switch 5.1x5.1mm SMD (TS-1187A-B-A-B)",
            bx=24.6,
            by=32.4,
            rot=0.0,
            pins={"1": "3V3", "2": "BOOT0"},
            description="BOOT0 DFU bootloader push-button",
            jlcpcb_tier="Extended",
        ),
        ComponentSpec(
            ref="R7",
            value="10k",
            sch_sym="Device:R",
            fp_name="Resistor_SMD:R_0603_1608Metric",
            lcsc="C25804",
            comment="10k 1% 0603",
            bx=21.6,
            by=28.2,
            rot=0.0,
            pins={"1": "BOOT0", "2": "GND"},
            description="BOOT0 pull-down resistor for Flash boot",
        ),
        ComponentSpec(
            ref="SW1",
            value="RESET",
            sch_sym="Switch:SW_Push",
            fp_name="Button_Switch_SMD:SW_Push_1P1T_XKB_TS-1187A",
            lcsc="C318884",
            comment="Tactile Switch 5.1x5.1mm SMD (TS-1187A-B-A-B)",
            bx=34.0,
            by=32.4,
            rot=0.0,
            pins={"1": "NRST", "2": "GND"},
            description="Hardware NRST tactile push-button",
            jlcpcb_tier="Extended",
        ),
        ComponentSpec(
            ref="R6",
            value="10k",
            sch_sym="Device:R",
            fp_name="Resistor_SMD:R_0603_1608Metric",
            lcsc="C25804",
            comment="10k 1% 0603",
            bx=28.8,
            by=28.4,
            rot=0.0,
            pins={"1": "3V3", "2": "NRST"},
            description="NRST pull-up resistor",
        ),
        ComponentSpec(
            ref="C14",
            value="100nF",
            sch_sym="Device:C",
            fp_name="Capacitor_SMD:C_0603_1608Metric",
            lcsc="C14663",
            comment="100nF 50V X7R 0603",
            bx=34.0,
            by=28.4,
            rot=0.0,
            pins={"1": "NRST", "2": "GND"},
            description="NRST RC filter / hardware debounce capacitor",
        ),
        ComponentSpec(
            ref="R9",
            value="1k",
            sch_sym="Device:R",
            fp_name="Resistor_SMD:R_0603_1608Metric",
            lcsc="C21190",
            comment="1k 1% 0603",
            bx=20.6,
            by=20.2,
            rot=0.0,
            pins={"1": "LED_STAT", "2": "LED_STAT_A"},
            description="MCU status LED current limiter",
        ),
        ComponentSpec(
            ref="D4",
            value="LED_BLUE",
            sch_sym="Device:LED",
            fp_name="LED_SMD:LED_0603_1608Metric",
            lcsc="C72041",
            comment="Blue LED 0603 (19-217/BHC)",
            bx=18.2,
            by=22.4,
            rot=0.0,
            pins={"1": "GND", "2": "LED_STAT_A"},
            description="MCU status / acquisition heartbeat LED (PB9)",
            jlcpcb_rot_offset=180.0,
        ),

        # ---- SUBSYSTEM 4: On-Board IMU #1 (ICM-42688-P on SPI1 + EXTI0) ----
        ComponentSpec(
            ref="U4",
            value="ICM-42688-P",
            sch_sym="wearable_local:ICM-42688-P",
            fp_name="Package_LGA:LGA-14_3x2.5mm_P0.5mm_LayoutBorder3x4y",
            lcsc="C1850418",
            comment="ICM-42688-P 6-Axis IMU LGA-14",
            bx=39.6,
            by=19.8,
            rot=0.0,
            pins=u4_pins,
            description="On-board 6-axis low-noise MEMS IMU (SPI1 + INT1)",
            jlcpcb_tier="Extended",
            jlcpcb_rot_offset=0.0,
        ),
        ComponentSpec(
            ref="C15",
            value="100nF",
            sch_sym="Device:C",
            fp_name="Capacitor_SMD:C_0603_1608Metric",
            lcsc="C14663",
            comment="100nF 50V X7R 0603",
            bx=43.6,
            by=20.6,
            rot=0.0,
            pins={"1": "3V3", "2": "GND"},
            description="ICM-42688-P VDD decoupling capacitor",
        ),
        ComponentSpec(
            ref="C16",
            value="100nF",
            sch_sym="Device:C",
            fp_name="Capacitor_SMD:C_0603_1608Metric",
            lcsc="C14663",
            comment="100nF 50V X7R 0603",
            bx=39.2,
            by=23.2,
            rot=0.0,
            pins={"1": "3V3", "2": "GND"},
            description="ICM-42688-P VDDIO decoupling capacitor",
        ),
        ComponentSpec(
            ref="R10",
            value="10k",
            sch_sym="Device:R",
            fp_name="Resistor_SMD:R_0603_1608Metric",
            lcsc="C25804",
            comment="10k 1% 0603",
            bx=43.4,
            by=17.8,
            rot=0.0,
            pins={"1": "3V3", "2": "SPI1_CS1"},
            description="SPI1_CS1 pull-up keeps IMU deselected during reset",
        ),

        # ---- SUBSYSTEM 5: Off-Board Dual-IMU #2 Expansion (SPI2 + 22R Damping) ----
        ComponentSpec(
            ref="J3",
            value="JST-SH-6P",
            sch_sym="Connector_Generic_MountingPin:Conn_01x06_MountingPin",
            fp_name="Connector_JST:JST_SH_SM06B-SRSS-TB_1x06-1MP_P1.00mm_Horizontal",
            lcsc="C160405",
            comment="JST-SH 6P 1.0mm SMD (SM06B-SRSS-TB)",
            bx=50.1,
            by=13.5,
            rot=90.0,
            pins={
                "1": "3V3",
                "2": "GND",
                "3": "SPI2_CS2_EXT",
                "4": "SPI2_SCK_EXT",
                "5": "SPI2_MISO_EXT",
                "6": "SPI2_MOSI_EXT",
                "MP": "GND",
            },
            description="Off-board thigh/shank IMU #2 SPI2 harness connector",
            jlcpcb_tier="Extended",
            jlcpcb_rot_offset=180.0,
        ),
        ComponentSpec(
            ref="R11",
            value="22R",
            sch_sym="Device:R",
            fp_name="Resistor_SMD:R_0603_1608Metric",
            lcsc="C23345",
            comment="22R 1% 0603",
            bx=44.8,
            by=14.8,
            rot=0.0,
            pins={"1": "SPI2_CS2", "2": "SPI2_CS2_EXT"},
            description="SPI2_CS2 series source-termination damping resistor",
        ),
        ComponentSpec(
            ref="R12",
            value="22R",
            sch_sym="Device:R",
            fp_name="Resistor_SMD:R_0603_1608Metric",
            lcsc="C23345",
            comment="22R 1% 0603",
            bx=44.8,
            by=12.8,
            rot=0.0,
            pins={"1": "SPI2_SCK", "2": "SPI2_SCK_EXT"},
            description="SPI2_SCK series source-termination damping resistor",
        ),
        ComponentSpec(
            ref="R13",
            value="22R",
            sch_sym="Device:R",
            fp_name="Resistor_SMD:R_0603_1608Metric",
            lcsc="C23345",
            comment="22R 1% 0603",
            bx=44.8,
            by=10.8,
            rot=0.0,
            pins={"1": "SPI2_MISO", "2": "SPI2_MISO_EXT"},
            description="SPI2_MISO series damping resistor",
        ),
        ComponentSpec(
            ref="R14",
            value="22R",
            sch_sym="Device:R",
            fp_name="Resistor_SMD:R_0603_1608Metric",
            lcsc="C23345",
            comment="22R 1% 0603",
            bx=44.8,
            by=8.8,
            rot=0.0,
            pins={"1": "SPI2_MOSI", "2": "SPI2_MOSI_EXT"},
            description="SPI2_MOSI series damping resistor",
        ),

        # ---- SUBSYSTEM 6: Analog Biosignal Expansion (J4 + R15/C17 RC AAF) ----
        ComponentSpec(
            ref="J4",
            value="JST-SH-3P",
            sch_sym="Connector_Generic_MountingPin:Conn_01x03_MountingPin",
            fp_name="Connector_JST:JST_SH_SM03B-SRSS-TB_1x03-1MP_P1.00mm_Horizontal",
            lcsc="C160403",
            comment="JST-SH 3P 1.0mm SMD (SM03B-SRSS-TB)",
            bx=50.1,
            by=24.0,
            rot=90.0,
            pins={"1": "VDDA", "2": "BIO_AIN_RAW", "3": "GND", "MP": "GND"},
            description="External AD8232/sEMG analog biosignal input header",
            jlcpcb_tier="Extended",
            jlcpcb_rot_offset=180.0,
        ),
        ComponentSpec(
            ref="R15",
            value="1k",
            sch_sym="Device:R",
            fp_name="Resistor_SMD:R_0603_1608Metric",
            lcsc="C21190",
            comment="1k 1% 0603",
            bx=44.2,
            by=24.6,
            rot=180.0,
            pins={"1": "BIO_AIN_RAW", "2": "BIO_ADC_IN"},
            description="RC anti-aliasing filter resistor (fc = 1.59 kHz)",
        ),
        ComponentSpec(
            ref="C17",
            value="100nF",
            sch_sym="Device:C",
            fp_name="Capacitor_SMD:C_0603_1608Metric",
            lcsc="C14663",
            comment="100nF 50V X7R 0603",
            bx=40.6,
            by=26.6,
            rot=0.0,
            pins={"1": "BIO_ADC_IN", "2": "GND"},
            description="RC anti-aliasing filter capacitor (fc = 1.59 kHz)",
        ),

        # ---- SUBSYSTEM 7: SWD Debug (J2) & UART/BLE Expansion (J5) ----
        ComponentSpec(
            ref="J2",
            value="SWD-5P",
            sch_sym="Connector_Generic:Conn_01x05",
            fp_name="Connector_PinHeader_2.54mm:PinHeader_1x05_P2.54mm_Vertical",
            lcsc="C492404",
            comment="Pin Header 1x5 2.54mm Vertical (PZ254V-11-05P)",
            bx=21.0,
            by=2.6,
            rot=90.0,
            pins={"1": "3V3", "2": "SWDIO", "3": "SWCLK", "4": "NRST", "5": "GND"},
            description="ST-LINK SWD programming & hardware debug header",
            jlcpcb_tier="Extended",
        ),
        ComponentSpec(
            ref="J5",
            value="UART-BLE-4P",
            sch_sym="Connector_Generic:Conn_01x04",
            fp_name="Connector_PinHeader_2.54mm:PinHeader_1x04_P2.54mm_Vertical",
            lcsc="C492403",
            comment="Pin Header 1x4 2.54mm Vertical (PZ254V-11-04P)",
            bx=36.0,
            by=2.6,
            rot=90.0,
            pins={"1": "3V3", "2": "UART1_TX", "3": "UART1_RX", "4": "GND"},
            description="USART1 header for BLE bridge / USB-TTL streaming",
            jlcpcb_tier="Extended",
        ),
    ]

    # Add 4x M3 3.2 mm Mounting Holes (Official MountingHole_3.2mm_M3)
    for href, hx, hy in MOUNTING_HOLES:
        comps.append(
            ComponentSpec(
                ref=href,
                value="M3_3.2mm",
                sch_sym="Mechanical:MountingHole",
                fp_name="MountingHole:MountingHole_3.2mm_M3",
                lcsc="",
                comment="Mounting Hole 3.2mm M3",
                bx=hx,
                by=hy,
                rot=0.0,
                pins={},
                description="M3 3.2 mm NPTH corner mounting hole for TPU knee-brace enclosure",
                exclude_bom=True,
            )
        )

    return comps
