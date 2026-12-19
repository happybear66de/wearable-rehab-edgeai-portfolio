# Rev 2.0 Wearable Knee-Brace Enclosure — Worst-Case & RSS Tolerance Stack-Up Audit

> **Assumed Manufacturing Process**: Desktop FDM 3D Printing (`0.4 mm` nozzle, `0.2 mm` layer, PETG/PLA+, calibrated XY `±0.12–0.15 mm`, Z `±0.10–0.15 mm`) + JLCPCB 2-Layer FR-4 (`1.60 ± 0.10 mm`, NPTH `±0.05 mm`) + ISO 4762 M3×14 SHCS (`±0.15 mm`) + 502535 1S LiPo (`5.0 ± 0.20 mm` + `+0.50 mm` EOL swelling budget).

| Loop ID | Nominal (mm) | WC Min..Max (mm) | RSS 3σ Min..Max (mm) | Min Spec (mm) | WC / RSS | Engineering Note |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `L1_LIPO_TO_PCB_THT_CLEARANCE` | `+1.500` | `+1.180 .. +1.820` | `+1.267 .. +1.733` | `+0.50` | **PASS / PASS** | J2/J5 pins sit at Y=+15.4 mm outside LiPo Y=+/-12.5 mm footprint (zero vertical overlap); loop audits both worst-case Z-plane margin and direct over-battery margin (+2.00 mm nominal). |
| `L2_HEADER_AND_JST_PH_HEADROOM` | `+0.660` | `+0.260 .. +1.060` | `+0.425 .. +0.894` | `+0.20` | **PASS / PASS** | Z-axis headroom from tallest populated headers J2/J5 (+8.54 mm) & mated J1 JST-PH (+8.0 mm) to lid interior roof (Z_LID_INT=19.8 mm) |
| `L3_INTERLOCKING_LIP_RADIAL_FIT` | `+0.150` | `-0.090 .. +0.390` | `-0.020 .. +0.320` | `-0.05` | **MARGINAL / PASS** | Apply -0.05 mm XY Horizontal Expansion in slicer if printer exhibits >0.12 mm elephant-foot or extrusion bulge. |
| `L4_M3X14_THREAD_ENGAGEMENT_AND_BOTTOMING` | `+1.200` | `+0.870 .. +1.530` | `+0.966 .. +1.434` | `+0.50` | **PASS / PASS** | M3x14 SHCS bottoming clearance inside Base M3x5 heat-set insert bore (nominal 4.00 mm engagement, 1.20 mm bottoming clearance) |
| `L5_M3_FASTENER_RADIAL_ALIGNMENT` | `+0.125` | `-0.030 .. +0.280` | `+0.027 .. +0.223` | `-0.04` | **PASS / PASS** | Radial assembly float of ISO 4762 M3 screw shank (2.95 mm) through Rev 2.0 PCB M3 hole (3.20 mm) & Lid bore (3.40 mm) |
| `L6_USBC_PORT_VERTICAL_ALIGNMENT` | `+0.900` | `+0.500 .. +1.300` | `+0.665 .. +1.135` | `+0.30` | **PASS / PASS** | Vertical top clearance between J6 USB-C shell top (Z=13.8 mm) and enclosure USB-C cutout top (Z=15.9 mm) |
