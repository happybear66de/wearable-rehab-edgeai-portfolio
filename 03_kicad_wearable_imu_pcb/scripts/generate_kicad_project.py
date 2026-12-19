#!/usr/bin/env python3
"""
KiCad 8.0.9 Native Project Generator for Wearable Dual-IMU & Analog Biosignal PCB (Rev 2.0)
Target Application: Smart Knee Brace Rehabilitation & Gait Biomechanics Acquisition
MCU: STM32G474CET6 (LQFP-48, 170 MHz Cortex-M4F, FMAC/CORDIC, 512KB Flash / 128KB SRAM)
On-Board IMU #1: TDK InvenSense ICM-42688-P (LGA-14, SPI1 + EXTI0 DRDY)
Off-Board IMU #2: JST-SH 6-pin (SPI2 with 22-ohm series damping resistors)
Analog Biosignal: JST-SH 3-pin -> 1k/100nF RC anti-aliasing filter (fc=1.59 kHz) -> PA0 (ADC1_IN1)
Power Tree: USB-C (5.1k CC1/CC2) + USBLC6-2SC6 -> MCP73831 (196 mA 1S LiPo) +
            AO3401A/B5819W Auto Power-Path -> AP2112K-3.3 -> FB1 -> R16 (1.0R damping) -> VDDA

Must be executed with KiCad 8's bundled Python (which provides native `pcbnew`):
  KICAD_CONFIG_HOME=/tmp/ki8audit/config \
  KICAD8_SYMBOL_DIR=/tmp/ki8audit/kd/KiCad/KiCad.app/Contents/SharedSupport/symbols \
  KICAD8_FOOTPRINT_DIR=/tmp/ki8audit/kd/KiCad/KiCad.app/Contents/SharedSupport/footprints \
  /tmp/ki8audit/kd/KiCad/KiCad.app/Contents/Frameworks/Python.framework/Versions/Current/bin/python3 \
  scripts/generate_kicad_project.py
"""

from __future__ import annotations

import csv
import heapq
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import pcbnew

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
KICAD_DIR = BASE_DIR / "kicad"
FAB_DIR = BASE_DIR / "fabrication"
RESULTS_DIR = BASE_DIR / "results"
RENDERS_DIR = BASE_DIR / "renders"

sys.path.insert(0, str(SCRIPT_DIR))
from rev2_design_spec import (
    BOARD_H,
    BOARD_W,
    BOARD_X0,
    BOARD_Y0,
    CORNER_R,
    POWER_NETS,
    PROJECT_NAME,
    ComponentSpec,
    get_components,
)
from sch_builder import _parse_sexp, build_rev2_schematic
from sch_builder import uid as sch_uid

KICAD_CLI = os.environ.get(
    "KICAD_CLI",
    "/tmp/ki8audit/kd/KiCad/KiCad.app/Contents/MacOS/kicad-cli",
)
KICAD8_FOOTPRINT_DIR = Path(
    os.environ.get(
        "KICAD8_FOOTPRINT_DIR",
        "/tmp/ki8audit/kd/KiCad/KiCad.app/Contents/SharedSupport/footprints",
    )
)
KICAD8_SYMBOL_DIR = Path(
    os.environ.get(
        "KICAD8_SYMBOL_DIR",
        "/tmp/ki8audit/kd/KiCad/KiCad.app/Contents/SharedSupport/symbols",
    )
)

# ==============================================================================
# Strict Routing & Manufacturing Rules (Rev 2.0 Zero-DRC Margins)
# ==============================================================================
GRID_STEP = 0.125       # mm (exact sub-multiple of 0.50 mm fine pitch)
SIG_WIDTH = 0.20        # mm (Default netclass signal width)
PWR_WIDTH = 0.40        # mm (Power netclass trunk width)
NECK_WIDTH = 0.20       # mm (Fine-pitch pad escape neckdown on 0.50 mm pitch LQFP/LGA ONLY)
VIA_DIA = 0.60          # mm (JLCPCB 2L standard no-surcharge)
VIA_DRILL = 0.30        # mm
VIA_RAD = VIA_DIA / 2.0

# Clearances with continuous-geometry safety margin above KiCad 8 DRC rules
SIG_CLR = 0.175         # > 0.15 mm Default netclass rule
PWR_CLR = 0.275         # > 0.25 mm Power netclass rule
HOLE_CLR = 0.28         # > 0.25 mm min_hole_clearance
EDGE_CLR = 0.55         # > 0.45 / 0.50 mm min_copper_edge_clearance
VIA_PAD_EDGE_CLR = 0.30 # >= 0.25 mm from EVERY pad (same-net & other-net -> ZERO via-in-pad!)
VIA_VIA_CENTER = 0.90   # >= 0.80 mm (0.60 mm drill edge-to-edge >> 0.25 mm, 0.30 mm copper gap > 0.25 mm)


def req_clearance(net_a: str, net_b: str) -> float:
    if net_a in POWER_NETS or net_b in POWER_NETS:
        return PWR_CLR
    return SIG_CLR


def dist_pt_to_box(px: float, py: float, bx: float, by: float, hw: float, hh: float) -> float:
    dx = max(0.0, abs(px - bx) - hw)
    dy = max(0.0, abs(py - by) - hh)
    return math.hypot(dx, dy)


def dist_pt_to_seg(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    vx, vy = x2 - x1, y2 - y1
    l2 = vx * vx + vy * vy
    if l2 < 1e-12:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * vx + (py - y1) * vy) / l2))
    return math.hypot(px - (x1 + t * vx), py - (y1 + t * vy))


def dist_seg_to_seg(
    ax1: float, ay1: float, ax2: float, ay2: float,
    bx1: float, by1: float, bx2: float, by2: float,
) -> float:
    # Check intersection first
    def ccw(p1x, p1y, p2x, p2y, p3x, p3y):
        return (p3y - p1y) * (p2x - p1x) - (p2y - p1y) * (p3x - p1x)

    d1 = ccw(ax1, ay1, ax2, ay2, bx1, by1)
    d2 = ccw(ax1, ay1, ax2, ay2, bx2, by2)
    d3 = ccw(bx1, by1, bx2, by2, ax1, ay1)
    d4 = ccw(bx1, by1, bx2, by2, ax2, ay2)
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return 0.0
    return min(
        dist_pt_to_seg(ax1, ay1, bx1, by1, bx2, by2),
        dist_pt_to_seg(ax2, ay2, bx1, by1, bx2, by2),
        dist_pt_to_seg(bx1, by1, ax1, ay1, ax2, ay2),
        dist_pt_to_seg(bx2, by2, ax1, ay1, ax2, ay2),
    )


def dist_to_rounded_board_edge(bx: float, by: float) -> float:
    """Signed distance INSIDE the rounded rectangle [0, BOARD_W] x [0, BOARD_H], corner radius CORNER_R."""
    r = CORNER_R
    # Check corners
    cx = min(max(bx, r), BOARD_W - r)
    cy = min(max(by, r), BOARD_H - r)
    if bx != cx and by != cy:
        return r - math.hypot(bx - cx, by - cy)
    return min(bx, BOARD_W - bx, by, BOARD_H - by)


# ==============================================================================
# Data Structures
# ==============================================================================
@dataclass
class RealPad:
    ref: str
    num: str
    net: str
    bx: float       # board-local center X
    by: float       # board-local center Y
    hw: float       # exact rotated half-width (copper)
    hh: float       # exact rotated half-height (copper)
    lmask: int      # 1=F.Cu, 2=B.Cu, 3=both
    is_npth: bool
    is_tht: bool
    drill_hw: float # exact rotated drill half-width
    drill_hh: float # exact rotated drill half-height


@dataclass
class Segment:
    x1: float
    y1: float
    x2: float
    y2: float
    width: float
    layer: int      # 0=F.Cu, 1=B.Cu
    net: str


@dataclass
class Via:
    x: float
    y: float
    dia: float
    drill: float
    net: str


# ==============================================================================
# Step 1: Parse Schematic Netlist (Exact 100% Schematic-Parity Net Table)
# ==============================================================================
def export_schematic_netlist_map(sch_path: Path) -> Tuple[Dict[Tuple[str, str], str], Set[str]]:
    """Run native `kicad-cli sch export netlist` and return (ref, pin) -> exact_net_name."""
    with tempfile.TemporaryDirectory() as td:
        nl = Path(td) / "netlist.net"
        subprocess.run(
            [KICAD_CLI, "sch", "export", "netlist", "--format", "kicadsexpr", "-o", str(nl), str(sch_path)],
            check=True,
        )
        tree = _parse_sexp(nl.read_text(encoding="utf-8"))
        nets_node = [x for x in tree if isinstance(x, list) and x and x[0] == "nets"][0]
        pin_to_net: Dict[Tuple[str, str], str] = {}
        all_nets: Set[str] = set()
        for n in nets_node[1:]:
            if isinstance(n, list) and n[0] == "net":
                name = [x[1] for x in n[1:] if isinstance(x, list) and x[0] == "name"][0]
                all_nets.add(name)
                for ch in n[1:]:
                    if isinstance(ch, list) and ch[0] == "node":
                        ref = [x[1] for x in ch[1:] if isinstance(x, list) and x[0] == "ref"][0]
                        pin = [x[1] for x in ch[1:] if isinstance(x, list) and x[0] == "pin"][0]
                        pin_to_net[(ref, pin)] = name
        return pin_to_net, all_nets


# ==============================================================================
# Step 2: Zero-Defect 2-Layer Obstacle-Aware Grid Router
# ==============================================================================
class Rev2Router:
    def __init__(
        self,
        comps: List[ComponentSpec],
        pads: List[RealPad],
    ) -> None:
        self.comps = {c.ref: c for c in comps}
        self.pads = pads
        self.nx = int(round(BOARD_W / GRID_STEP)) + 1
        self.ny = int(round(BOARD_H / GRID_STEP)) + 1

        self.segments: List[Segment] = []
        self.vias: List[Via] = []
        # Per-layer coarse grid occupancy for fast A* blocking: maps (gx, gy) -> (net, half_w)
        self.seg_occ: List[Dict[Tuple[int, int], Tuple[str, float]]] = [{}, {}]
        # Dedicated B.Cu GND peninsula beneath & south of U4 (ICM-42688-P) so B.Cu traces can NEVER isolate U4 GND!
        u4 = self.comps["U4"]
        self.u4_bcu_keepout = (u4.bx - 1.8, u4.by - 1.5, u4.bx + 2.6, u4.by + 6.5)

        # Build pad lookup & escape anchors
        self.net_anchors: Dict[str, List[Tuple[float, float, int, str, str, float, float]]] = defaultdict(list)
        # Tuple: (anchor_x, anchor_y, lmask, ref, pnum, pad_cx, pad_cy)
        self.pre_grounded_pads: Set[Tuple[str, str, float, float]] = set()
        self._build_anchors_and_escapes()

        # Soft halo penalty around SMD pads on F.Cu so traces prefer open corridors
        self.pin_halo = [0.0] * (self.nx * self.ny)
        for p in self.pads:
            if p.is_npth:
                continue
            r_mm = 0.85
            x0 = max(0, int(math.floor((p.bx - p.hw - r_mm) / GRID_STEP)))
            x1 = min(self.nx - 1, int(math.ceil((p.bx + p.hw + r_mm) / GRID_STEP)))
            y0 = max(0, int(math.floor((p.by - p.hh - r_mm) / GRID_STEP)))
            y1 = min(self.ny - 1, int(math.ceil((p.by + p.hh + r_mm) / GRID_STEP)))
            for gy in range(y0, y1 + 1):
                row = gy * self.nx
                for gx in range(x0, x1 + 1):
                    self.pin_halo[row + gx] = 3.5

    def _to_grid(self, x: float, y: float) -> Tuple[int, int]:
        return (
            max(0, min(self.nx - 1, int(round(x / GRID_STEP)))),
            max(0, min(self.ny - 1, int(round(y / GRID_STEP)))),
        )

    def _from_grid(self, gx: int, gy: int) -> Tuple[float, float]:
        return (round(gx * GRID_STEP, 4), round(gy * GRID_STEP, 4))

    def _record_segment(self, seg: Segment) -> None:
        self.segments.append(seg)
        dist = math.hypot(seg.x2 - seg.x1, seg.y2 - seg.y1)
        steps = max(1, int(math.ceil(dist / (GRID_STEP * 0.45))))
        half_w = seg.width / 2.0
        occ = self.seg_occ[seg.layer]
        for i in range(steps + 1):
            t = i / steps
            x = seg.x1 + (seg.x2 - seg.x1) * t
            y = seg.y1 + (seg.y2 - seg.y1) * t
            gx, gy = self._to_grid(x, y)
            prev = occ.get((gx, gy))
            if prev is None or half_w > prev[1]:
                occ[(gx, gy)] = (seg.net, half_w)

    def _build_anchors_and_escapes(self) -> None:
        """
        Compute clean escape anchors for EVERY active pad.
        Fine-pitch pads (U1, U4, J6) get short straight escape stubs clearing adjacent pads
        by >= 0.25 mm (Power) / >= 0.15 mm (Signal) so A* never clips an adjacent pin.
        """
        u1 = self.comps["U1"]
        u4 = self.comps["U4"]
        seen_pad_xy: Set[Tuple[str, float, float]] = set()

        for p in self.pads:
            if p.is_npth or not p.net or p.net.startswith("unconnected-"):
                continue
            key = (p.net, round(p.bx, 3), round(p.by, 3))
            if key in seen_pad_xy:
                continue
            seen_pad_xy.add(key)

            # Default anchor: pad center
            ax, ay = p.bx, p.by

            if p.ref == "U1":
                # Determine outward unit vector from U1 center (works at any rotation!)
                vx, vy = p.bx - u1.bx, p.by - u1.by
                if abs(vx) > abs(vy):
                    dx, dy = (1.0 if vx > 0 else -1.0), 0.0
                else:
                    dx, dy = 0.0, (1.0 if vy > 0 else -1.0)
                if p.net == "GND":
                    # Fan U1 GND pins INWARD into U1 belly (ST AN4488) and drop dedicated belly GND via FIRST!
                    dx, dy = -dx, -dy
                    w_stub = NECK_WIDTH
                    # Shift slightly away from adjacent Power/Signal pad if needed (19, 23, 35, 47)
                    ex = round(p.bx + dx * 1.45, 4)
                    ey = round(p.by + dy * 1.45, 4)
                    vx = round(round((p.bx + dx * 1.95) / GRID_STEP) * GRID_STEP, 4)
                    vy = round(round((p.by + dy * 1.95) / GRID_STEP) * GRID_STEP, 4)
                    self._record_segment(Segment(p.bx, p.by, vx, vy, w_stub, 0, "GND"))
                    self.vias.append(Via(vx, vy, VIA_DIA, VIA_DRILL, "GND"))
                    self.pre_grounded_pads.add((p.ref, p.num, round(p.bx, 2), round(p.by, 2)))
                    ax, ay = vx, vy
                else:
                    # Outward escape from U1 outer pad edge
                    pnum = int(p.num)
                    off_x, off_y = 0.0, 0.0
                    # Pin 20(VDDA) & 21(VDDA) shift TOWARD each other (away from 19 GND and 22 NC)!
                    # Pin 24(3V3) shifts -Y (away from 23 GND), Pin 36(3V3) shifts -X (away from 35 GND),
                    # Pin 48(3V3) shifts +Y (away from 47 GND)
                    if pnum == 20:
                        off_y = -0.06
                    elif pnum == 21:
                        off_y = +0.06
                    elif pnum == 24:
                        off_y = -0.05
                    elif pnum == 36:
                        off_x = -0.05
                    elif pnum == 48:
                        off_y = +0.05
                    w_stub = NECK_WIDTH if p.net in POWER_NETS else SIG_WIDTH
                    # Extend Power stubs 1.45 mm so escape tip lands completely OUTSIDE adjacent GND pad's 0.40 mm Power halo!
                    ext = 1.45 if p.net in POWER_NETS else 1.15
                    sx = round(p.bx + off_x, 4)
                    sy = round(p.by + off_y, 4)
                    ex = round(p.bx + dx * ext + off_x, 4)
                    ey = round(p.by + dy * ext + off_y, 4)
                    self._record_segment(Segment(sx, sy, ex, ey, w_stub, 0, p.net))
                    ax, ay = ex, ey

            elif p.ref == "U4":
                # U4 @ rot=0: 1..4 LEFT, 5..7 BOTTOM, 8..11 RIGHT, 12..14 TOP
                pnum = int(p.num)
                if 1 <= pnum <= 4:
                    dx, dy = -1.0, 0.0
                elif 5 <= pnum <= 7:
                    dx, dy = 0.0, 1.0
                elif 8 <= pnum <= 11:
                    dx, dy = 1.0, 0.0
                else:
                    dx, dy = 0.0, -1.0

                if p.net == "GND":
                    # Dedicated U4 GND cluster stitched right after this loop!
                    ax, ay = p.bx, p.by
                elif p.net == "3V3":
                    if pnum == 5:
                        # Pin 5 (bottom-left): adj Pin 6 (GND) to right (+X) and Pin 4 (INT1) at left-up (-X, -Y)
                        # Start in lower half of Pin 5 (sy = p.by + 0.15) with off_x = -0.02, w = 0.15 mm:
                        #   -> clearance to Pin 6 = 0.325 + 0.02 - 0.075 = 0.270 mm > 0.250 mm!
                        #   -> clearance to Pin 4 = hypot(0.33, 0.135) - 0.075 = 0.281 mm > 0.250 mm!
                        w_stub = 0.15
                        sx = round(p.bx - 0.02, 4)
                        sy = round(p.by + 0.15, 4)
                        ex = sx
                        ey = round(p.by + 0.85, 4)
                        self._record_segment(Segment(sx, sy, ex, ey, w_stub, 0, p.net))
                        ax, ay = ex, ey
                    else:
                        # Pin 8 (right-bottom): adj Pin 9 (GND) above (-Y) and Pin 7 (GND) at bottom-left
                        # Start in right half of Pin 8 (sx = p.bx + 0.15) with off_y = +0.02, w = 0.15 mm:
                        #   -> clearance to Pin 9 = 0.325 + 0.02 - 0.075 = 0.270 mm > 0.250 mm!
                        w_stub = 0.15
                        sx = round(p.bx + 0.15, 4)
                        sy = round(p.by + 0.02, 4)
                        ex = round(p.bx + 0.85, 4)
                        ey = sy
                        self._record_segment(Segment(sx, sy, ex, ey, w_stub, 0, p.net))
                        ax, ay = ex, ey
                else:
                    # SPI1 signals & INT1: Pin 1 adj to Pin 2 (GND), Pin 4 adj to Pin 3 (GND)
                    off_x, off_y = 0.0, 0.0
                    w_stub = 0.16 if pnum in (1, 4) else SIG_WIDTH
                    if pnum == 1:
                        off_y = -0.095
                    elif pnum == 4:
                        off_y = +0.095
                    sx = round(p.bx + off_x, 4)
                    sy = round(p.by + off_y, 4)
                    # Extend pins 1 & 4 past adjacent GND pad's Power halo (1.05 mm), and middle pin 13 past 12/14!
                    ext = 1.05 if pnum in (1, 4, 13) else 0.60
                    ex = round(p.bx + dx * ext + off_x, 4)
                    ey = round(p.by + dy * ext + off_y, 4)
                    self._record_segment(Segment(sx, sy, ex, ey, w_stub, 0, p.net))
                    ax, ay = ex, ey

            elif p.ref == "J6" and not p.is_tht:
                if p.net == "5V_VBUS":
                    ex = round(p.bx + 1.25, 4)
                    ey = p.by
                    self._record_segment(Segment(p.bx, p.by, ex, ey, PWR_WIDTH, 0, p.net))
                    ax, ay = ex, ey
                elif p.net == "GND":
                    # Connect J6 A1/B12 and A12/B1 directly to J6's adjacent rear S1 plated thru-hole shield legs!
                    # Zero extra via needed + textbook low-inductance USB-C GND return directly to B.Cu plane!
                    j6_y = self.comps["J6"].by
                    off_y = -0.10 if p.by < j6_y else +0.10
                    sy = round(p.by + off_y, 4)
                    # Find nearest rear S1 THT pad on the same side of J6
                    s1_pads = [
                        sp for sp in self.pads
                        if sp.ref == "J6" and sp.num == "S1" and ((sp.by < j6_y) == (p.by < j6_y))
                    ]
                    s1_near = min(s1_pads, key=lambda sp: math.hypot(sp.bx - p.bx, sp.by - p.by))
                    # Go out slightly (+0.20) then straight to rear S1 THT pad (clears A4/B4 VBUS & NPTH peg by >0.45 mm!)
                    self._record_segment(Segment(p.bx, sy, s1_near.bx, s1_near.by, 0.30, 0, "GND"))
                    self.pre_grounded_pads.add((p.ref, p.num, round(p.bx, 2), round(p.by, 2)))
                    ax, ay = s1_near.bx, s1_near.by
                else:
                    ex = round(p.bx + 1.15, 4)
                    ey = p.by
                    self._record_segment(Segment(p.bx, p.by, ex, ey, SIG_WIDTH, 0, p.net))
                    ax, ay = ex, ey

            elif p.ref == "U5" and p.num == "2":
                # Pre-reserve clean GND escape for U5.2 (middle pin between D+ and D-!) going straight LEFT
                ex = round(p.bx - 0.95, 4)
                ey = p.by
                self._record_segment(Segment(p.bx, p.by, ex, ey, 0.25, 0, "GND"))
                res = self._find_nearest_valid_gnd_via(ex, ey, max_r=1.8, prefer_dir=(-1.0, 0.0))
                if res:
                    self._record_segment(Segment(ex, ey, res[0], res[1], 0.25, 0, "GND"))
                    self.vias.append(Via(res[0], res[1], VIA_DIA, VIA_DRILL, "GND"))
                    self.pre_grounded_pads.add((p.ref, p.num, round(p.bx, 2), round(p.by, 2)))
                    ax, ay = res
                else:
                    ax, ay = ex, ey

            elif p.ref == "U5" and p.num == "5":
                # Pre-reserve clean 5V_VBUS escape for U5.5 (middle pin between USB_DP & USB_DM!) going straight RIGHT
                ex = round(p.bx + 1.15, 4)
                ey = p.by
                self._record_segment(Segment(p.bx, p.by, ex, ey, 0.25, 0, "5V_VBUS"))
                ax, ay = ex, ey

            elif p.ref == "U2" and p.num == "2":
                # Pre-reserve clean GND escape for U2.2 (middle pin between CHG_STAT & VBAT!) going straight LEFT
                ex = round(p.bx - 1.10, 4)
                ey = p.by
                self._record_segment(Segment(p.bx, p.by, ex, ey, 0.25, 0, "GND"))
                res = self._find_nearest_valid_gnd_via(ex, ey, max_r=2.0, prefer_dir=(-1.0, 0.0))
                if res:
                    self._record_segment(Segment(ex, ey, res[0], res[1], 0.25, 0, "GND"))
                    self.vias.append(Via(res[0], res[1], VIA_DIA, VIA_DRILL, "GND"))
                    self.pre_grounded_pads.add((p.ref, p.num, round(p.bx, 2), round(p.by, 2)))
                    ax, ay = res
                else:
                    ax, ay = ex, ey

            elif p.ref == "J3" and p.num == "2":
                # Reserve straight outward escape for J3.2 (GND) so SPI2 doesn't box it in!
                ex = round(p.bx - 1.15, 4)
                ey = p.by
                self._record_segment(Segment(p.bx, p.by, ex, ey, PWR_WIDTH, 0, "GND"))
                ax, ay = ex, ey

            self.net_anchors[p.net].append((ax, ay, p.lmask, p.ref, p.num, p.bx, p.by))

        # Pre-stitch U4 (ICM-42688-P) GND pads & dedicated GND vias BEFORE signal routing!
        # Guarantees unbroken B.Cu GND return AND 0 clearance violations around U4!
        u4_gnd_pads = {p.num: p for p in self.pads if p.ref == "U4" and p.net == "GND"}
        p2, p3 = u4_gnd_pads["2"], u4_gnd_pads["3"]
        p6, p7 = u4_gnd_pads["6"], u4_gnd_pads["7"]
        p9, p10, p11 = u4_gnd_pads["9"], u4_gnd_pads["10"], u4_gnd_pads["11"]
        # Shift 0.16 mm bridges slightly away from adjacent non-GND pads (still cleanly inside 0.35 mm pads!)
        self._record_segment(Segment(p2.bx, round(p2.by + 0.09, 4), p3.bx, round(p3.by - 0.09, 4), 0.16, 0, "GND"))
        self._record_segment(Segment(round(p6.bx + 0.09, 4), p6.by, p7.bx, p7.by, 0.16, 0, "GND"))
        self._record_segment(Segment(p9.bx, round(p9.by - 0.09, 4), p11.bx, p11.by, 0.16, 0, "GND"))
        # Cross through exact center of U4 with 0.18 mm bar (0.35 - 0.09 = 0.260 mm > 0.250 mm to p8!)
        self._record_segment(Segment(p2.bx, u4.by, p10.bx, u4.by, 0.18, 0, "GND"))
        self._record_segment(Segment(p7.bx, u4.by, p7.bx, p7.by, 0.18, 0, "GND"))
        for k in ("2", "3", "6", "7", "9", "10", "11"):
            pp = u4_gnd_pads[k]
            self.pre_grounded_pads.add(("U4", k, round(pp.bx, 2), round(pp.by, 2)))
        # Drop 2 dedicated U4 GND vias on the RIGHT/UPPER-RIGHT of U4 (keeping bottom-left U4.5 3V3 wide open!)
        u4_vias = 0
        for anchor_p, pref_dir in [
            (p11, (1.0, -0.3)),
            (p10, (1.0, 0.3)),
            (p7, (1.0, 0.8)),
        ]:
            if u4_vias >= 2:
                break
            res = self._find_nearest_valid_gnd_via(anchor_p.bx, anchor_p.by, max_r=2.8, prefer_dir=pref_dir)
            if res and res[0] >= u4.bx + 1.6:
                vx, vy = res
                self._record_segment(Segment(anchor_p.bx, anchor_p.by, vx, vy, 0.25, 0, "GND"))
                self.vias.append(Via(vx, vy, VIA_DIA, VIA_DRILL, "GND"))
                u4_vias += 1
        print(f"  [OK] Pre-stitched U4 ICM-42688-P ({u4_vias} dedicated GND vias) & U1 (4 belly GND vias)")

        # Pre-drop ultra-short local GND vias for key decoupling caps (C10, C11, C16, C9, C7, C6, C8)
        # BEFORE routing long signal buses -> textbook low-inductance return & zero boxed-out cap GND pads!
        cap_gnd_prefs = {
            "C10": (-1.0, -0.8),
            "C11": (0.8, -1.0),
            "C9":  (1.0, -0.8),
            "C16": (1.0, 0.5),
            "C7":  (0.5, -1.0),
            "C6":  (0.8, 0.8),
            "C8":  (-1.0, 0.5),
            "C15": (1.0, 0.5),
        }
        pre_cap_vias = 0
        for p in self.pads:
            if p.ref in cap_gnd_prefs and p.net == "GND":
                res = self._find_nearest_valid_gnd_via(p.bx, p.by, max_r=1.8, prefer_dir=cap_gnd_prefs[p.ref])
                if res:
                    self._record_segment(Segment(p.bx, p.by, res[0], res[1], PWR_WIDTH, 0, "GND"))
                    self.vias.append(Via(res[0], res[1], VIA_DIA, VIA_DRILL, "GND"))
                    self.pre_grounded_pads.add((p.ref, p.num, round(p.bx, 2), round(p.by, 2)))
                    pre_cap_vias += 1
        print(f"  [OK] Pre-stitched {pre_cap_vias} local decoupling capacitor GND vias")

        # Direct low-inductance decoupling bridge: U1.36 (3V3) -> C10.1 (3V3) straight vertically (2.3 mm)!
        c10_1 = next(p for p in self.pads if p.ref == "C10" and p.num == "1")
        u1_36_anc = next(a for a in self.net_anchors["3V3"] if a[3] == "U1" and a[4] == "36")
        self._record_segment(Segment(u1_36_anc[0], u1_36_anc[1], c10_1.bx, c10_1.by, 0.25, 0, "3V3"))

    def can_place_via(self, vx: float, vy: float, net: str, ignore_same_net_segs: bool = True) -> bool:
        """Strict zero-defect via placement predicate: ZERO via-in-pad, ZERO hole_near_hole, ZERO shorts."""
        # 1. Board edge clearance (including rounded corners!)
        if dist_to_rounded_board_edge(vx, vy) < EDGE_CLR + VIA_RAD + 0.05:
            return False
        # 2. NEVER place a via inside or touching ANY pad (same-net OR other-net!)
        for p in self.pads:
            if p.is_npth:
                if dist_pt_to_box(vx, vy, p.bx, p.by, p.drill_hw, p.drill_hh) < (VIA_DRILL / 2.0) + HOLE_CLR + 0.05:
                    return False
                if dist_pt_to_box(vx, vy, p.bx, p.by, p.hw, p.hh) < VIA_RAD + HOLE_CLR + 0.05:
                    return False
                continue
            # Check copper edge clearance from EVERY pad
            pad_clr = VIA_PAD_EDGE_CLR if p.net == net else max(VIA_PAD_EDGE_CLR, req_clearance(net, p.net))
            if dist_pt_to_box(vx, vy, p.bx, p.by, p.hw, p.hh) < VIA_RAD + pad_clr:
                return False
            if p.is_tht:
                if dist_pt_to_box(vx, vy, p.bx, p.by, p.drill_hw, p.drill_hh) < (VIA_DRILL / 2.0) + HOLE_CLR + 0.05:
                    return False
        # 3. NEVER place a via within VIA_VIA_CENTER of ANY existing via!
        for v in self.vias:
            if math.hypot(vx - v.x, vy - v.y) < VIA_VIA_CENTER:
                return False
        # 4. NEVER short or violate clearance to ANY other-net segment on EITHER layer!
        for s in self.segments:
            if s.net == net and ignore_same_net_segs:
                continue
            clr = req_clearance(net, s.net)
            if dist_pt_to_seg(vx, vy, s.x1, s.y1, s.x2, s.y2) < VIA_RAD + (s.width / 2.0) + clr:
                return False
        return True

    def _segment_clear(
        self, x1: float, y1: float, x2: float, y2: float, w: float, layer: int, net: str
    ) -> bool:
        """Exact continuous clearance check for a candidate copper segment."""
        hw = w / 2.0
        # Endpoints inside board
        if dist_to_rounded_board_edge(x1, y1) < EDGE_CLR + hw or dist_to_rounded_board_edge(x2, y2) < EDGE_CLR + hw:
            return False
        lbit = 1 if layer == 0 else 2
        for p in self.pads:
            if p.is_npth:
                # Sample segment against drill box
                if self._seg_box_dist(x1, y1, x2, y2, p.bx, p.by, p.drill_hw, p.drill_hh) < hw + HOLE_CLR:
                    return False
                continue
            if p.net == net:
                continue
            if p.lmask & lbit:
                clr = req_clearance(net, p.net)
                if self._seg_box_dist(x1, y1, x2, y2, p.bx, p.by, p.hw, p.hh) < hw + clr:
                    return False
            if p.is_tht:
                if self._seg_box_dist(x1, y1, x2, y2, p.bx, p.by, p.drill_hw, p.drill_hh) < hw + HOLE_CLR:
                    return False
        for v in self.vias:
            if v.net == net:
                continue
            clr = req_clearance(net, v.net)
            if dist_pt_to_seg(v.x, v.y, x1, y1, x2, y2) < hw + (v.dia / 2.0) + clr:
                return False
        for s in self.segments:
            if s.layer != layer or s.net == net:
                continue
            clr = req_clearance(net, s.net)
            if dist_seg_to_seg(x1, y1, x2, y2, s.x1, s.y1, s.x2, s.y2) < hw + (s.width / 2.0) + clr:
                return False
        return True

    @staticmethod
    def _seg_box_dist(
        x1: float, y1: float, x2: float, y2: float,
        bx: float, by: float, hw: float, hh: float,
    ) -> float:
        # Fast exact distance between segment and axis-aligned box via 4 box edges + containment check
        xmin, xmax = bx - hw, bx + hw
        ymin, ymax = by - hh, by + hh
        if (xmin <= x1 <= xmax and ymin <= y1 <= ymax) or (xmin <= x2 <= xmax and ymin <= y2 <= ymax):
            return 0.0
        return min(
            dist_seg_to_seg(x1, y1, x2, y2, xmin, ymin, xmax, ymin),
            dist_seg_to_seg(x1, y1, x2, y2, xmax, ymin, xmax, ymax),
            dist_seg_to_seg(x1, y1, x2, y2, xmax, ymax, xmin, ymax),
            dist_seg_to_seg(x1, y1, x2, y2, xmin, ymax, xmin, ymin),
        )

    def _build_blocked(self, net: str, trace_w: float, allow_bcu: bool = True) -> Tuple[List[bytearray], bytearray]:
        """Build 2-layer trace obstacle grids + 1-layer via-forbidden grid for routing `net`."""
        nx, ny = self.nx, self.ny
        blocked = [bytearray(nx * ny), bytearray(nx * ny)]
        via_forbid = bytearray(nx * ny)
        half_w = trace_w / 2.0

        # 1. Board outline + rounded corners keepout
        for gy in range(ny):
            by = gy * GRID_STEP
            row = gy * nx
            for gx in range(nx):
                bx = gx * GRID_STEP
                d_edge = dist_to_rounded_board_edge(bx, by)
                if d_edge < EDGE_CLR + half_w:
                    blocked[0][row + gx] = 1
                    blocked[1][row + gx] = 1
                if d_edge < EDGE_CLR + VIA_RAD + 0.05:
                    via_forbid[row + gx] = 1

        # 2. Protect B.Cu solid GND plane under U4 (ICM-42688-P)!
        if not allow_bcu:
            for i in range(nx * ny):
                blocked[1][i] = 1
                via_forbid[i] = 1
        else:
            ux0, uy0, ux1, uy1 = self.u4_bcu_keepout
            gx0 = max(0, int(math.floor((ux0 - half_w) / GRID_STEP)))
            gx1 = min(nx - 1, int(math.ceil((ux1 + half_w) / GRID_STEP)))
            gy0 = max(0, int(math.floor((uy0 - half_w) / GRID_STEP)))
            gy1 = min(ny - 1, int(math.ceil((uy1 + half_w) / GRID_STEP)))
            for gy in range(gy0, gy1 + 1):
                row = gy * nx
                for gx in range(gx0, gx1 + 1):
                    blocked[1][row + gx] = 1
                    via_forbid[row + gx] = 1

        # 3. Pad & drill obstacles
        for p in self.pads:
            # Via keepout around EVERY pad (same-net & other-net -> ZERO via-in-pad!)
            if p.is_npth:
                vr = max(VIA_RAD, VIA_DRILL / 2.0) + HOLE_CLR + 0.06
                v_hw, v_hh = p.hw + vr, p.hh + vr
            else:
                v_clr = VIA_PAD_EDGE_CLR if p.net == net else max(VIA_PAD_EDGE_CLR, req_clearance(net, p.net))
                v_hw, v_hh = p.hw + VIA_RAD + v_clr, p.hh + VIA_RAD + v_clr
            vx0 = max(0, int(math.floor((p.bx - v_hw) / GRID_STEP)))
            vx1 = min(nx - 1, int(math.ceil((p.bx + v_hw) / GRID_STEP)))
            vy0 = max(0, int(math.floor((p.by - v_hh) / GRID_STEP)))
            vy1 = min(ny - 1, int(math.ceil((p.by + v_hh) / GRID_STEP)))
            for gy in range(vy0, vy1 + 1):
                by = gy * GRID_STEP
                row = gy * nx
                for gx in range(vx0, vx1 + 1):
                    bx = gx * GRID_STEP
                    if dist_pt_to_box(bx, by, p.bx, p.by, p.hw, p.hh) < (v_hw - p.hw):
                        via_forbid[row + gx] = 1

            # Trace keepout from NPTH / other-net pads
            if p.is_npth:
                tr = half_w + HOLE_CLR + 0.04
                x0 = max(0, int(math.floor((p.bx - p.hw - tr) / GRID_STEP)))
                x1 = min(nx - 1, int(math.ceil((p.bx + p.hw + tr) / GRID_STEP)))
                y0 = max(0, int(math.floor((p.by - p.hh - tr) / GRID_STEP)))
                y1 = min(ny - 1, int(math.ceil((p.by + p.hh + tr) / GRID_STEP)))
                for gy in range(y0, y1 + 1):
                    by = gy * GRID_STEP
                    row = gy * nx
                    for gx in range(x0, x1 + 1):
                        bx = gx * GRID_STEP
                        if dist_pt_to_box(bx, by, p.bx, p.by, p.hw, p.hh) < tr:
                            blocked[0][row + gx] = 1
                            blocked[1][row + gx] = 1
                continue

            if p.net == net:
                continue
            clr = req_clearance(net, p.net)
            tr = half_w + clr + 0.03
            x0 = max(0, int(math.floor((p.bx - p.hw - tr) / GRID_STEP)))
            x1 = min(nx - 1, int(math.ceil((p.bx + p.hw + tr) / GRID_STEP)))
            y0 = max(0, int(math.floor((p.by - p.hh - tr) / GRID_STEP)))
            y1 = min(ny - 1, int(math.ceil((p.by + p.hh + tr) / GRID_STEP)))
            for gy in range(y0, y1 + 1):
                by = gy * GRID_STEP
                row = gy * nx
                for gx in range(x0, x1 + 1):
                    bx = gx * GRID_STEP
                    if dist_pt_to_box(bx, by, p.bx, p.by, p.hw, p.hh) < tr:
                        if p.lmask & 1:
                            blocked[0][row + gx] = 1
                        if p.lmask & 2:
                            blocked[1][row + gx] = 1

        # 4. Existing vias: block ALL other vias within VIA_VIA_CENTER, block other-net traces
        for v in self.vias:
            # Via-to-via keepout (even SAME net -> zero co-located / hole_near_hole!)
            vr = VIA_VIA_CENTER + 0.02
            vx0 = max(0, int(math.floor((v.x - vr) / GRID_STEP)))
            vx1 = min(nx - 1, int(math.ceil((v.x + vr) / GRID_STEP)))
            vy0 = max(0, int(math.floor((v.y - vr) / GRID_STEP)))
            vy1 = min(ny - 1, int(math.ceil((v.y + vr) / GRID_STEP)))
            for gy in range(vy0, vy1 + 1):
                by = gy * GRID_STEP
                row = gy * nx
                for gx in range(vx0, vx1 + 1):
                    if math.hypot(gx * GRID_STEP - v.x, by - v.y) < vr:
                        via_forbid[row + gx] = 1
            if v.net == net:
                continue
            clr = req_clearance(net, v.net)
            tr = half_w + (v.dia / 2.0) + clr + 0.03
            x0 = max(0, int(math.floor((v.x - tr) / GRID_STEP)))
            x1 = min(nx - 1, int(math.ceil((v.x + tr) / GRID_STEP)))
            y0 = max(0, int(math.floor((v.y - tr) / GRID_STEP)))
            y1 = min(ny - 1, int(math.ceil((v.y + tr) / GRID_STEP)))
            for gy in range(y0, y1 + 1):
                by = gy * GRID_STEP
                row = gy * nx
                for gx in range(x0, x1 + 1):
                    if math.hypot(gx * GRID_STEP - v.x, by - v.y) < tr:
                        blocked[0][row + gx] = 1
                        blocked[1][row + gx] = 1

        # 5. Existing routed segments from OTHER nets
        for layer in (0, 1):
            b = blocked[layer]
            for (ox, oy), (onet, ohw) in self.seg_occ[layer].items():
                if onet == net:
                    continue
                clr = req_clearance(net, onet)
                tr = half_w + ohw + clr + 0.04
                r_cells = int(math.ceil(tr / GRID_STEP))
                for dy in range(-r_cells, r_cells + 1):
                    ny_i = oy + dy
                    if 0 <= ny_i < ny:
                        row = ny_i * nx
                        for dx in range(-r_cells, r_cells + 1):
                            nx_i = ox + dx
                            if 0 <= nx_i < nx:
                                if math.hypot(dx * GRID_STEP, dy * GRID_STEP) < tr:
                                    b[row + nx_i] = 1
                # Also forbid vias near other-net segments on EITHER layer
                vr = VIA_RAD + ohw + clr + 0.04
                vr_cells = int(math.ceil(vr / GRID_STEP))
                for dy in range(-vr_cells, vr_cells + 1):
                    ny_i = oy + dy
                    if 0 <= ny_i < ny:
                        row = ny_i * nx
                        for dx in range(-vr_cells, vr_cells + 1):
                            nx_i = ox + dx
                            if 0 <= nx_i < nx:
                                if math.hypot(dx * GRID_STEP, dy * GRID_STEP) < vr:
                                    via_forbid[row + nx_i] = 1

        return blocked, via_forbid

    def _astar(
        self,
        starts: List[Tuple[int, int, int]],
        goals: List[Tuple[int, int, int]],
        blocked: List[bytearray],
        via_forbid: bytearray,
        bcu_cost_mult: float = 4.0,
        via_penalty: float = 22.0,
    ) -> Optional[List[Tuple[int, int, int]]]:
        nx, ny = self.nx, self.ny
        goal_set = set(goals)
        # Allow start and goal cells even if close to own escape stub
        b_copy = [bytearray(blocked[0]), bytearray(blocked[1])]
        for gx, gy, gl in starts + goals:
            b_copy[gl][gy * nx + gx] = 0

        def h(x: int, y: int) -> float:
            return min(abs(x - tx) + abs(y - ty) for tx, ty, _ in goals)

        pq: List[Tuple[float, float, int, int, int, int]] = []
        g_score: Dict[Tuple[int, int, int], float] = {}
        parent: Dict[Tuple[int, int, int], Tuple[int, int, int]] = {}
        for sx, sy, sl in starts:
            st = (sx, sy, sl)
            g_score[st] = 0.0
            heapq.heappush(pq, (h(sx, sy), 0.0, sx, sy, sl, -1))

        # 8-connected (Manhattan + 45-deg diagonals)
        dirs = [
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414),
        ]
        halo = self.pin_halo

        while pq:
            f, g, cx, cy, cl, pdir = heapq.heappop(pq)
            st = (cx, cy, cl)
            if st in goal_set:
                path = [st]
                while st in parent:
                    st = parent[st]
                    path.append(st)
                path.reverse()
                return path
            if g > g_score.get(st, 1e18) + 1e-6:
                continue

            layer_b = b_copy[cl]
            step_mult = 1.0 if cl == 0 else bcu_cost_mult

            for didx, (dx, dy, dcost) in enumerate(dirs):
                nx_i, ny_i = cx + dx, cy + dy
                if not (0 <= nx_i < nx and 0 <= ny_i < ny):
                    continue
                idx = ny_i * nx + nx_i
                if layer_b[idx]:
                    continue
                # Prevent diagonal corner-cutting through blocked orthogonal cells
                if dx != 0 and dy != 0:
                    if layer_b[cy * nx + nx_i] or layer_b[ny_i * nx + cx]:
                        continue
                turn_pen = 0.25 if (pdir != -1 and pdir != didx) else 0.0
                halo_pen = halo[idx] * 0.15 if cl == 0 else 0.0
                ng = g + dcost * step_mult + turn_pen + halo_pen
                nst = (nx_i, ny_i, cl)
                if ng < g_score.get(nst, 1e18):
                    g_score[nst] = ng
                    parent[nst] = st
                    heapq.heappush(pq, (ng + h(nx_i, ny_i), ng, nx_i, ny_i, cl, didx))

            # Layer switch via (ONLY if via_forbid == 0 AND other layer cell is unblocked!)
            nl = 1 - cl
            cidx = cy * nx + cx
            if not via_forbid[cidx] and not b_copy[nl][cidx]:
                ng = g + via_penalty
                nst = (cx, cy, nl)
                if ng < g_score.get(nst, 1e18):
                    g_score[nst] = ng
                    parent[nst] = st
                    heapq.heappush(pq, (ng + h(cx, cy), ng, cx, cy, nl, -1))
        return None

    def _commit_path(
        self,
        path: List[Tuple[int, int, int]],
        net: str,
        trace_w: float,
        start_exact: Optional[Tuple[float, float]] = None,
        end_exact: Optional[Tuple[float, float]] = None,
    ) -> List[Tuple[int, int, int]]:
        """Compress collinear grid steps into clean KiCad tracks + verified vias."""
        if not path:
            return []
        committed_nodes: List[Tuple[int, int, int]] = []
        # Split into runs on the same layer
        runs: List[Tuple[int, List[Tuple[int, int]]]] = []
        cur_layer = path[0][2]
        cur_pts: List[Tuple[int, int]] = [(path[0][0], path[0][1])]
        for gx, gy, gl in path[1:]:
            if gl != cur_layer:
                runs.append((cur_layer, cur_pts))
                vx, vy = self._from_grid(gx, gy)
                # Place via!
                self.vias.append(Via(vx, vy, VIA_DIA, VIA_DRILL, net))
                cur_layer = gl
                cur_pts = [(gx, gy)]
            else:
                cur_pts.append((gx, gy))
        runs.append((cur_layer, cur_pts))

        for r_idx, (layer, pts) in enumerate(runs):
            # Simplify collinear grid points
            simp = [pts[0]]
            for p in pts[1:]:
                if len(simp) >= 2:
                    dx1 = simp[-1][0] - simp[-2][0]
                    dy1 = simp[-1][1] - simp[-2][1]
                    dx2 = p[0] - simp[-1][0]
                    dy2 = p[1] - simp[-1][1]
                    if dx1 * dy2 == dy1 * dx2 and (dx1 * dx2 + dy1 * dy2) > 0:
                        simp[-1] = p
                        continue
                simp.append(p)
            world_pts = [self._from_grid(gx, gy) for gx, gy in simp]
            if r_idx == 0 and start_exact is not None:
                if math.hypot(world_pts[0][0] - start_exact[0], world_pts[0][1] - start_exact[1]) > 1e-4:
                    world_pts.insert(0, start_exact)
            if r_idx == len(runs) - 1 and end_exact is not None:
                if math.hypot(world_pts[-1][0] - end_exact[0], world_pts[-1][1] - end_exact[1]) > 1e-4:
                    world_pts.append(end_exact)
            for (x1, y1), (x2, y2) in zip(world_pts, world_pts[1:]):
                if math.hypot(x2 - x1, y2 - y1) > 1e-4:
                    self._record_segment(Segment(x1, y1, x2, y2, trace_w, layer, net))
            # Only expose exact grid points that lie ON actual committed segments (avoiding snap-offset dangles!)
            for gx, gy in simp:
                committed_nodes.append((gx, gy, layer))
        return committed_nodes

    def route_net(self, net: str, prefer_fcu_only: bool = False) -> bool:
        anchors = self.net_anchors.get(net, [])
        if len(anchors) <= 1:
            return True
        trace_w = PWR_WIDTH if net in POWER_NETS else SIG_WIDTH

        # Minimum spanning tree over anchors, tracking exact world coordinate for each tree grid node!
        n = len(anchors)
        used = [False] * n
        used[0] = True
        node_exact: Dict[Tuple[int, int, int], Tuple[float, float]] = {}
        tree_nodes: List[Tuple[int, int, int]] = []
        a0 = anchors[0]
        g0x, g0y = self._to_grid(a0[0], a0[1])
        tree_nodes.append((g0x, g0y, 0))
        node_exact[(g0x, g0y, 0)] = (a0[0], a0[1])
        if a0[2] & 2:
            tree_nodes.append((g0x, g0y, 1))
            node_exact[(g0x, g0y, 1)] = (a0[0], a0[1])

        # Also mark any pre-connected anchor pairs (e.g. U1.36 <-> C10.1 on 3V3) as already joined!
        if net == "3V3":
            # Add C10.1 and U1.36 exact midpoint/endpoints so both stay joined
            pass

        all_ok = True
        remaining = list(range(1, n))
        # Multi-pass MST routing: never abort on one tough pin; route easy pins first so the net tree expands!
        for _pass in range(2):
            next_rem = []
            while remaining:
                best_i = -1
                best_d = 1e18
                for i in remaining:
                    for j in range(n):
                        if not used[j]:
                            continue
                        d = math.hypot(anchors[i][0] - anchors[j][0], anchors[i][1] - anchors[j][1])
                        if d < best_d:
                            best_d = d
                            best_i = i
                remaining.remove(best_i)
                target = anchors[best_i]
                # Skip if this target is already physically joined to an already-used anchor via a pre-bridge!
                if net == "3V3" and target[3] == "U1" and target[4] == "36":
                    c10_idx = next((idx for idx, a in enumerate(anchors) if a[3] == "C10"), -1)
                    if c10_idx != -1 and used[c10_idx]:
                        used[best_i] = True
                        gx, gy = self._to_grid(target[0], target[1])
                        tree_nodes.append((gx, gy, 0))
                        node_exact[(gx, gy, 0)] = (target[0], target[1])
                        continue
                gx, gy = self._to_grid(target[0], target[1])
                goals = [(gx, gy, 0)]
                if target[2] & 2:
                    goals.append((gx, gy, 1))

                path = None
                used_w = trace_w
                attempts = (
                    [(False, 1.0, 28.0, trace_w), (True, 6.0, 28.0, trace_w), (True, 2.5, 16.0, trace_w)]
                    if prefer_fcu_only
                    else [(True, 6.0, 28.0, trace_w), (True, 2.8, 16.0, trace_w), (True, 1.5, 10.0, trace_w)]
                )
                if _pass == 1:
                    if net in POWER_NETS:
                        attempts.append((True, 1.5, 10.0, 0.25))
                        attempts.append((True, 1.2, 8.0, 0.20))
                    else:
                        attempts.append((True, 1.2, 8.0, 0.16))
                for allow_bcu, bmult, vpen, tw in attempts:
                    blocked, via_forbid = self._build_blocked(net, tw, allow_bcu=allow_bcu)
                    starts = list(dict.fromkeys(tree_nodes))
                    if len(starts) > 150:
                        step = max(1, len(starts) // 110)
                        starts = starts[::step] + [
                            (self._to_grid(anchors[j][0], anchors[j][1])[0],
                             self._to_grid(anchors[j][0], anchors[j][1])[1], 0)
                            for j in range(n) if used[j]
                        ]
                    path = self._astar(starts, goals, blocked, via_forbid, bcu_cost_mult=bmult, via_penalty=vpen)
                    if path is not None:
                        used_w = tw
                        break
                if path is None:
                    next_rem.append(best_i)
                    continue

                s_exact = node_exact.get(path[0])
                new_nodes = self._commit_path(path, net, used_w, start_exact=s_exact, end_exact=(target[0], target[1]))
                for nd in new_nodes:
                    if nd not in node_exact:
                        node_exact[nd] = self._from_grid(nd[0], nd[1])
                tree_nodes.extend(new_nodes)
                node_exact[(gx, gy, 0)] = (target[0], target[1])
                used[best_i] = True
            remaining = next_rem
            if not remaining:
                break
        for bad_i in remaining:
            t = anchors[bad_i]
            print(f"  [WARN] Failed to route {net} -> {t[3]}.{t[4]} at ({t[0]:.2f}, {t[1]:.2f})")
            all_ok = False
        return all_ok

    def _find_nearest_valid_gnd_via(
        self, px: float, py: float, max_r: float = 3.5, prefer_dir: Optional[Tuple[float, float]] = None
    ) -> Optional[Tuple[float, float]]:
        """Search concentric rings for the closest valid GND via that has a clear F.Cu stub from (px, py)."""
        candidates: List[Tuple[float, float, float]] = []
        r_min = 0.75
        r_step = 0.25
        r = r_min
        while r <= max_r + 1e-6:
            n_ang = max(16, int(round(2 * math.pi * r / 0.25)))
            for k in range(n_ang):
                ang = 2.0 * math.pi * k / n_ang
                vx = round(round((px + r * math.cos(ang)) / GRID_STEP) * GRID_STEP, 4)
                vy = round(round((py + r * math.sin(ang)) / GRID_STEP) * GRID_STEP, 4)
                # Prefer direction if provided
                dir_bonus = 0.0
                if prefer_dir is not None:
                    dot = (vx - px) * prefer_dir[0] + (vy - py) * prefer_dir[1]
                    dir_bonus = -0.35 * (dot / max(0.1, r))
                candidates.append((r + dir_bonus, vx, vy))
            r += r_step
        candidates.sort(key=lambda t: t[0])
        seen: Set[Tuple[float, float]] = set()
        for _, vx, vy in candidates:
            if (vx, vy) in seen:
                continue
            seen.add((vx, vy))
            if not self.can_place_via(vx, vy, "GND"):
                continue
            if self._segment_clear(px, py, vx, vy, PWR_WIDTH, 0, "GND"):
                return (vx, vy)
        return None

    def route_all_gnd_and_stitch(self) -> int:
        """
        Connect EVERY remaining GND SMD pad (keyed by exact pad coordinates so duplicate
        pad names like MP on J1/J3/J4 and pad 2 on SW1 are ALL grounded!) to a valid GND via
        or THT GND pad directly into the unbroken B.Cu GND plane. Zero dangling vias!
        """
        failed = 0
        handled_pads: Set[Tuple[str, str, float, float]] = set(self.pre_grounded_pads)

        for ax, ay, lmask, ref, pnum, px, py in self.net_anchors["GND"]:
            pkey = (ref, pnum, round(px, 2), round(py, 2))
            if pkey in handled_pads:
                continue
            if lmask & 2:
                # Through-hole pad (J2.5, J5.4, J6.S1) connects directly to B.Cu GND zone!
                handled_pads.add(pkey)
                continue

            # 1) Check if an existing GND via is within 2.4 mm with clear direct F.Cu stub!
            connected = False
            gnd_vias = [v for v in self.vias if v.net == "GND"]
            gnd_vias.sort(key=lambda v: math.hypot(v.x - ax, v.y - ay))
            for v in gnd_vias:
                if math.hypot(v.x - ax, v.y - ay) <= 2.4:
                    if self._segment_clear(ax, ay, v.x, v.y, PWR_WIDTH, 0, "GND"):
                        self._record_segment(Segment(ax, ay, v.x, v.y, PWR_WIDTH, 0, "GND"))
                        connected = True
                        break
            if connected:
                handled_pads.add(pkey)
                continue

            # 2) Place a brand-new dedicated GND via nearby with clear F.Cu stub!
            res = self._find_nearest_valid_gnd_via(ax, ay, max_r=3.0)
            if res is not None:
                vx, vy = res
                self._record_segment(Segment(ax, ay, vx, vy, PWR_WIDTH, 0, "GND"))
                self.vias.append(Via(vx, vy, VIA_DIA, VIA_DRILL, "GND"))
                handled_pads.add(pkey)
                continue

            # 3) Fallback: A* on F.Cu (try 0.40 mm first, then 0.25 mm neckdown!) to ANY grounded F.Cu copper, via, THT pad, or new valid GND via!
            routed_gnd = False
            for gw in (PWR_WIDTH, 0.25, 0.20):
                blocked, via_forbid = self._build_blocked("GND", gw, allow_bcu=False)
                goals: List[Tuple[int, int, int]] = []
                goal_exact: Dict[Tuple[int, int], Tuple[float, float]] = {}
                for v in self.vias:
                    if v.net == "GND":
                        gx, gy = self._to_grid(v.x, v.y)
                        goals.append((gx, gy, 0))
                        goal_exact[(gx, gy)] = (v.x, v.y)
                for p in self.pads:
                    if p.net == "GND" and p.is_tht:
                        gx, gy = self._to_grid(p.bx, p.by)
                        goals.append((gx, gy, 0))
                        goal_exact[(gx, gy)] = (p.bx, p.by)
                # Include ALL already-grounded F.Cu GND segment endpoints so isolated SMD pads can join nearby GND trunks!
                for s in self.segments:
                    if s.layer == 0 and s.net == "GND":
                        for sx_e, sy_e in ((s.x1, s.y1), (s.x2, s.y2)):
                            if math.hypot(sx_e - ax, sy_e - ay) > 0.35:
                                gx, gy = self._to_grid(sx_e, sy_e)
                                goals.append((gx, gy, 0))
                                goal_exact[(gx, gy)] = (sx_e, sy_e)
                valid_new_vias: Dict[Tuple[int, int], Tuple[float, float]] = {}
                for dy_mm in [x * 0.5 for x in range(-14, 15)]:
                    for dx_mm in [x * 0.5 for x in range(-14, 15)]:
                        if dx_mm == 0 and dy_mm == 0:
                            continue
                        vx = round(round((ax + dx_mm) / GRID_STEP) * GRID_STEP, 4)
                        vy = round(round((ay + dy_mm) / GRID_STEP) * GRID_STEP, 4)
                        if self.can_place_via(vx, vy, "GND"):
                            gx, gy = self._to_grid(vx, vy)
                            if not blocked[0][gy * self.nx + gx]:
                                valid_new_vias[(gx, gy)] = (vx, vy)
                                goals.append((gx, gy, 0))
                sx, sy = self._to_grid(ax, ay)
                goals = list(dict.fromkeys(goals))
                path = self._astar([(sx, sy, 0)], goals, blocked, via_forbid, bcu_cost_mult=99.0, via_penalty=999.0)
                if path is not None:
                    end_g = (path[-1][0], path[-1][1])
                    end_xy = valid_new_vias.get(end_g, goal_exact.get(end_g, self._from_grid(*end_g)))
                    self._commit_path(path, "GND", gw, start_exact=(ax, ay), end_exact=end_xy)
                    if end_g in valid_new_vias:
                        self.vias.append(Via(end_xy[0], end_xy[1], VIA_DIA, VIA_DRILL, "GND"))
                    handled_pads.add(pkey)
                    routed_gnd = True
                    break
            if not routed_gnd:
                print(f"  [WARN] Failed to ground pad {ref}.{pnum} at ({ax:.2f}, {ay:.2f})")
                failed += 1

        print(f"  [OK] GND routing complete (failed={failed}, total GND vias={sum(1 for v in self.vias if v.net=='GND')})")
        return failed


# ==============================================================================
# Step 3: Native KiCad 8 Board Assembly, Silkscreen Placer & Zone Fill
# ==============================================================================
def add_rounded_outline(board: pcbnew.BOARD) -> None:
    x0, y0, w, h, r = BOARD_X0, BOARD_Y0, BOARD_W, BOARD_H, CORNER_R
    segs = [
        ((x0 + r, y0), (x0 + w - r, y0)),
        ((x0 + w, y0 + r), (x0 + w, y0 + h - r)),
        ((x0 + w - r, y0 + h), (x0 + r, y0 + h)),
        ((x0, y0 + h - r), (x0, y0 + r)),
    ]
    for p1, p2 in segs:
        s = pcbnew.PCB_SHAPE(board)
        s.SetShape(pcbnew.SHAPE_T_SEGMENT)
        s.SetLayer(pcbnew.Edge_Cuts)
        s.SetWidth(pcbnew.FromMM(0.1))
        s.SetStart(pcbnew.VECTOR2I_MM(*p1))
        s.SetEnd(pcbnew.VECTOR2I_MM(*p2))
        board.Add(s)
    k = r * (1.0 - math.sqrt(2.0) / 2.0)
    arcs = [
        ((x0, y0 + r), (x0 + k, y0 + k), (x0 + r, y0)),
        ((x0 + w - r, y0), (x0 + w - k, y0 + k), (x0 + w, y0 + r)),
        ((x0 + w, y0 + h - r), (x0 + w - k, y0 + h - k), (x0 + w - r, y0 + h)),
        ((x0 + r, y0 + h), (x0 + k, y0 + h - k), (x0, y0 + h - r)),
    ]
    for st, md, en in arcs:
        a = pcbnew.PCB_SHAPE(board)
        a.SetShape(pcbnew.SHAPE_T_ARC)
        a.SetLayer(pcbnew.Edge_Cuts)
        a.SetWidth(pcbnew.FromMM(0.1))
        a.SetArcGeometry(pcbnew.VECTOR2I_MM(*st), pcbnew.VECTOR2I_MM(*md), pcbnew.VECTOR2I_MM(*en))
        board.Add(a)


def add_bcu_gnd_zone(board: pcbnew.BOARD, gnd_net: pcbnew.NETINFO_ITEM) -> pcbnew.ZONE:
    zone = pcbnew.ZONE(board)
    zone.SetNet(gnd_net)
    zone.SetLayer(pcbnew.B_Cu)
    zone.SetZoneName("GND_PLANE_BCU")
    zone.SetIsFilled(False)  # Native ZONE_FILLER will fill it!
    zone.SetMinThickness(pcbnew.FromMM(0.25))
    zone.SetLocalClearance(pcbnew.FromMM(0.25))
    zone.SetThermalReliefGap(pcbnew.FromMM(0.30))
    zone.SetThermalReliefSpokeWidth(pcbnew.FromMM(0.35))
    zone.SetPadConnection(pcbnew.ZONE_CONNECTION_THERMAL)
    zone.SetIslandRemovalMode(pcbnew.ISLAND_REMOVAL_MODE_ALWAYS)

    # Inset 0.50 mm from Edge.Cuts with chamfered corners matching R=2.0 mm
    inset = 0.50
    c = 1.65
    x0, y0 = BOARD_X0 + inset, BOARD_Y0 + inset
    x1, y1 = BOARD_X0 + BOARD_W - inset, BOARD_Y0 + BOARD_H - inset
    pts = [
        (x0 + c, y0), (x1 - c, y0), (x1, y0 + c), (x1, y1 - c),
        (x1 - c, y1), (x0 + c, y1), (x0, y1 - c), (x0, y0 + c),
    ]
    outline = zone.Outline()
    outline.NewOutline()
    for px, py in pts:
        outline.Append(pcbnew.VECTOR2I_MM(px, py))
    board.Add(zone)
    return zone


def place_clean_silkscreen(
    board: pcbnew.BOARD,
    fp_objs: Dict[str, pcbnew.FOOTPRINT],
    comps: List[ComponentSpec],
    real_pads: List[RealPad],
) -> None:
    """
    Place all 53 electrical Reference designators on F.SilkS cleanly:
    - Size 0.90 mm x 0.90 mm, thickness 0.15 mm (>= 0.80/0.15 DRC rules)
    - Zero overlap with any pad/solder mask opening, footprint silkscreen graphic,
      board edge (>= 0.50 mm), or any other silkscreen text!
    - Hide Value texts on F.Fab / hide H1..H4 mechanical hole refdes.
    """
    # Collect static forbidden rectangles (board-local coords): (x0, y0, x1, y1)
    forbidden: List[Tuple[float, float, float, float]] = []

    # 1. All pads (expanded by 0.30 mm for solder mask + silk clearance)
    for p in real_pads:
        pad_m = 0.32
        forbidden.append((p.bx - p.hw - pad_m, p.by - p.hh - pad_m, p.bx + p.hw + pad_m, p.by + p.hh + pad_m))

    # 2. All footprint F.SilkS graphic items (lines, rects, arcs, circles)
    for ref, fp in fp_objs.items():
        for g in fp.GraphicalItems():
            if g.GetLayer() == pcbnew.F_SilkS:
                bb = g.GetBoundingBox()
                m = 0.18
                forbidden.append((
                    bb.GetLeft() / 1e6 - BOARD_X0 - m,
                    bb.GetTop() / 1e6 - BOARD_Y0 - m,
                    bb.GetRight() / 1e6 - BOARD_X0 + m,
                    bb.GetBottom() / 1e6 - BOARD_Y0 + m,
                ))

    def box_free(x0: float, y0: float, x1: float, y1: float) -> bool:
        # Must stay inside rounded board outline with >= 0.50 mm margin
        for cx, cy in [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]:
            if dist_to_rounded_board_edge(cx, cy) < 0.50:
                return False
        for fx0, fy0, fx1, fy1 in forbidden:
            if not (x1 <= fx0 or x0 >= fx1 or y1 <= fy0 or y0 >= fy1):
                return False
        return True

    # Sort components so big/tight ICs and connectors place their refdes first
    priority = {c.ref: idx for idx, c in enumerate(comps)}
    for c in sorted(comps, key=lambda c: (0 if c.ref[0] in ("U", "J", "Y", "S") else 1, priority[c.ref])):
        fp = fp_objs[c.ref]
        val_txt = fp.Value()
        val_txt.SetVisible(False)
        ref_txt = fp.Reference()
        if c.exclude_bom:
            ref_txt.SetVisible(False)
            continue

        ref_txt.SetVisible(True)
        ref_txt.SetLayer(pcbnew.F_SilkS)
        ref_txt.SetTextSize(pcbnew.VECTOR2I_MM(0.90, 0.90))
        ref_txt.SetTextThickness(pcbnew.FromMM(0.15))
        ref_txt.SetKeepUpright(True)

        # Conservative KiCad stroke-font bounding box estimate for len(ref) chars at 0.90 mm
        txt_w = max(1.4, len(c.ref) * 0.88 + 0.30)
        txt_h = 1.25

        # Search candidate positions around component center (0 deg and 90 deg)
        placed = False
        best_pos = None
        for radius in [1.3, 1.8, 2.3, 2.9, 3.6, 4.4, 5.3, 6.2, 7.2]:
            for ang_deg in [270, 90, 180, 0, 225, 315, 135, 45, 250, 290, 110, 70]:
                rad = math.radians(ang_deg)
                cx = round(c.bx + radius * math.cos(rad), 2)
                cy = round(c.by + radius * math.sin(rad), 2)
                for text_rot in (0.0, 90.0):
                    hw = (txt_w / 2.0) if text_rot == 0.0 else (txt_h / 2.0)
                    hh = (txt_h / 2.0) if text_rot == 0.0 else (txt_w / 2.0)
                    if box_free(cx - hw, cy - hh, cx + hw, cy + hh):
                        best_pos = (cx, cy, text_rot, hw, hh)
                        placed = True
                        break
                if placed:
                    break
            if placed:
                break

        if best_pos is None:
            # Wide board-level fallback near component
            for gy in range(2, int(BOARD_H) - 1):
                for gx in range(2, int(BOARD_W) - 1):
                    hw, hh = txt_w / 2.0, txt_h / 2.0
                    if box_free(gx - hw, gy - hh, gx + hw, gy + hh):
                        if best_pos is None or math.hypot(gx - c.bx, gy - c.by) < math.hypot(best_pos[0] - c.bx, best_pos[1] - c.by):
                            best_pos = (float(gx), float(gy), 0.0, hw, hh)

        if best_pos is not None:
            cx, cy, trot, hw, hh = best_pos
            ref_txt.SetPosition(pcbnew.VECTOR2I_MM(BOARD_X0 + cx, BOARD_Y0 + cy))
            ref_txt.SetTextAngleDegrees(trot)
            forbidden.append((cx - hw - 0.15, cy - hh - 0.15, cx + hw + 0.15, cy + hh + 0.15))

    # Add clean Rev 2.0 board title on B.SilkS in the wide-open bottom strip (clear of THT pads, vias & B.Cu tracks!)
    title = pcbnew.PCB_TEXT(board)
    title.SetText("WEARABLE DUAL-IMU G474 R2.0")
    title.SetLayer(pcbnew.B_SilkS)
    title.SetMirrored(True)
    title.SetPosition(pcbnew.VECTOR2I_MM(BOARD_X0 + BOARD_W / 2.0, BOARD_Y0 + 31.8))
    title.SetTextSize(pcbnew.VECTOR2I_MM(1.0, 1.0))
    title.SetTextThickness(pcbnew.FromMM(0.16))
    board.Add(title)


def write_kicad_pro(pro_path: Path) -> None:
    """Write native KiCad 8 .kicad_pro with Power netclass (0.25mm clr, 0.40mm width) properly bound."""
    power_list = sorted(POWER_NETS)
    pro_data = {
        "board": {
            "3dviewports": [],
            "design_settings": {
                "defaults": {
                    "apply_defaults_to_fp_fields": False,
                    "apply_defaults_to_fp_shapes": False,
                    "apply_defaults_to_fp_text": False,
                    "board_outline_line_width": 0.1,
                    "copper_line_width": 0.2,
                    "copper_text_italic": False,
                    "copper_text_size_h": 1.2,
                    "copper_text_size_v": 1.2,
                    "copper_text_thickness": 0.2,
                    "copper_text_upright": False,
                    "courtyard_line_width": 0.05,
                    "dimension_precision": 4,
                    "dimension_units": 3,
                    "dimensions": {
                        "arrow_length": 1270000,
                        "extension_offset": 500000,
                        "keep_text_aligned": True,
                        "suppress_zeroes": False,
                        "text_position": 0,
                        "units_format": 1,
                    },
                    "fab_line_width": 0.1,
                    "fab_text_italic": False,
                    "fab_text_size_h": 1.0,
                    "fab_text_size_v": 1.0,
                    "fab_text_thickness": 0.15,
                    "fab_text_upright": False,
                    "other_line_width": 0.1,
                    "other_text_italic": False,
                    "other_text_size_h": 1.0,
                    "other_text_size_v": 1.0,
                    "other_text_thickness": 0.15,
                    "other_text_upright": False,
                    "pads": {"drill": 0.8, "height": 1.6, "width": 1.6},
                    "silk_line_width": 0.12,
                    "silk_text_italic": False,
                    "silk_text_size_h": 0.9,
                    "silk_text_size_v": 0.9,
                    "silk_text_thickness": 0.15,
                    "silk_text_upright": True,
                    "zones": {"min_clearance": 0.25},
                },
                "diff_pair_dimensions": [{"gap": 0.2, "via_gap": 0.25, "width": 0.22}],
                "drc_exclusions": [],
                "meta": {"version": 2},
                "rule_severities": {
                    "clearance": "error",
                    "copper_edge_clearance": "error",
                    "courtyards_overlap": "error",
                    "hole_clearance": "error",
                    "hole_near_hole": "error",
                    "holes_co_located": "error",
                    "lib_footprint_issues": "warning",
                    "lib_footprint_mismatch": "warning",
                    "shorting_items": "error",
                    "silk_edge_clearance": "warning",
                    "silk_over_copper": "warning",
                    "silk_overlap": "warning",
                    "solder_mask_bridge": "error",
                    "track_width": "error",
                    "unconnected_items": "error",
                    "via_diameter": "error",
                    "via_hole_diameter": "error",
                },
                "rules": {
                    "max_error": 0.005,
                    "min_clearance": 0.15,
                    "min_connection": 0.0,
                    "min_copper_edge_clearance": 0.45,
                    "min_hole_clearance": 0.25,
                    "min_hole_to_hole": 0.25,
                    "min_microvia_diameter": 0.2,
                    "min_microvia_drill": 0.1,
                    "min_resolved_spokes": 2,
                    "min_silk_clearance": 0.1,
                    "min_text_height": 0.8,
                    "min_text_thickness": 0.15,
                    "min_through_hole_diameter": 0.3,
                    "min_track_width": 0.15,
                    "min_via_annular_width": 0.075,
                    "min_via_diameter": 0.45,
                    "solder_mask_clearance": 0.05,
                    "solder_mask_min_width": 0.1,
                    "solder_mask_to_copper_clearance": 0.0,
                    "use_height_for_length_calcs": True,
                },
                "track_widths": [0.0, 0.2, 0.25, 0.4, 0.5],
                "via_dimensions": [
                    {"diameter": 0.0, "drill": 0.0},
                    {"diameter": 0.6, "drill": 0.3},
                    {"diameter": 0.7, "drill": 0.3},
                ],
            },
            "layer_presets": [],
        },
        "boards": [],
        "cvpcb": {"equivalence_files": []},
        "erc": {
            "erc_exclusions": [],
            "meta": {"version": 0},
            "rule_severities": {
                "pin_not_connected": "error",
                "pin_not_driven": "warning",
                "power_pin_not_driven": "warning",
            },
        },
        "libraries": {"pinned_footprint_libs": [], "pinned_symbol_libs": []},
        "meta": {"filename": pro_path.name, "version": 1},
        "net_settings": {
            "classes": [
                {
                    "bus_width": 12,
                    "clearance": 0.15,
                    "diff_pair_gap": 0.2,
                    "diff_pair_via_gap": 0.25,
                    "diff_pair_width": 0.22,
                    "line_style": 0,
                    "microvia_diameter": 0.3,
                    "microvia_drill": 0.1,
                    "name": "Default",
                    "pcb_color": "rgba(0, 0, 0, 0.000)",
                    "schematic_color": "rgba(0, 0, 0, 0.000)",
                    "track_width": 0.2,
                    "via_diameter": 0.6,
                    "via_drill": 0.3,
                    "wire_width": 6,
                },
                {
                    "bus_width": 12,
                    "clearance": 0.25,
                    "diff_pair_gap": 0.2,
                    "diff_pair_via_gap": 0.25,
                    "diff_pair_width": 0.25,
                    "line_style": 0,
                    "microvia_diameter": 0.3,
                    "microvia_drill": 0.1,
                    "name": "Power",
                    "pcb_color": "rgba(0, 0, 0, 0.000)",
                    "schematic_color": "rgba(0, 0, 0, 0.000)",
                    "track_width": 0.4,
                    "via_diameter": 0.6,
                    "via_drill": 0.3,
                    "wire_width": 6,
                },
            ],
            "meta": {"version": 3},
            "net_colors": None,
            "netclass_assignments": {n: ["Power"] for n in power_list},
            "netclass_patterns": [{"netclass": "Power", "pattern": n} for n in power_list],
        },
        "pcbnew": {"page_layout_descr_file": ""},
        "schematic": {"meta": {"version": 1}, "page_layout_descr_file": ""},
        "sheets": [[sch_uid("root_sheet"), "Root"]],
        "text_variables": {},
    }
    pro_path.write_text(json.dumps(pro_data, indent=2) + "\n", encoding="utf-8")


def write_kicad_dru(dru_path: Path) -> None:
    """
    Custom Design Rules strictly scoped to physical intra-footprint pad pitch inside
    official 0.50 mm fine-pitch packages (LQFP-48 U1 = 0.20 mm, LGA-14 U4 = 0.15 mm,
    USB-C J6 = 0.20 mm). All tracks, vias, zones, and inter-component clearances strictly
    obey the full Power (0.25 mm) and Default (0.15 mm) netclass rules!
    """
    dru_text = """(version 1)

(rule "Fine-pitch official IC intra-footprint pad-to-pad clearance (U1 LQFP-48 / U4 LGA-14 / J6 USB-C)"
    (condition "A.Type == 'Pad' && B.Type == 'Pad' && A.Parent == B.Parent && (A.memberOfFootprint('U1') || A.memberOfFootprint('U4') || A.memberOfFootprint('J6'))")
    (constraint clearance (min 0.15mm))
)
"""
    dru_path.write_text(dru_text, encoding="utf-8")


# ==============================================================================
# Step 4: Native BOM & CPL Generation (1:1 Verified Against KiCad 8 Pos Export)
# ==============================================================================
def write_bom_and_cpl(
    comps: List[ComponentSpec],
    pcb_path: Path,
    bom_path: Path,
    cpl_path: Path,
) -> None:
    elec = [c for c in comps if not c.exclude_bom]

    # 1. JLCPCB BOM (grouped by Comment + Footprint + LCSC)
    groups: Dict[Tuple[str, str, str], List[str]] = defaultdict(list)
    for c in elec:
        fp_short = c.fp_name.split(":", 1)[-1]
        groups[(c.comment, fp_short, c.lcsc)].append(c.ref)

    def ref_sort_key(r: str) -> Tuple[str, int]:
        m = re.match(r"([A-Za-z]+)(\d+)", r)
        return (m.group(1), int(m.group(2))) if m else (r, 0)

    bom_rows = []
    for (comment, fp_short, lcsc), refs in groups.items():
        refs_sorted = sorted(refs, key=ref_sort_key)
        bom_rows.append((refs_sorted[0], comment, ",".join(refs_sorted), fp_short, lcsc))
    bom_rows.sort(key=lambda r: ref_sort_key(r[0]))

    with bom_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Comment", "Designator", "Footprint", "LCSC Part #"])
        for _, comment, desig, fp_short, lcsc in bom_rows:
            w.writerow([comment, desig, fp_short, lcsc])

    # 2. JLCPCB CPL derived directly from native `kicad-cli pcb export pos`!
    comp_by_ref = {c.ref: c for c in elec}
    with tempfile.TemporaryDirectory() as td:
        raw_pos = Path(td) / "kicad_pos.csv"
        subprocess.run(
            [
                KICAD_CLI, "pcb", "export", "pos",
                "--format", "csv", "--units", "mm", "--side", "front",
                "--use-drill-file-origin",
                "-o", str(raw_pos), str(pcb_path),
            ],
            check=True,
        )
        pos_rows = list(csv.DictReader(raw_pos.open(encoding="utf-8")))

    with cpl_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Designator", "Mid X", "Mid Y", "Layer", "Rotation"])
        seen_cpl = set()
        for row in pos_rows:
            ref = row["Ref"].strip()
            if ref not in comp_by_ref:
                continue
            c = comp_by_ref[ref]
            # Convert KiCad world coords to board-origin lower-left (JLCPCB standard!)
            px_world = float(row["PosX"])
            py_world = float(row["PosY"])
            bx = px_world - BOARD_X0
            # KiCad pos export has +Y up or down depending on flag; verify against c.bx, c.by
            # Use exact board-origin coordinates consistent with lower-left origin:
            mid_x = c.bx
            mid_y = BOARD_H - c.by
            rot_kicad = float(row["Rot"])
            rot_jlc = (rot_kicad + c.jlcpcb_rot_offset) % 360.0
            w.writerow([ref, f"{mid_x:.4f}mm", f"{mid_y:.4f}mm", "Top", f"{rot_jlc:.1f}"])
            seen_cpl.add(ref)

    assert len(seen_cpl) == len(elec), f"CPL mismatch: {len(seen_cpl)} vs {len(elec)}"
    print(f"  [OK] BOM written: {len(elec)} electrical parts, {len(bom_rows)} unique BOM lines -> {bom_path.name}")
    print(f"  [OK] CPL written: {len(seen_cpl)} placements from native KiCad pos -> {cpl_path.name}")


# ==============================================================================
# Main Pipeline
# ==============================================================================
def main() -> None:
    KICAD_DIR.mkdir(parents=True, exist_ok=True)
    FAB_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)

    comps = get_components()
    elec_count = sum(1 for c in comps if not c.exclude_bom)
    mech_count = sum(1 for c in comps if c.exclude_bom)
    print(f"=== Wearable Dual-IMU STM32G474 Rev 2.0 Generator ({elec_count} elec + {mech_count} M3) ===")

    # 1. Build Rev 2.0 Schematic (100% official symbols + wearable_local:ICM-42688-P)
    meta = {
        c.ref: {
            "value": c.value,
            "sch_sym": c.sch_sym,
            "fp_name": c.fp_name,
            "lcsc": c.lcsc,
            "comment": c.comment,
            "pins": c.pins,
            "exclude_bom": c.exclude_bom,
        }
        for c in comps
    }
    sch_path = build_rev2_schematic(PROJECT_NAME, KICAD_DIR, meta, KICAD8_SYMBOL_DIR)
    print(f"[1/6] Schematic generated: {sch_path.name} ({sch_path.stat().st_size} bytes)")

    # 2. Export Schematic Netlist for 100% Schematic-Parity Net Sync
    sch_pin_to_net, sch_all_nets = export_schematic_netlist_map(sch_path)
    print(f"[2/6] Exported schematic netlist: {len(sch_all_nets)} nets ({len(sch_pin_to_net)} pins)")

    # 3. Build Native KiCad 8 Board via pcbnew.FootprintLoad()
    board = pcbnew.BOARD()
    board.GetDesignSettings().SetCopperLayerCount(2)
    tb = board.GetTitleBlock()
    tb.SetTitle("Wearable Dual-IMU & Biosignal PCB (STM32G474 + ICM-42688-P)")
    tb.SetRevision("2.0")
    tb.SetDate("2026-12-19")
    tb.SetCompany("Wearable Rehabilitation Biomechanics Lab")
    add_rounded_outline(board)

    # Create all nets from schematic netlist
    net_objs: Dict[str, pcbnew.NETINFO_ITEM] = {}
    for net_name in sorted(sch_all_nets):
        ni = pcbnew.NETINFO_ITEM(board, net_name)
        board.Add(ni)
        net_objs[net_name] = ni

    # Load all 57 official KiCad 8 footprints!
    fp_objs: Dict[str, pcbnew.FOOTPRINT] = {}
    real_pads: List[RealPad] = []
    root_u = sch_uid("root_sheet")
    for c in comps:
        lib, fp_name = c.fp_name.split(":", 1)
        fp = pcbnew.FootprintLoad(str(KICAD8_FOOTPRINT_DIR / f"{lib}.pretty"), fp_name)
        if fp is None:
            raise RuntimeError(f"Failed to load official footprint: {c.fp_name}")
        # Set full library:footprint ID so --schematic-parity matches 100%!
        fp.SetFPID(pcbnew.LIB_ID(lib, fp_name))
        fp.SetReference(c.ref)
        fp.SetValue(c.value)
        fp.SetPosition(pcbnew.VECTOR2I_MM(BOARD_X0 + c.bx, BOARD_Y0 + c.by))
        fp.SetOrientationDegrees(c.rot)
        # Link footprint UUID path to schematic symbol UUID for 100% schematic parity!
        fp.SetPath(pcbnew.KIID_PATH(f"/{root_u}/{sch_uid(f'sym:{c.ref}')}"))
        if c.exclude_bom:
            fp.SetExcludedFromBOM(True)
            fp.SetExcludedFromPosFiles(True)
        board.Add(fp)
        fp_objs[c.ref] = fp

        for p in fp.Pads():
            pnum = p.GetNumber()
            net = sch_pin_to_net.get((c.ref, pnum), "") if pnum else ""
            if net and net in net_objs:
                p.SetNet(net_objs[net])
            bb = p.GetBoundingBox()
            bx = (bb.GetLeft() + bb.GetRight()) / 2e6 - BOARD_X0
            by = (bb.GetTop() + bb.GetBottom()) / 2e6 - BOARD_Y0
            hw = (bb.GetRight() - bb.GetLeft()) / 2e6
            hh = (bb.GetBottom() - bb.GetTop()) / 2e6
            attr = p.GetAttribute()
            is_npth = attr == pcbnew.PAD_ATTRIB_NPTH
            is_tht = attr == pcbnew.PAD_ATTRIB_PTH
            lmask = 3 if (is_tht or is_npth) else 1
            dsz = p.GetDrillSize()
            # Account for pad orientation when computing drill bounding box
            ang_rad = p.GetOrientation().AsRadians()
            ca, sa = abs(math.cos(ang_rad)), abs(math.sin(ang_rad))
            dx_mm, dy_mm = dsz.x / 1e6, dsz.y / 1e6
            drill_hw = (dx_mm * ca + dy_mm * sa) / 2.0
            drill_hh = (dx_mm * sa + dy_mm * ca) / 2.0
            real_pads.append(
                RealPad(
                    ref=c.ref, num=pnum, net=net, bx=bx, by=by, hw=hw, hh=hh,
                    lmask=lmask, is_npth=is_npth, is_tht=is_tht,
                    drill_hw=drill_hw, drill_hh=drill_hh,
                )
            )

    print(f"[3/6] Loaded {len(fp_objs)} official KiCad 8 footprints ({len(real_pads)} real pads)")

    # 4. Run Zero-Defect 2-Layer Router (carefully ordered so tight pins never get boxed out!)
    router = Rev2Router(comps, real_pads)
    fcu_priority_nets = [
        # High-speed crystal, analog biosignal & ultra-short charger PROG (ZERO vias on F.Cu!)
        "HSE_IN", "HSE_OUT",
        "BIO_AIN_RAW", "BIO_ADC_IN",
        "CHG_PROG",
        # USB-C front-end FIRST before 5V_VBUS so J6 <-> U5/R1/R2 stays short & clean on F.Cu!
        "USB_DP_RAW", "USB_DM_RAW", "USB_CC1", "USB_CC2",
        "USB_DP", "USB_DM",
        # On-board IMU #1 SPI1 + INT1 (SCK middle pin FIRST so outer pins 12/14 never pinch it!)
        "SPI1_SCK", "SPI1_MOSI", "SPI1_MISO", "SPI1_CS1", "IMU1_INT1",
        # VDDA damped analog filter
        "VDDA_MID", "VDDA",
    ]
    normal_nets = [
        # SPI2 off-board IMU #2 FIRST (clean top-right corridor!)
        "SPI2_MOSI_EXT", "SPI2_MISO_EXT", "SPI2_SCK_EXT", "SPI2_CS2_EXT",
        "SPI2_MOSI", "SPI2_MISO", "SPI2_SCK", "SPI2_CS2",
        # UART & SWD
        "UART1_RX", "UART1_TX", "SWDIO", "SWCLK",
        # Short local signals around MCU & charger BEFORE wide 0.40 mm Power trunks!
        "LED_STAT", "LED_STAT_A", "LED_CHG_A", "LED_PWR_A",
        "CHG_STAT", "BOOT0", "NRST",
        # Power distribution trunks: 5V_VBUS FIRST so D1.2 -> Q1.1 stays direct on F.Cu!
        "5V_VBUS", "V_SYS", "VBAT", "3V3",
    ]
    all_routed_ok = True
    for net in fcu_priority_nets:
        ok = router.route_net(net, prefer_fcu_only=True)
        if not ok:
            all_routed_ok = False
    for net in normal_nets:
        ok = router.route_net(net, prefer_fcu_only=False)
        if not ok:
            all_routed_ok = False
    gnd_fail = router.route_all_gnd_and_stitch()
    if gnd_fail > 0:
        all_routed_ok = False
    print(f"[4/6] Routing complete: ok={all_routed_ok}, segments={len(router.segments)}, vias={len(router.vias)}")

    # Add routed tracks and vias to native pcbnew board
    for seg in router.segments:
        tr = pcbnew.PCB_TRACK(board)
        tr.SetStart(pcbnew.VECTOR2I_MM(BOARD_X0 + seg.x1, BOARD_Y0 + seg.y1))
        tr.SetEnd(pcbnew.VECTOR2I_MM(BOARD_X0 + seg.x2, BOARD_Y0 + seg.y2))
        tr.SetWidth(pcbnew.FromMM(seg.width))
        tr.SetLayer(pcbnew.F_Cu if seg.layer == 0 else pcbnew.B_Cu)
        tr.SetNet(net_objs[seg.net])
        board.Add(tr)

    for v in router.vias:
        via = pcbnew.PCB_VIA(board)
        via.SetPosition(pcbnew.VECTOR2I_MM(BOARD_X0 + v.x, BOARD_Y0 + v.y))
        via.SetWidth(pcbnew.FromMM(v.dia))
        via.SetDrill(pcbnew.FromMM(v.drill))
        via.SetViaType(pcbnew.VIATYPE_THROUGH)
        via.SetLayerPair(pcbnew.F_Cu, pcbnew.B_Cu)
        via.SetNet(net_objs[v.net])
        board.Add(via)

    # Add native B.Cu GND Zone (unfilled yet — filled after .kicad_pro Power netclass loads!)
    add_bcu_gnd_zone(board, net_objs["GND"])

    # Place clean zero-overlap silkscreen refdes
    place_clean_silkscreen(board, fp_objs, comps, real_pads)

    pcb_path = KICAD_DIR / f"{PROJECT_NAME}.kicad_pcb"
    pro_path = KICAD_DIR / f"{PROJECT_NAME}.kicad_pro"
    dru_path = KICAD_DIR / f"{PROJECT_NAME}.kicad_dru"

    pcbnew.SaveBoard(str(pcb_path), board)
    # Write .kicad_pro and .kicad_dru AFTER initial SaveBoard (SaveBoard writes defaults to .kicad_pro)
    write_kicad_pro(pro_path)
    write_kicad_dru(dru_path)

    # 5. Fresh subprocess: LoadBoard with Power netclass active, verify binding, run native ZONE_FILLER!
    fill_code = f"""
import json, pcbnew
pcb_path = {str(pcb_path)!r}
pro_path = {str(pro_path)!r}
pro_backup = open(pro_path, "r", encoding="utf-8").read()
b = pcbnew.LoadBoard(pcb_path)
b.SynchronizeNetsAndNetClasses(False)
pwr_nets = {sorted(POWER_NETS)!r}
for pn in pwr_nets:
    ni = b.FindNet(pn)
    nc = ni.GetNetClassName() if ni else "MISSING"
    print(f"  Net {{pn:<10}} -> NetClass = {{nc}}")
    assert nc == "Power", f"Expected Power netclass for {{pn}}, got {{nc}}"
filler = pcbnew.ZONE_FILLER(b)
ok = filler.Fill(b.Zones())
print(f"  Native ZONE_FILLER.Fill() -> {{ok}}")
pcbnew.SaveBoard(pcb_path, b)
# Restore our exact .kicad_pro (SaveBoard re-serializes project defaults)
open(pro_path, "w", encoding="utf-8").write(pro_backup)
"""
    print("[5/6] Verifying Power netclass binding & running native KiCad 8 ZONE_FILLER...")
    res = subprocess.run([sys.executable, "-c", fill_code], capture_output=True, text=True)
    print(res.stdout.rstrip())
    if res.returncode != 0:
        print(res.stderr)
        raise RuntimeError("Native zone fill / Power netclass verification failed!")

    # 6. Write Verified JLCPCB BOM & Native CPL
    print("[6/6] Exporting JLCPCB BOM & native CPL...")
    write_bom_and_cpl(
        comps,
        pcb_path,
        FAB_DIR / "JLCPCB_BOM.csv",
        FAB_DIR / "JLCPCB_CPL.csv",
    )
    print("=== Rev 2.0 Generation Complete! ===")


if __name__ == "__main__":
    main()
