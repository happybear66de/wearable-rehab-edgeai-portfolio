import os
import shutil
import tempfile
from build123d import *

# ==============================================================================
# Parametric 2-Piece Wearable Knee-Brace Sensor Housing Assembly (Rev 2.0)
# Strictly mated to native KiCad 8.0.9 PCB: wearable_dual_imu_g474.kicad_pcb
# Verified against real KiCad STEP export (wearable_dual_imu_g474_pcb.step):
#   - Board: 54.0 x 36.0 x 1.6 mm, corner R=2.0 mm, 4x M3 holes at (+/-23.0, +/-14.0)
#   - Tallest components: J2 (SWD 5P) & J5 (UART 4P) 2.54mm headers (+8.54 mm top, -1.35 mm THT pins)
#   - J1 (JST-PH 2P vertical LiPo battery jack): ~6.0 mm receptacle / ~8.0 mm mated plug
#   - Right-handed frame centered on PCB: X = mid_x - 27.0, Y = mid_y - 18.0
# ==============================================================================

# --- Parametric Design Variables (mm) ---
PCB_L = 54.0
PCB_W = 36.0
PCB_T = 1.6
PCB_R = 2.0
PCB_CLEAR = 0.4           # radial clearance around PCB perimeter

WALL_T = 2.6              # robust FDM/SLA wall (>= 1.25 mm outer lip skirt)
FLOOR_T = 2.0             # skin-side bottom wall thickness
ROOF_T = 2.2              # top lid wall thickness

CAV_L = PCB_L + 2 * PCB_CLEAR   # 54.8 mm
CAV_W = PCB_W + 2 * PCB_CLEAR   # 36.8 mm
OUT_L = CAV_L + 2 * WALL_T      # 60.0 mm
OUT_W = CAV_W + 2 * WALL_T      # 42.0 mm
OUT_R = 4.4
CAV_R = 2.2

# Vertical stackup (Z = 0.0 is skin-side bottom face)
BATT_L = 35.0             # 502535 1S 400mAh LiPo pouch cell
BATT_W = 25.0
BATT_H = 5.0
Z_FLOOR_TOP = FLOOR_T               # 2.0 mm (LiPo rests on skin-side floor)
Z_BATT_TOP = Z_FLOOR_TOP + BATT_H   # 7.0 mm
Z_PCB_BOT = 9.0                     # 2.0 mm clearance above LiPo (clears -1.35 mm THT pin tails!)
Z_PCB_TOP = Z_PCB_BOT + PCB_T       # 10.6 mm
Z_SPLIT = 13.4                      # parting plane splits USB-C & JST-SH cutouts (0 overhang bridges!)
Z_LID_INT = 19.8                    # 9.2 mm headroom above PCB (clears 8.54 mm J2/J5 & mated JST-PH!)
Z_LID_TOP = Z_LID_INT + ROOF_T      # 22.0 mm total compact wearable pod height

# Interlocking tongue-and-groove lip parameters (both walls >= 1.20 mm FDM safe)
LIP_W = 1.2
LIP_H = 1.6                         # base lip Z = 13.4 .. 15.0 mm
LIP_CLEAR = 0.15                    # lid skirt = 2.6 - 1.2 - 0.15 = 1.25 mm

# 4x M3 Mounting Bosses (exact Rev 2.0 H1..H4 pitch = 46.0 x 28.0 mm)
MOUNT_PTS = [(-23.0, -14.0), (23.0, -14.0), (-23.0, 14.0), (23.0, 14.0)]
BASE_BOSS_OD = 7.4                  # 1.70 mm wall around Ø 4.0 mm heat-set insert bore
INSERT_BORE_D = 4.0                 # M3x5 brass heat-set insert bore in base
INSERT_DEPTH = 5.2                  # Z = 9.0 down to 3.8 mm (3.8 mm solid bottom beneath!)
LID_BOSS_LOWER_OD = 6.4             # 1.50 mm wall around Ø 3.4 mm M3 thru-hole; clears lip by 1.2 mm
LID_BOSS_UPPER_OD = 8.25            # 1.25 mm wall around Ø 5.75 mm counterbore; clear of D2 LED!
M3_CLEAR_D = 3.4                    # M3 clearance bore in lid
M3_CBORE_D = 5.75                   # ISO 4762 M3 SHCS head counterbore (5.5 mm max head + 0.25 mm margin)
M3_CBORE_DEPTH = 3.0                # Z_SCREW_SEAT = 19.0 mm (2.8 mm head flush 0.2 mm below roof)
Z_LID_BOSS_STEP = 15.4              # cleanly above base lip Z_SPLIT + LIP_H = 15.0 mm

# Dual Ergonomic 25 mm Knee-Brace Velcro Strap Loops (+Y and -Y sides)
STRAP_SLOT_W = 26.0                 # fits 25 mm elastic anti-slip knee strap
STRAP_SLOT_T = 3.4                  # accommodates folded Velcro strap thickness
STRAP_BAR_T = 3.0                   # outer retaining bridge thickness
STRAP_H = 5.6                       # low-profile wing height flush at Z = 0..5.6 mm
STRAP_PROTRUSION = STRAP_SLOT_T + STRAP_BAR_T  # 6.4 mm beyond OUT_W/2

# Exact Rev 2.0 Connector / Button / LED Coordinates in PCB-centered frame
# J6 USB-C: Mid X=4.7, Mid Y=18.0 -> X=-22.3 (left edge -27.0), Y=0.0
USBC_Y = 0.0
USBC_W = 11.2
USBC_H = 6.0                        # Z = 9.9 .. 15.9 mm: slices base lip at clean 90 deg (0 knife edges!)
USBC_ZC = Z_PCB_TOP + 2.3           # 12.9 mm (clears USB-C plug & straddles Z_SPLIT=13.4 cleanly)

# J3 SPI2 IMU #2 (JST-SH 6P): Mid X=50.1, Mid Y=22.5 -> X=+23.1, Y=+4.5
J3_Y = 4.5
J3_W = 9.8
J3_H = 4.6
J3_ZC = Z_PCB_TOP + 1.8             # 12.4 mm (Z = 10.1 .. 14.7 mm)

# J4 Analog Biosignal (JST-SH 3P): Mid X=50.1, Mid Y=12.0 -> X=+23.1, Y=-6.0
J4_Y = -6.0
J4_W = 7.0
J4_H = 4.6
J4_ZC = Z_PCB_TOP + 1.8

# Tactile buttons SW2 (BOOT0) & SW1 (RESET): Mid X=24.6 & 34.0, Mid Y=3.6 -> Y=-14.4
BTN_PTS = [(-2.4, -14.4), (7.0, -14.4)]
BTN_HOLE_D = 4.2

# Top-side LED lightpipe viewports: D2(-20.6,-9.6), D3(-15.4,+5.9), D4(-8.8,-4.4)
LED_PTS = [(-20.6, -9.6), (-15.4, 5.9), (-8.8, -4.4)]
LED_HOLE_D = 1.7                    # 1.7 mm optical lightpipe viewport (clean ligament to H1 cbore)

# ==============================================================================
# 1. BASE SHELL (Skin-side housing + strap loops + battery cradle + M3 bosses)
# ==============================================================================
with BuildPart() as base_bp:
    # Main outer hull up to split plane
    with BuildSketch(Plane.XY) as sk_outer:
        RectangleRounded(OUT_L, OUT_W, OUT_R)
    extrude(amount=Z_SPLIT)

    # Ergonomic dual knee-brace Velcro strap wings on +Y and -Y sides (flush Z=0..STRAP_H)
    for sign in (-1, 1):
        yc_wing = sign * (OUT_W / 2.0 + STRAP_PROTRUSION / 2.0 - 1.5)
        with BuildSketch(Plane.XY) as sk_wing:
            with Locations((0.0, yc_wing)):
                RectangleRounded(STRAP_SLOT_W + 8.0, STRAP_PROTRUSION + 3.0, 2.2)
        extrude(amount=STRAP_H)

    # Cut strap slots cleanly through the wings
    for sign in (-1, 1):
        yc_slot = sign * (OUT_W / 2.0 + STRAP_SLOT_T / 2.0)
        with BuildSketch(Plane.XY) as sk_slot:
            with Locations((0.0, yc_slot)):
                RectangleRounded(STRAP_SLOT_W, STRAP_SLOT_T, 1.0)
        extrude(amount=STRAP_H + 1.0, mode=Mode.SUBTRACT)

    # Hollow out main interior cavity from Z_FLOOR_TOP upwards
    with BuildSketch(Plane.XY.offset(Z_FLOOR_TOP)) as sk_cav:
        RectangleRounded(CAV_L, CAV_W, CAV_R)
    extrude(amount=Z_SPLIT - Z_FLOOR_TOP + 1.0, mode=Mode.SUBTRACT)

    # Add raised perimeter inner interlocking lip (1.20 mm thick, sits inside lid step)
    with BuildSketch(Plane.XY.offset(Z_SPLIT)) as sk_lip_out:
        RectangleRounded(CAV_L + 2 * LIP_W, CAV_W + 2 * LIP_W, CAV_R + LIP_W)
        RectangleRounded(CAV_L, CAV_W, CAV_R, mode=Mode.SUBTRACT)
    extrude(amount=LIP_H)

    # Add internal LiPo battery retaining cradle walls (open wire corridor toward J1 at -X/+Y)
    rib_h = 3.2
    rib_t = 1.5
    # Left/right battery stops
    for sx in (-1, 1):
        with BuildSketch(Plane.XY.offset(Z_FLOOR_TOP)) as sk_rx:
            with Locations((sx * (BATT_L / 2.0 + 0.4 + rib_t / 2.0), 0.0)):
                Rectangle(rib_t, 14.0)
        extrude(amount=rib_h)
    # Bottom (-Y) battery stop full; Top (+Y) battery stop offset +X to leave J1 wire corridor at X=-14
    with BuildSketch(Plane.XY.offset(Z_FLOOR_TOP)) as sk_ry_neg:
        with Locations((0.0, -(BATT_W / 2.0 + 0.4 + rib_t / 2.0))):
            Rectangle(18.0, rib_t)
    extrude(amount=rib_h)
    with BuildSketch(Plane.XY.offset(Z_FLOOR_TOP)) as sk_ry_pos:
        with Locations((5.0, +(BATT_W / 2.0 + 0.4 + rib_t / 2.0))):
            Rectangle(14.0, rib_t)
    extrude(amount=rib_h)

    # Add 4x M3 PCB seating bosses (Z_FLOOR_TOP -> Z_PCB_BOT)
    with BuildSketch(Plane.XY.offset(Z_FLOOR_TOP)) as sk_boss:
        with Locations(*MOUNT_PTS):
            Circle(BASE_BOSS_OD / 2.0)
    extrude(amount=Z_PCB_BOT - Z_FLOOR_TOP)

    # Cut M3x5 heat-set insert bores down from PCB seating face
    with BuildSketch(Plane.XY.offset(Z_PCB_BOT)) as sk_ins:
        with Locations(*MOUNT_PTS):
            Circle(INSERT_BORE_D / 2.0)
    extrude(amount=-INSERT_DEPTH, mode=Mode.SUBTRACT)

    # Cut lower half of side IO connector ports in Base (U-shaped, 0 bridges for FDM!)
    # Left wall (-X): J6 USB-C
    with BuildSketch(Plane.YZ.offset(-OUT_L / 2.0 - 1.0)) as sk_usbc:
        with Locations((USBC_Y, USBC_ZC)):
            RectangleRounded(USBC_W, USBC_H, 1.4)
    extrude(amount=WALL_T + LIP_W + 3.0, mode=Mode.SUBTRACT)

    # Right wall (+X): J3 SPI2 IMU #2 & J4 Analog AFE
    with BuildSketch(Plane.YZ.offset(OUT_L / 2.0 + 1.0)) as sk_right:
        with Locations((J3_Y, J3_ZC)):
            RectangleRounded(J3_W, J3_H, 0.8)
        with Locations((J4_Y, J4_ZC)):
            RectangleRounded(J4_W, J4_H, 0.8)
    extrude(amount=-(WALL_T + LIP_W + 3.0), mode=Mode.SUBTRACT)

    # 45-deg skin-contact bottom outer perimeter chamfer (excluding inner strap slot holes)
    bot_outer_edges = [
        e for e in base_bp.edges()
        if abs(e.bounding_box().min.Z) < 0.05 and abs(e.bounding_box().max.Z) < 0.05
        and not (
            abs(e.center().X) < (STRAP_SLOT_W / 2.0 + 0.5)
            and (OUT_W / 2.0 - 0.1) < abs(e.center().Y) < (OUT_W / 2.0 + STRAP_SLOT_T + 0.2)
        )
    ]
    if bot_outer_edges:
        chamfer(bot_outer_edges, length=0.8)

base_shell = base_bp.part
base_shell.label = "Base_Shell_With_Strap_Wings"
base_shell.color = Color(0.18, 0.22, 0.28, 1.0)

# ==============================================================================
# 2. TOP LID (Stepped mating lip + stepped M3 bosses + button/LED ports)
#    Designed 100% 45-deg support-free when printed upside-down (Z_LID_TOP on bed)
# ==============================================================================
with BuildPart() as lid_bp:
    # Outer lid shell from Z_SPLIT to Z_LID_TOP
    with BuildSketch(Plane.XY.offset(Z_SPLIT)) as sk_lid_out:
        RectangleRounded(OUT_L, OUT_W, OUT_R)
    extrude(amount=Z_LID_TOP - Z_SPLIT)

    # Hollow lid interior step (clears base interlocking lip cleanly; skirt = 1.25 mm)
    lid_lip_inner_l = CAV_L + 2 * (LIP_W + LIP_CLEAR)
    lid_lip_inner_w = CAV_W + 2 * (LIP_W + LIP_CLEAR)
    with BuildSketch(Plane.XY.offset(Z_SPLIT)) as sk_lid_step:
        RectangleRounded(lid_lip_inner_l, lid_lip_inner_w, CAV_R + LIP_W + LIP_CLEAR)
    extrude(amount=LIP_H + 0.2, mode=Mode.SUBTRACT)

    # Hollow upper lid interior up to Z_LID_INT
    with BuildSketch(Plane.XY.offset(Z_SPLIT + LIP_H + 0.2)) as sk_lid_cav:
        RectangleRounded(CAV_L, CAV_W, CAV_R)
    extrude(amount=Z_LID_INT - (Z_SPLIT + LIP_H + 0.2), mode=Mode.SUBTRACT)

    # Add 4x upper boss gussets (Ø 8.8 mm from Z_LID_BOSS_STEP=15.4 up to Z_LID_INT)
    # Gives 1.40 mm radial wall around Ø 6.0 mm counterbore & zero overhang when printed upside-down!
    with BuildSketch(Plane.XY.offset(Z_LID_INT)) as sk_lid_boss_up:
        with Locations(*MOUNT_PTS):
            Circle(LID_BOSS_UPPER_OD / 2.0)
    extrude(amount=-(Z_LID_INT - Z_LID_BOSS_STEP))

    # Add 4x lower PCB clamping columns (Ø 6.4 mm from Z_LID_BOSS_STEP down to Z_PCB_TOP)
    with BuildSketch(Plane.XY.offset(Z_LID_BOSS_STEP)) as sk_lid_boss_lo:
        with Locations(*MOUNT_PTS):
            Circle(LID_BOSS_LOWER_OD / 2.0)
    extrude(amount=-(Z_LID_BOSS_STEP - Z_PCB_TOP))

    # Cut 4x M3 clearance holes through lid + top counterbores for flush M3 SHCS
    with BuildSketch(Plane.XY.offset(Z_LID_TOP + 0.5)) as sk_m3_thru:
        with Locations(*MOUNT_PTS):
            Circle(M3_CLEAR_D / 2.0)
    extrude(amount=-(Z_LID_TOP - Z_PCB_TOP + 1.0), mode=Mode.SUBTRACT)

    with BuildSketch(Plane.XY.offset(Z_LID_TOP + 0.1)) as sk_m3_cbore:
        with Locations(*MOUNT_PTS):
            Circle(M3_CBORE_D / 2.0)
    extrude(amount=-(M3_CBORE_DEPTH + 0.1), mode=Mode.SUBTRACT)

    # Cut 2x tactile button access ports (SW2 BOOT0, SW1 RESET)
    with BuildSketch(Plane.XY.offset(Z_LID_TOP + 0.5)) as sk_btns:
        with Locations(*BTN_PTS):
            Circle(BTN_HOLE_D / 2.0)
    extrude(amount=-(ROOF_T + 1.0), mode=Mode.SUBTRACT)

    # Cut 3x LED lightpipe viewports (D2 PWR, D3 CHG, D4 STAT)
    with BuildSketch(Plane.XY.offset(Z_LID_TOP + 0.5)) as sk_leds:
        with Locations(*LED_PTS):
            Circle(LED_HOLE_D / 2.0)
    extrude(amount=-(ROOF_T + 1.0), mode=Mode.SUBTRACT)

    # Cut matching upper half of IO connector ports on Left (-X) and Right (+X) walls
    with BuildSketch(Plane.YZ.offset(-OUT_L / 2.0 - 1.0)) as sk_usbc_l:
        with Locations((USBC_Y, USBC_ZC)):
            RectangleRounded(USBC_W, USBC_H, 1.4)
    extrude(amount=WALL_T + LIP_W + 3.0, mode=Mode.SUBTRACT)

    with BuildSketch(Plane.YZ.offset(OUT_L / 2.0 + 1.0)) as sk_right_l:
        with Locations((J3_Y, J3_ZC)):
            RectangleRounded(J3_W, J3_H, 0.8)
        with Locations((J4_Y, J4_ZC)):
            RectangleRounded(J4_W, J4_H, 0.8)
    extrude(amount=-(WALL_T + LIP_W + 3.0), mode=Mode.SUBTRACT)

    # Clean 45-deg top perimeter chamfer on lid exterior (100% FDM bed-printable upside-down!)
    top_outer_edges = [
        e for e in lid_bp.edges()
        if abs(e.bounding_box().min.Z - Z_LID_TOP) < 0.05 and abs(e.bounding_box().max.Z - Z_LID_TOP) < 0.05
        and (abs(e.bounding_box().max.X) > 26 or abs(e.bounding_box().max.Y) > 19)
    ]
    if top_outer_edges:
        chamfer(top_outer_edges, length=1.2)

top_lid = lid_bp.part
top_lid.label = "Top_Lid_Clamping_Cover"
top_lid.color = Color(0.86, 0.89, 0.92, 1.0)

# ==============================================================================
# 3. REFERENCE PCB SOLID (Rev 2.0 exact 54x36x1.6 mm + real STEP height envelopes)
# ==============================================================================
with BuildPart() as pcb_bp:
    with BuildSketch(Plane.XY.offset(Z_PCB_BOT)) as sk_pcb:
        RectangleRounded(PCB_L, PCB_W, PCB_R)
        with Locations(*MOUNT_PTS):
            Circle(1.6, mode=Mode.SUBTRACT)   # exact Ø 3.2 mm M3 mounting holes
    extrude(amount=PCB_T)

    # U1 STM32G474 LQFP-48 at (+1.0, +1.5), 9x9x1.51 mm (per KiCad STEP)
    with BuildSketch(Plane.XY.offset(Z_PCB_TOP)) as sk_u1:
        with Locations((1.0, 1.5)):
            Rectangle(9.0, 9.0)
    extrude(amount=1.51)

    # U4 ICM-42688-P at (+12.6, -1.8), 3.0x2.5x0.9 mm
    with BuildSketch(Plane.XY.offset(Z_PCB_TOP)) as sk_u4:
        with Locations((12.6, -1.8)):
            Rectangle(3.0, 2.5)
    extrude(amount=0.9)

    # J6 USB-C shell at (-22.3, 0.0), 7.4x8.94x3.2 mm
    with BuildSketch(Plane.XY.offset(Z_PCB_TOP)) as sk_j6:
        with Locations((-23.3, USBC_Y)):
            Rectangle(7.4, 8.94)
    extrude(amount=3.2)

    # J3 JST-SH 6P & J4 JST-SH 3P envelopes
    with BuildSketch(Plane.XY.offset(Z_PCB_TOP)) as sk_jst:
        with Locations((23.1, J3_Y)):
            Rectangle(4.3, 8.0)
        with Locations((23.1, J4_Y)):
            Rectangle(4.3, 5.0)
    extrude(amount=2.9)

    # J1 JST-PH 2P Battery vertical jack + mated plug keepout at (-14.0, +12.2), 6.0x4.5x8.0 mm
    with BuildSketch(Plane.XY.offset(Z_PCB_TOP)) as sk_j1:
        with Locations((-14.0, 12.2)):
            Rectangle(6.0, 4.5)
    extrude(amount=8.0)

    # J2 (SWD 5P) & J5 (UART 4P) 2.54mm pin headers (exact KiCad STEP bounds: +8.54 mm top, -1.35 mm bottom)
    with BuildSketch(Plane.XY.offset(Z_PCB_TOP)) as sk_hdr_top:
        with Locations((-0.92, 15.4)):
            Rectangle(12.7, 2.54)
        with Locations((12.81, 15.4)):
            Rectangle(10.16, 2.54)
    extrude(amount=8.54)
    with BuildSketch(Plane.XY.offset(Z_PCB_BOT)) as sk_hdr_bot:
        with Locations((-0.92, 15.4)):
            Rectangle(12.7, 2.54)
        with Locations((12.81, 15.4)):
            Rectangle(10.16, 2.54)
    extrude(amount=-1.35)

pcb_ref = pcb_bp.part
pcb_ref.label = "Rev2_STM32G474_DualIMU_PCB"
pcb_ref.color = Color(0.08, 0.45, 0.22, 1.0)

# ==============================================================================
# 4. 1S 400mAh LiPo BATTERY POUCH CELL (35x25x5.0 mm seated in bottom cradle)
# ==============================================================================
with BuildPart() as batt_bp:
    with BuildSketch(Plane.XY.offset(Z_FLOOR_TOP)) as sk_batt:
        RectangleRounded(BATT_L, BATT_W, 1.5)
    extrude(amount=BATT_H)

battery_cell = batt_bp.part
battery_cell.label = "LiPo_502535_1S_400mAh"
battery_cell.color = Color(0.75, 0.77, 0.80, 1.0)

# ==============================================================================
# 5. 4x ISO 4762 M3x14 SOCKET HEAD CAP SCREWS (seated flush in lid counterbores)
# ==============================================================================
screws = []
Z_SCREW_SEAT = Z_LID_TOP - M3_CBORE_DEPTH   # 19.0 mm
for idx, (mx, my) in enumerate(MOUNT_PTS, 1):
    with BuildPart() as sc_bp:
        # Head (Ø 5.4 mm, height 2.8 mm, flush 0.2 mm below Z_LID_TOP = 22.0 mm)
        with BuildSketch(Plane.XY.offset(Z_SCREW_SEAT)) as sk_hd:
            with Locations((mx, my)):
                Circle(2.7)
        extrude(amount=2.8)
        # Hex socket recess (2.5 mm AF hex, 1.4 mm deep)
        with BuildSketch(Plane.XY.offset(Z_SCREW_SEAT + 2.8)) as sk_hx:
            with Locations((mx, my)):
                RegularPolygon(radius=1.44, side_count=6)
        extrude(amount=-1.4, mode=Mode.SUBTRACT)
        # M3x14 shank (Ø 2.95 mm, length 14.0 mm -> engages 4.0 mm into base M3x5 insert bore)
        with BuildSketch(Plane.XY.offset(Z_SCREW_SEAT)) as sk_sh:
            with Locations((mx, my)):
                Circle(1.475)
        extrude(amount=-14.0)
    sc = sc_bp.part
    sc.label = f"M3x14_SHCS_{idx}"
    sc.color = Color(0.32, 0.34, 0.38, 1.0)
    screws.append(sc)

# Assemble into colored Compound
result = Compound(
    label="Wearable_KneeBrace_DualIMU_Enclosure_Rev2",
    children=[base_shell, top_lid, pcb_ref, battery_cell] + screws,
)

# Export separate ready-to-print STLs & single-part STEPs (for per-part FDM DFM audit)
from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
from OCP.IFSelect import IFSelect_RetDone

out_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
os.makedirs(out_dir, exist_ok=True)
export_stl(base_shell, os.path.join(out_dir, "base_shell_3dprint.stl"))
export_stl(top_lid, os.path.join(out_dir, "top_lid_3dprint.stl"))

def _write_ocp_step(shape, dest_path):
    with tempfile.TemporaryDirectory(prefix="gemcad_step_") as tmpd:
        tmp_p = os.path.join(tmpd, "part.step")
        w = STEPControl_Writer()
        w.Transfer(shape.wrapped, STEPControl_AsIs)
        status = w.Write(tmp_p)
        if status != IFSelect_RetDone:
            raise RuntimeError(f"STEPControl_Writer failed for {dest_path}: {status}")
        shutil.copy2(tmp_p, dest_path)

_write_ocp_step(base_shell, os.path.join(out_dir, "base_shell.step"))
_write_ocp_step(top_lid, os.path.join(out_dir, "top_lid.step"))
print("BUILD123D_GEOMETRY_AND_PART_EXPORTS_OK")
