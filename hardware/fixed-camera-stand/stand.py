"""Fixed SOARM inspection camera riser. Millimetres; +X toward lens, -Y toward side shoe.

Build with the Jetson project's .tools/text-to-cad/bin/cad run <this file>.
Check: cad model dfm MODEL_ID --process printing --technology fdm --material petg
       --build-volume 180x180x180 --nozzle 0.4 --layer-height 0.2
"""
from math import hypot

import build123d as bd
from cad import model

SEAT = model.param("seat_height", 120.0, min=105, max=135, unit="mm")
HOLE_Z = model.param("hole_above_seat", 30.0, min=15, max=35, unit="mm")
# Nominal layout only. The open tray lets the camera slide in both directions.
SHOE_OFFSET = model.param("shoe_projection", 7.0, min=4, max=9, unit="mm")
FRONT_TO_HOLE = model.param("front_to_hole", 21.0, min=12, max=32, unit="mm")
CAM_LENGTH, CAM_WIDTH = 71.0, 60.0
FOOT_X, FOOT_Y = 120.0, 110.0
TRAY_X, TRAY_Y = 78.0, 80.0
TAB_WIDTH, TAB_THICK = 15.0, 4.5
SLOT_WIDTH, SLOT_TRAVEL = 6.8, 3.0


def section(z, length, width, radius, y=0.0):
    return bd.Pos(0, y, z) * bd.RectangleRounded(length, width, radius)


@model
def fixed_camera_stand():
    # Short ruled bands approximate the eased flares without spline overshoot.
    foot = bd.loft([
        section(0, FOOT_X, FOOT_Y, 9),
        section(4.5, FOOT_X, FOOT_Y, 9),
        section(6, FOOT_X - 3, FOOT_Y - 3, 8),
    ], ruled=True)
    sections = [
        section(6, 107, 97, 11),
        section(9, 96, 87, 11),
        section(14, 84, 75, 10),
        section(21, 74, 65, 9),
        section(30, 66, 57, 8),
        section(42, 62, 53, 8),
        section(SEAT - 47, 62, 53, 8),
        section(SEAT - 35, 63, 54, 8, -0.3),
        section(SEAT - 26, 65, 58, 8, -1),
        section(SEAT - 19, 69, 65, 7, -2),
        section(SEAT - 4, TRAY_X, TRAY_Y, 6, -4),
        section(SEAT, TRAY_X, TRAY_Y, 6, -4),
    ]
    stand = foot + bd.loft(sections, ruled=True)
    x = CAM_LENGTH / 2 - FRONT_TO_HOLE
    inner_y = -(CAM_WIDTH / 2 + SHOE_OFFSET)
    # Slot clearance is for fitting a 1/4 inch screw, not an angle joint.
    cap_center = HOLE_Z + SLOT_TRAVEL / 2
    tab_profile = (
        bd.Pos(0, (cap_center - 1) / 2) * bd.Rectangle(TAB_WIDTH, cap_center + 1)
        + bd.Pos(0, cap_center) * bd.Circle(TAB_WIDTH / 2)
    )
    tab = bd.Pos(x, inner_y, SEAT) * bd.extrude(bd.Plane.XZ * tab_profile, amount=TAB_THICK)
    slot = bd.SlotCenterToCenter(SLOT_TRAVEL, SLOT_WIDTH, rotation=90)
    # A steep peaked roof above the round clearance avoids a sagging bore crown.
    slope = 1.35
    radius = SLOT_WIDTH / 2
    contact_x = radius * slope / hypot(1, slope)
    contact_z = radius / hypot(1, slope)
    roof = bd.Pos(0, SLOT_TRAVEL / 2) * bd.Polygon(
        (-contact_x, contact_z), (contact_x, contact_z),
        (0, radius * hypot(1, slope)), align=None
    )
    slot = slot + roof
    cutter = bd.Pos(x, inner_y + 1, SEAT + HOLE_Z) * bd.extrude(
        bd.Plane.XZ * slot, amount=TAB_THICK + 2
    )
    stand = (stand + tab - cutter).clean()
    assert stand.is_valid and len(stand.solids()) == 1
    assert abs(stand.bounding_box().max.Z - (SEAT + cap_center + TAB_WIDTH / 2)) < 0.001
    # Check nominal bearing face height and that the slot goes through the ear.
    assert stand.is_inside((0, 0, SEAT - 0.01))
    assert not stand.is_inside((0, 0, SEAT + 0.01))
    for y in (inner_y - 0.1, inner_y - TAB_THICK / 2, inner_y - TAB_THICK + 0.1):
        assert not stand.is_inside((x, y, SEAT + HOLE_Z))
        assert stand.is_inside((x + SLOT_WIDTH / 2 + 0.2, y, SEAT + HOLE_Z))
    stand.label = "Fixed camera stand"
    stand.color = "#b4bfca"
    return stand


if __name__ == "__main__":
    fixed_camera_stand()
