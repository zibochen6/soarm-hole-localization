"""Produce the dimensioned drawing directly from the fixed stand solid."""
from cad.eng_drawing import Sheet, eng_drawing
from stand import (
    CAM_LENGTH, CAM_WIDTH, FOOT_X, FRONT_TO_HOLE, HOLE_Z, SEAT, SHOE_OFFSET,
    SLOT_WIDTH, TAB_THICK, TRAY_X, fixed_camera_stand,
)


@eng_drawing(out="stand-drawing.pdf")
def stand_drawing():
    x = CAM_LENGTH / 2 - FRONT_TO_HOLE
    y = -CAM_WIDTH / 2 - SHOE_OFFSET - TAB_THICK
    sheet = Sheet("A3", scale=0.5, title="FIXED CAMERA STAND", part_number="SOARM-CS-01",
                  revision="A", notes=[
                      "Camera rests on the horizontal seat.",
                      f"Nominal screw axis {HOLE_Z:g} mm above seat.",
                      f"1/4 in screw clearance: {SLOT_WIDTH:g} mm slot.",
                      f"Mounting ear thickness: {TAB_THICK:g} mm.",
                      "Slide camera on open seat to align shoe.",
                  ])
    part = fixed_camera_stand().shape
    top = sheet.view(part, "top", at=(120, 220), hidden=False)
    front = sheet.view(part, "front", at=(120, 114), hidden=False)
    right = sheet.view(part, "right", at=(276, 114), hidden=False)
    sheet.view(part, "iso", at=(276, 222), scale=0.4, label="ISOMETRIC 1:2.5", hidden=False)
    top.overall()
    front.dim((-FOOT_X / 2, 0, 0), (-TRAY_X / 2, -4, SEAT), orientation="v")
    front.dim((x + SLOT_WIDTH / 2, y, SEAT + HOLE_Z),
              (TRAY_X / 2, -4, SEAT), orientation="v", offset=16)
    right.overall()
    return sheet


if __name__ == "__main__":
    stand_drawing()
