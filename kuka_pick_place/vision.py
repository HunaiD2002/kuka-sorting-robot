"""Find coloured blocks in the camera image with OpenCV. No ROS needed."""
import math
from dataclasses import dataclass

import cv2
import numpy as np

from kuka_pick_place import layout

# OpenCV hue runs 0-179. Red sits at both ends of the scale.
HUES = {'red': ((0, 7), (172, 179)), 'green': ((42, 85),), 'blue': ((95, 130),)}
MIN_SATURATION, MIN_VALUE = 130, 40


@dataclass
class Detection:
    color: str
    x: float          # block centre in the robot base frame
    y: float
    yaw: float        # radians, -45 to 45 degrees (a square repeats every 90)
    corners: np.ndarray


def focal_length():
    return layout.IMAGE[0] / 2 / math.tan(layout.CAMERA_HFOV / 2)


def world_to_pixel(x, y, z):
    """Image right is -y and image up is +x for this camera."""
    cx, cy, cz = layout.CAMERA
    scale = focal_length() / (cz - z)
    return (layout.IMAGE[0] / 2 - (y - cy) * scale,
            layout.IMAGE[1] / 2 - (x - cx) * scale)


def pixel_to_world(u, v, z):
    """Where the ray through a pixel meets the horizontal plane at height z."""
    cx, cy, cz = layout.CAMERA
    scale = (cz - z) / focal_length()
    return (cx - (v - layout.IMAGE[1] / 2) * scale,
            cy - (u - layout.IMAGE[0] / 2) * scale)


def find_blocks(rgb):
    """Return one Detection per block lying in the pick area."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    side = layout.BLOCK * focal_length() / (layout.CAMERA[2] - layout.BLOCK)
    found = []
    for color, ranges in HUES.items():
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for low, high in ranges:
            mask |= cv2.inRange(hsv, (low, MIN_SATURATION, MIN_VALUE),
                                (high, 255, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            (u, v), (w, h), angle = cv2.minAreaRect(contour)
            if not (0.7 * side < min(w, h) and max(w, h) < 1.6 * side):
                continue                       # wrong size to be a block
            # Away from the image centre one side of the block shows as well as
            # the top, so the outline is centred on the block's mid-height.
            x, y = pixel_to_world(u, v, layout.BLOCK / 2)
            if not (layout.PICK_X[0] - 0.05 < x < layout.PICK_X[1] + 0.05
                    and layout.PICK_Y[0] - 0.05 < y < layout.PICK_Y[1] + 0.05):
                continue
            # Image rotation runs opposite to rotation seen from above.
            yaw = (math.radians(-angle) + math.pi / 4) % (math.pi / 2) - math.pi / 4
            found.append(Detection(color, x, y, yaw,
                                   cv2.boxPoints(((u, v), (w, h), angle))))
    return found


def annotate(rgb, detections):
    """Draw the detections on a copy of the image."""
    out = rgb.copy()
    for d in detections:
        cv2.polylines(out, [d.corners.astype(np.int32)], True, (255, 255, 0), 2)
        u, v = d.corners.min(axis=0)
        cv2.putText(out, f'{d.color} x={d.x:.3f} y={d.y:.3f}',
                    (max(5, int(u) - 40), max(15, int(v) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
    return out
