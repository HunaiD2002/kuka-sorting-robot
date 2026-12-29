"""Checks block detection on synthetic camera images."""
import math
import os
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kuka_pick_place import layout, vision  # noqa: E402

RGB = {'red': (217, 20, 20), 'green': (26, 153, 46), 'blue': (20, 56, 217)}


def render(poses, light=1.0):
    """Draw cubes on a wooden table with the camera's perspective."""
    img = np.full((*layout.IMAGE[::-1], 3), (184, 135, 87), np.uint8)
    img = (img * light).astype(np.uint8)
    h = layout.BLOCK / 2
    for color, (x, y, yaw) in poses.items():
        c, s = math.cos(yaw), math.sin(yaw)
        ring = [(x + c * a - s * b, y + s * a + c * b)
                for a, b in ((-h, -h), (h, -h), (h, h), (-h, h))]
        low = [vision.world_to_pixel(*p, 0.0) for p in ring]
        top = [vision.world_to_pixel(*p, layout.BLOCK) for p in ring]
        shade = np.array(RGB[color]) * light
        hull = cv2.convexHull(np.array(low + top, np.float32))
        cv2.fillPoly(img, [np.round(hull).astype(np.int32)], (shade * 0.6).tolist())
        cv2.fillPoly(img, [np.round(top).astype(np.int32)], shade.tolist())
    return img


def test_pixel_mapping_round_trip():
    u, v = vision.world_to_pixel(0.42, 0.2, 0.03)
    assert np.allclose(vision.pixel_to_world(u, v, 0.03), (0.42, 0.2))


def test_finds_every_block_accurately():
    rng = random.Random(3)
    for trial in range(200):
        poses = layout.random_layout(rng)
        found = {d.color: d for d in vision.find_blocks(
            render(poses, rng.uniform(0.5, 1.0)))}
        assert set(found) == set(layout.COLORS), trial
        for color, (x, y, yaw) in poses.items():
            d = found[color]
            assert math.hypot(d.x - x, d.y - y) < 0.004
            turn = (d.yaw - yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
            assert abs(turn) < math.radians(6)


def test_ignores_empty_table_and_wrong_sizes():
    assert vision.find_blocks(render({})) == []
    img = render({})
    cv2.circle(img, (320, 240), 6, RGB['red'], -1)
    cv2.rectangle(img, (200, 150), (420, 330), RGB['blue'], -1)
    assert vision.find_blocks(img) == []
