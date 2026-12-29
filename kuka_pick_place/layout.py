"""Where everything is. Metres, robot base frame: x forward, y left, z up.

z = 0 is the table top. tools/make_world.py builds the Gazebo world from this
file, so the robot code and the simulation always agree.
"""
import math
import random

BASE_HEIGHT = 0.75                 # robot base above the floor
BLOCK = 0.05                       # block edge length
COLORS = ('red', 'green', 'blue')

# Blocks are scattered in this area, in view of the camera.
PICK_X = (0.38, 0.62)
PICK_Y = (0.16, 0.42)
MIN_SPACING = 0.12                 # room for the fingers between blocks
START = {'red': (0.42, 0.20), 'green': (0.58, 0.28), 'blue': (0.42, 0.38)}

# Three bins on the other side of the table, named by distance from the robot.
BINS = {'near': (0.36, -0.35), 'middle': (0.54, -0.35), 'far': (0.72, -0.35)}
BIN_COLOR = {'near': 'red', 'middle': 'green', 'far': 'blue'}
SORT = {color: name for name, color in BIN_COLOR.items()}
BIN_INNER = (0.16, 0.20)
BIN_WALL = 0.006
BIN_HEIGHT = 0.03
SLOTS = (0.0, 0.065, -0.065)       # y offsets, so a bin holds three blocks

# Camera looking straight down.
CAMERA = (0.50, 0.29, 1.10)
CAMERA_HFOV = 0.72
IMAGE = (640, 480)

# Obstacle between the two sides, present only when MoveIt is used.
WALL_SIZE = (0.30, 0.02, 0.30)
WALL_XY = (0.55, 0.0)


def random_layout(rng=random):
    """Random, non-touching block poses inside the pick area."""
    while True:
        poses = {c: (rng.uniform(*PICK_X), rng.uniform(*PICK_Y),
                     rng.uniform(-math.pi / 4, math.pi / 4)) for c in COLORS}
        p = list(poses.values())
        if all(math.hypot(a[0] - b[0], a[1] - b[1]) >= MIN_SPACING
               for i, a in enumerate(p) for b in p[:i]):
            return poses
