"""Kinematics and trajectory planning. Plain Python and numpy, no ROS needed."""
import math
import xml.etree.ElementTree as ET

import numpy as np

ARM = [f'joint_{i}' for i in range(1, 7)]
HOME = np.array([0.0, -math.pi / 2, math.pi / 2, 0.0, math.pi / 2, 0.0])
# Joint acceleration limits from kuka_agilus_support, rad/s^2.
ACCEL = np.array([21.67, 6.89, 31.42, 133.06, 135.56, 268.38])


def rpy(r, p, y):
    cr, sr, cp, sp = math.cos(r), math.sin(r), math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_rot(axis, angle):
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def rot_error(target, current):
    """Rotation vector, in the base frame, that turns current into target."""
    r = target @ current.T
    v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    s, c = np.linalg.norm(v), np.trace(r) - 1
    if s < 1e-9 and c < 0:              # half a turn: any axis will do to start
        return math.pi * np.array([0.0, 0.0, 1.0])
    return v * (math.atan2(s, c) / s if s > 1e-9 else 0.5)


def tool_down(yaw):
    """Gripper pointing straight down with the fingers closing along `yaw`."""
    return rpy(0, 0, yaw) @ np.diag([-1.0, 1.0, -1.0])


class Arm:
    """Serial chain read from the URDF, so geometry lives in one place."""

    def __init__(self, urdf, base='base_link', tip='tcp'):
        def vec(node, key, default='0 0 0'):
            text = node.get(key, default) if node is not None else default
            return np.array([float(v) for v in text.split()])

        root = ET.fromstring(urdf)
        by_child = {j.find('child').get('link'): j
                    for j in root.findall('joint') if j.find('child') is not None}
        self.chain, lower, upper, speed = [], [], [], []
        while tip != base:
            j = by_child[tip]
            origin = np.eye(4)
            origin[:3, :3] = rpy(*vec(j.find('origin'), 'rpy'))
            origin[:3, 3] = vec(j.find('origin'), 'xyz')
            axis = None
            if j.get('type') == 'revolute':
                axis = vec(j.find('axis'), 'xyz')
                lim = j.find('limit')
                lower.insert(0, float(lim.get('lower')))
                upper.insert(0, float(lim.get('upper')))
                speed.insert(0, float(lim.get('velocity')))
            self.chain.insert(0, (tip, origin, axis))
            tip = j.find('parent').get('link')
        self.lower, self.upper = np.array(lower), np.array(upper)
        self.speed = np.array(speed)

    def link_poses(self, q):
        """Pose of every link in the base frame, plus the joint axes."""
        t, poses, axes, i = np.eye(4), {}, [], 0
        for name, origin, axis in self.chain:
            t = t @ origin
            if axis is not None:
                axes.append((t[:3, :3] @ axis, t[:3, 3].copy()))
                turn = np.eye(4)
                turn[:3, :3] = axis_rot(axis, q[i])
                t, i = t @ turn, i + 1
            poses[name] = t
        return poses, axes

    def fk(self, q):
        return self.link_poses(q)[0][self.chain[-1][0]]

    def ik(self, pos, rot, seed):
        """Damped least squares IK. Returns the solution nearest the seed."""
        q = np.array(seed, dtype=float)
        for _ in range(300):
            poses, axes = self.link_poses(q)
            t = poses[self.chain[-1][0]]
            err = np.concatenate([pos - t[:3, 3], rot_error(rot, t[:3, :3])])
            if np.linalg.norm(err[:3]) < 1e-5 and np.linalg.norm(err[3:]) < 1e-4:
                return q
            jac = np.array([np.concatenate([np.cross(a, t[:3, 3] - p), a])
                            for a, p in axes]).T
            step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-5 * np.eye(6), err)
            step *= min(1.0, 0.3 / max(np.abs(step).max(), 1e-9))
            q = np.clip(q + step, self.lower, self.upper)
        raise ValueError(f'position {np.round(pos, 3).tolist()} is out of reach')


def ease(n):
    """Quintic 0 -> 1 profile that starts and ends at rest, without the 0."""
    u = np.linspace(0, 1, n + 1)[1:]
    return u, u**3 * (10 - 15 * u + 6 * u**2), 30 * u**2 * (1 - u)**2


def joint_move(arm, start, goal, speed):
    """Joint-space move. Returns [(time, positions, velocities), ...]."""
    start, delta = np.asarray(start), np.asarray(goal) - np.asarray(start)
    # A quintic peaks at 1.875 times its average speed.
    duration = max(0.5, 1.875 * np.max(np.abs(delta) / (speed * arm.speed)))
    u, s, ds = ease(max(10, int(duration / 0.05)))
    return [(duration * a, start + delta * b, delta * c / duration)
            for a, b, c in zip(u, s, ds)]


def linear_move(arm, start, pos, rot, linear_speed):
    """Straight-line move of the tool, solving IK along the way."""
    begin = arm.fk(start)[:3, 3]
    duration = max(0.5, 1.875 * np.linalg.norm(pos - begin) / linear_speed)
    u, s, _ = ease(max(10, int(duration / 0.05)))
    qs = [np.asarray(start, dtype=float)]
    for k in s:
        qs.append(arm.ik(begin + k * (pos - begin), rot, qs[-1]))
    qs, dt = np.array(qs), duration * u[0]
    vel = np.zeros_like(qs)
    vel[1:-1] = (qs[2:] - qs[:-2]) / (2 * dt)
    if np.any(np.abs(vel) > arm.speed):
        raise ValueError('straight-line move is too fast for the joints')
    return [(duration * a, q, v) for a, q, v in zip(u, qs[1:], vel[1:])]


def plan_transfer(arm, start, pick, pick_yaw, place, height, speed, linear_speed):
    """Plan one pick and place.

    Returns a list of steps: (label, 'arm', trajectory) or
    (label, 'open' | 'close', None).
    """
    pick, place = np.asarray(pick, float), np.asarray(place, float)
    up = np.array([0, 0, height])

    def seed(p):
        q = HOME.copy()
        q[0] = -math.atan2(p[1], p[0])
        return q

    # A square block can be gripped at four angles: take the least joint travel.
    best = None
    for turn in range(4):
        rot = tool_down(pick_yaw + turn * math.pi / 2)
        try:
            above_pick = arm.ik(pick + up, rot, seed(pick))
        except ValueError:
            continue
        cost = np.abs(above_pick - HOME).sum()
        if best is None or cost < best[0]:
            best = (cost, rot, above_pick)
    if best is None:
        raise ValueError(f'block at {np.round(pick, 3).tolist()} is out of reach')
    _, pick_rot, above_pick = best

    # The block is set down square to the table, using the shorter wrist path.
    options = []
    for turn in range(4):
        rot = tool_down(turn * math.pi / 2)
        try:
            options.append((arm.ik(place + up, rot, seed(place)), rot))
        except ValueError:
            continue
    if not options:
        raise ValueError(f'target {np.round(place, 3).tolist()} is out of reach')
    above_place, place_rot = min(
        options, key=lambda o: np.abs(o[0] - above_pick).sum())

    to_pick = joint_move(arm, start, above_pick, speed)
    down = linear_move(arm, above_pick, pick, pick_rot, linear_speed)
    lift = linear_move(arm, down[-1][1], pick + up, pick_rot, linear_speed)
    across = joint_move(arm, lift[-1][1], above_place, speed)
    lower = linear_move(arm, above_place, place, place_rot, linear_speed)
    retreat = linear_move(arm, lower[-1][1], place + up, place_rot, linear_speed)
    home = joint_move(arm, retreat[-1][1], HOME, speed)
    return [('open gripper', 'open', None),
            ('move above block', 'arm', to_pick),
            ('descend', 'arm', down),
            ('grip block', 'close', None),
            ('lift', 'arm', lift),
            ('carry across table', 'arm', across),
            ('lower block', 'arm', lower),
            ('release block', 'open', None),
            ('retreat', 'arm', retreat),
            ('return home', 'arm', home)]


def reach_above(arm, pos, yaw, height, turns=(0, 1, 2, 3), near=None):
    """Pose above a block with the least joint travel from `near`.

    Returns (tool rotation, joint angles). `turns` lists the quarter turns of
    the gripper that are allowed.
    """
    pos = np.asarray(pos, float)
    near = HOME if near is None else near
    seed = HOME.copy()
    seed[0] = -math.atan2(pos[1], pos[0])
    options = []
    for turn in turns:
        rot = tool_down(yaw + turn * math.pi / 2)
        try:
            q = arm.ik(pos + [0, 0, height], rot, seed)
        except ValueError:
            continue
        options.append((np.abs(q - near).sum(), rot, q))
    if not options:
        raise ValueError(f'position {np.round(pos, 3).tolist()} is out of reach')
    _, rot, q = min(options, key=lambda o: o[0])
    return rot, q


def is_upright(q, tolerance=0.02):
    """True if the gripper points straight down.

    With joint 4 at zero, joints 2, 3 and 5 all turn about parallel axes, so
    their sum alone sets the tilt.
    """
    return abs(q[3]) < tolerance and abs(q[1] + q[2] + q[4] - math.pi / 2) < tolerance


def upright_arc(arm, start, via, goal, speed):
    """One smooth curve from start through via to goal, gripper pointing down.

    A block slips when the gripper tilts while carrying it. The upright
    condition is linear in the joint angles, so any weighted average of upright
    poses (weights adding up to 1) is upright too. A Bezier curve is exactly
    that. Returns [(time, positions, velocities), ...].
    """
    start, via, goal = (np.asarray(q, float) for q in (start, via, goal))
    if not all(is_upright(q) for q in (start, via, goal)):
        raise ValueError('the gripper must point down at each end of a carry')
    control = 2 * via - (start + goal) / 2
    u, s, ds = ease(100)
    s, ds = s[:, None], ds[:, None]
    path = (1 - s)**2 * start + 2 * s * (1 - s) * control + s**2 * goal
    slope = (2 * (1 - s) * (control - start) + 2 * s * (goal - control)) * ds
    curve = np.gradient(slope, u, axis=0)
    # Stretch the time until both speed and acceleration are within limits.
    duration = max(0.5, np.max(np.abs(slope) / (speed * arm.speed)),
                   math.sqrt(np.max(np.abs(curve) / (0.5 * speed * ACCEL))))
    slope[-1] = 0.0
    return [(duration * a, q, v / duration) for a, q, v in zip(u, path, slope)]


def carry_options(arm, start, goal, speed):
    """Upright arcs over the middle of the table, quickest first."""
    vias = [HOME]
    for x in (0.35, 0.45, 0.55):
        for z in (0.40, 0.46, 0.52):
            try:
                q = arm.ik(np.array([x, 0.0, z]), tool_down(0.0), HOME)
            except ValueError:
                continue
            q[5] = (start[5] + goal[5]) / 2      # turn the wrist evenly
            vias.append(q)
    arcs = []
    for via in vias:
        arc = upright_arc(arm, start, via, goal, speed)
        q = np.array([p[1] for p in arc])
        if np.all(q >= arm.lower) and np.all(q <= arm.upper):
            arcs.append(arc)
    return sorted(arcs, key=lambda arc: arc[-1][0])
