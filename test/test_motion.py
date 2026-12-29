"""Checks the planned motion without ROS or Gazebo: python3 -m pytest test"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kuka_pick_place import layout  # noqa: E402
from kuka_pick_place.motion import (ACCEL, HOME, Arm, carry_options, is_upright,  # noqa: E402
                                    plan_transfer, reach_above, upright_arc)

with open(os.path.join(ROOT, 'urdf', 'kr6_pick_place.urdf'), encoding='utf-8') as f:
    ARM = Arm(f.read())


def plan(pick=(0.5, 0.35, 0.025), yaw=0.0, place=(0.5, -0.35, 0.027)):
    return plan_transfer(ARM, HOME, pick, yaw, place, 0.15, 0.25, 0.10)


def test_forward_kinematics_against_kuka_dimensions():
    # Fully stretched: 25 + 455 + 420 + 80 mm, then 115 mm of gripper.
    assert np.allclose(ARM.fk(np.zeros(6))[:3, 3], [1.095, 0, 0.435], atol=1e-6)


@pytest.mark.parametrize('yaw', [0.0, 0.4, -0.7, 1.5])
def test_reaches_pick_and_place(yaw):
    steps = {label: path for label, kind, path in plan(yaw=yaw) if kind == 'arm'}
    for label, goal in (('descend', [0.5, 0.35, 0.025]),
                        ('lower block', [0.5, -0.35, 0.027])):
        pose = ARM.fk(steps[label][-1][1])
        assert np.allclose(pose[:3, 3], goal, atol=1e-4)
        assert np.allclose(pose[:3, 2], [0, 0, -1], atol=1e-3)


def test_limits_and_continuity():
    q = HOME
    for _, kind, path in plan():
        if kind != 'arm':
            continue
        t_old = 0.0
        for t, new, vel in path:
            assert np.all(new >= ARM.lower) and np.all(new <= ARM.upper)
            assert np.all(np.abs(vel) <= ARM.speed)
            assert np.all(np.abs(new - q) <= ARM.speed * (t - t_old))
            q, t_old = new, t
        assert np.allclose(vel, 0)


def test_unreachable_block_is_refused():
    with pytest.raises(ValueError):
        plan(pick=(1.5, 0.0, 0.025))


@pytest.mark.parametrize('bin_name', layout.BINS)
def test_carry_keeps_the_gripper_upright(bin_name):
    start = reach_above(ARM, (0.45, 0.30, 0.025), 0.5, 0.15)[1]
    goal = reach_above(ARM, (*layout.BINS[bin_name], 0.027), 0.0, 0.15, turns=(1, 3))[1]
    arcs = carry_options(ARM, start, goal, 0.25)
    assert arcs
    for arc in arcs:
        assert np.allclose(arc[-1][1], goal)
        for _, q, vel in arc:
            assert ARM.fk(q)[2, 2] < -0.9999
            assert np.all(np.abs(vel) <= 0.25 * ARM.speed * 1.01)


def test_carry_respects_acceleration_limits():
    start = reach_above(ARM, (0.45, 0.30, 0.025), 0.0, 0.15)[1]
    goal = reach_above(ARM, (0.54, -0.35, 0.027), 0.0, 0.15)[1]
    arc = upright_arc(ARM, start, HOME, goal, 0.25)
    t = np.array([p[0] for p in arc])
    accel = np.gradient(np.array([p[2] for p in arc]), t, axis=0)
    assert np.all(np.abs(accel) <= 0.125 * ACCEL * 1.1)


def test_carry_refuses_a_tilted_pose():
    tilted = HOME + np.array([0, 0, 0, 0, 0.3, 0])
    assert not is_upright(tilted)
    with pytest.raises(ValueError):
        upright_arc(ARM, tilted, HOME, HOME, 0.25)
