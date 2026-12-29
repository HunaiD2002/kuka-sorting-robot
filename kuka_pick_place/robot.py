"""The sorting robot: camera, arm, gripper and measurements in one ROS node."""
import math
import os
import time

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import PoseStamped
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from ros_gz_interfaces.srv import SetEntityPose
from sensor_msgs.msg import Image, JointState
from trajectory_msgs.msg import JointTrajectoryPoint

from kuka_pick_place import layout, vision
from kuka_pick_place.motion import (ARM, HOME, Arm, carry_options, joint_move,
                                    linear_move, reach_above)

FINGERS = ['left_finger_joint', 'right_finger_joint']
OPEN = 0.04            # finger pad distance from the gripper centre
SQUEEZE = 0.0015       # how far past the block surface each finger is commanded
HEIGHT = 0.15          # clearance above a block before going straight down
HALF = layout.BLOCK / 2


class Robot(Node):

    def __init__(self, name='sorter'):
        super().__init__(name, parameter_overrides=[
            Parameter('use_sim_time', value=True)])
        self.speed = self.declare_parameter('speed', 0.25).value
        self.linear_speed = self.declare_parameter('linear_speed', 0.10).value
        urdf = os.path.join(get_package_share_directory('kuka_pick_place'),
                            'urdf', 'kr6_pick_place.urdf')
        with open(urdf, encoding='utf-8') as f:
            self.arm = Arm(f.read())

        self.joints = self.fingers = self.image = None
        self.wall = False
        self.truth = {}        # real block poses, for measuring only
        self.planner = None
        self.planning_time = 0.0
        self.last_slip = math.nan
        self.create_subscription(JointState, '/joint_states', self.on_joints, 10)
        self.create_subscription(Image, '/camera/image', self.on_image, 1)
        self.create_subscription(PoseStamped, '/wall/pose', self.on_wall, 1)
        for color in layout.COLORS:
            self.create_subscription(
                PoseStamped, f'/block_{color}/pose',
                lambda msg, c=color: self.on_truth(c, msg), 1)
        self.annotated = self.create_publisher(Image, '/camera/detections', 1)
        self.teleport = self.create_client(
            SetEntityPose, '/world/sorting/set_pose')
        self.arm_client = ActionClient(
            self, FollowJointTrajectory, '/arm_controller/follow_joint_trajectory')
        self.grip_client = ActionClient(
            self, FollowJointTrajectory, '/gripper_controller/follow_joint_trajectory')

    # ---- feedback -------------------------------------------------------
    def on_joints(self, msg):
        values = dict(zip(msg.name, msg.position))
        if all(j in values for j in ARM + FINGERS):
            self.joints = np.array([values[j] for j in ARM])
            self.fingers = [values[j] for j in FINGERS]

    def on_image(self, msg):
        self.image = msg

    def on_wall(self, _):
        self.wall = True

    def on_truth(self, color, msg):
        p, o = msg.pose.position, msg.pose.orientation
        yaw = math.atan2(2 * (o.w * o.z + o.x * o.y),
                         1 - 2 * (o.y * o.y + o.z * o.z))
        self.truth[color] = np.array([p.x, p.y, p.z - layout.BASE_HEIGHT, yaw])

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def wait(self, seconds, until=lambda: False):
        """Process messages for some simulated time, or until a condition."""
        end = self.now() + seconds
        while rclpy.ok() and self.now() < end:
            rclpy.spin_once(self, timeout_sec=0.1)
            if until():
                return True
        return until()

    def catch_up(self):
        """Process what arrived while the program was waiting for typing.

        Otherwise the simulated clock and sensor data are out of date.
        """
        end = time.monotonic() + 0.5
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.1)

    # ---- start-up -------------------------------------------------------
    def connect(self):
        self.get_logger().info('Waiting for the robot')
        for client in (self.arm_client, self.grip_client):
            if not client.wait_for_server(timeout_sec=60.0):
                raise RuntimeError('the controllers are not running. '
                                   'Start sorting.launch.py first')
        while rclpy.ok() and (self.joints is None or self.now() == 0):
            rclpy.spin_once(self, timeout_sec=0.5)
        if not self.wait(15.0, lambda: self.image is not None):
            raise RuntimeError('no camera image from Gazebo')
        self.wait(1.0)                       # time to notice the wall
        try:
            from kuka_pick_place.moveit_client import MoveItPlanner
            planner = MoveItPlanner(self, self.speed)
            if planner.available(60.0 if self.wall else 2.0):
                planner.add_obstacles(self.wall)
                self.planner = planner
        except ImportError:
            pass                             # MoveIt is not installed
        if self.wall and self.planner is None:
            raise RuntimeError('there is a wall in the way and MoveIt is not running')
        self.get_logger().info(
            'Planning with ' + ('MoveIt 2' if self.planner else 'the built-in planner'))

    # ---- motion ---------------------------------------------------------
    def send(self, client, joints, points):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = joints
        for t, q, v in points:
            goal.trajectory.points.append(JointTrajectoryPoint(
                positions=[float(x) for x in q],
                velocities=[float(x) for x in v],
                time_from_start=Duration(sec=int(t), nanosec=int((t % 1) * 1e9))))
        accepted = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, accepted)
        handle = accepted.result()
        if handle is None or not handle.accepted:
            raise RuntimeError('the controller rejected the trajectory')
        done = handle.get_result_async()
        rclpy.spin_until_future_complete(self, done)
        result = done.result().result
        if result.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
            raise RuntimeError(f'motion failed: {result.error_string}')
        self.wait(0.1)                       # refresh the joint positions

    def go_to(self, goal):
        """Free move. MoveIt avoids obstacles; the built-in planner does not."""
        if np.max(np.abs(np.asarray(goal) - self.joints)) < 0.002:
            return
        if self.planner:
            points = self.planner.plan(goal)
            self.planning_time += self.planner.last_planning_time
        else:
            points = joint_move(self.arm, self.joints, goal, self.speed)
        self.send(self.arm_client, ARM, points)

    def carry_to(self, goal):
        """Move a held block with the gripper upright, so that it cannot slip.

        MoveIt checks each candidate path against the wall and everything else.
        """
        begin = time.monotonic()
        for points in carry_options(self.arm, self.joints, goal, self.speed):
            if self.planner is None or self.planner.collision_free(points):
                self.planning_time += time.monotonic() - begin
                self.send(self.arm_client, ARM, points)
                return
        raise RuntimeError('no collision-free way to carry the block upright')

    def slip(self, color):
        """Millimetres between the block and gripper centres. For measuring."""
        self.wait(0.1)
        if color not in self.truth:
            return math.nan
        tcp = self.arm.fk(self.joints)[:3, 3]
        return 1000 * float(np.linalg.norm(self.truth[color][:3] - tcp))

    def straight(self, pos, rot):
        self.send(self.arm_client, ARM, linear_move(
            self.arm, self.joints, np.asarray(pos, float), rot, self.linear_speed))

    def gripper(self, position):
        self.send(self.grip_client, FINGERS, [(0.8, [position] * 2, [0.0] * 2)])
        self.wait(0.4)

    def holding(self):
        """A block keeps the fingers from closing all the way."""
        return sum(self.fingers) > layout.BLOCK - SQUEEZE

    def home(self):
        self.go_to(HOME)

    def recover(self):
        """Let go of anything held and return home after a failed attempt."""
        self.gripper(OPEN)
        if self.planner:
            self.planner.release_block()
        # Rise clear of the blocks first if the gripper is low.
        pose = self.arm.fk(self.joints)
        if pose[2, 3] < HEIGHT:
            up = pose[:3, 3].copy()
            up[2] = HALF + HEIGHT
            self.straight(up, pose[:3, :3])
        self.home()

    # ---- skills ---------------------------------------------------------
    def look(self):
        """Take a new picture and return the blocks in it."""
        start = self.now()

        def fresh():
            s = self.image.header.stamp
            return s.sec + s.nanosec * 1e-9 > start
        if not self.wait(3.0, fresh):
            raise RuntimeError('the camera stopped sending images')
        msg = self.image
        if msg.encoding != 'rgb8':
            raise RuntimeError(f'unexpected image format {msg.encoding}')
        rgb = np.frombuffer(msg.data, np.uint8).reshape(
            msg.height, msg.step)[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
        found = vision.find_blocks(rgb)
        self.annotated.publish(Image(
            header=msg.header, height=msg.height, width=msg.width, encoding='rgb8',
            step=msg.width * 3, data=vision.annotate(rgb, found).tobytes()))
        return found

    def find(self, color):
        matches = [d for d in self.look() if d.color == color]
        if not matches:
            raise RuntimeError(f'the camera sees no {color} block on the table')
        return matches[0]

    def pick(self, block):
        pos = np.array([block.x, block.y, HALF])
        rot, above = reach_above(self.arm, pos, block.yaw, HEIGHT, near=self.joints)
        self.gripper(OPEN)
        self.go_to(above)
        self.straight(pos, rot)
        self.gripper(HALF - SQUEEZE)
        self.straight(pos + [0, 0, HEIGHT], rot)
        if not self.holding():
            raise RuntimeError(f'missed the {block.color} block')
        if self.planner:
            self.planner.attach_block()

    def place(self, bin_name, color):
        x, y = self.free_slot(bin_name, color)
        pos = np.array([x, y, HALF + 0.002])
        # Fingers open along x here, clear of blocks already in the bin.
        rot, above = reach_above(self.arm, pos, 0.0, HEIGHT, turns=(1, 3),
                                 near=self.joints)
        self.carry_to(above)
        self.last_slip = self.slip(color)
        if not self.holding():
            gap, p = 1000 * sum(self.fingers), self.truth.get(color)
            where = '' if p is None else (
                f', block now at x={p[0]:.2f} y={p[1]:.2f} z={p[2]:.2f}')
            raise RuntimeError(f'dropped the {color} block on the way '
                               f'(finger gap {gap:.1f} mm{where})')
        self.straight(pos, rot)
        self.gripper(OPEN)
        if self.planner:
            self.planner.release_block()
        self.straight(pos + [0, 0, HEIGHT], rot)
        return x, y

    def free_slot(self, bin_name, moving):
        """First empty place in a bin. The camera does not cover the bins, so
        this uses the block positions reported by Gazebo."""
        x, y = layout.BINS[bin_name]
        others = [p for c, p in self.truth.items() if c != moving]
        for offset in layout.SLOTS:
            if all(math.hypot(p[0] - x, p[1] - y - offset) > 0.055 for p in others):
                return x, y + offset
        raise RuntimeError(f'the {bin_name} bin has no free place')

    def move_block(self, color, bin_name):
        """Find a block, move it and measure how well that went."""
        self.planning_time = 0.0
        start = self.now()
        block = self.find(color)
        real = self.truth.get(color)
        real = None if real is None else real.copy()
        self.get_logger().info(f'{color} block seen at x={block.x:.3f} y={block.y:.3f}')
        self.pick(block)
        x, y = self.place(bin_name, color)
        result = {'cycle_s': self.now() - start, 'planning_s': self.planning_time}
        self.wait(0.5)
        if real is not None:
            end = self.truth[color]
            result['vision_mm'] = 1000 * math.hypot(block.x - real[0], block.y - real[1])
            result['slip_mm'] = self.last_slip
            result['place_mm'] = 1000 * math.hypot(end[0] - x, end[1] - y)
            if result['place_mm'] > 30 or abs(end[2] - HALF) > 0.01:
                raise RuntimeError(f'the {color} block did not end up in the '
                                   f'{bin_name} bin')
        self.get_logger().info(f'{color} block is in the {bin_name} bin')
        return result

    # ---- simulation helpers ---------------------------------------------
    def set_blocks(self, poses):
        """Teleport the blocks: {color: (x, y, yaw)}. Simulation only."""
        if not self.teleport.wait_for_service(timeout_sec=10.0):
            raise RuntimeError('the Gazebo set_pose service is not available')
        for color, (x, y, yaw) in poses.items():
            request = SetEntityPose.Request()
            request.entity.name = f'block_{color}'
            request.entity.type = request.entity.MODEL
            request.pose.position.x, request.pose.position.y = float(x), float(y)
            request.pose.position.z = layout.BASE_HEIGHT + HALF + 0.001
            request.pose.orientation.z = math.sin(yaw / 2)
            request.pose.orientation.w = math.cos(yaw / 2)
            future = self.teleport.call_async(request)
            rclpy.spin_until_future_complete(self, future, timeout_sec=10.0)
            if future.result() is None or not future.result().success:
                raise RuntimeError(f'could not move the {color} block')
        arrived = lambda: all(  # noqa: E731
            c in self.truth and math.hypot(self.truth[c][0] - p[0],
                                           self.truth[c][1] - p[1]) < 0.01
            for c, p in poses.items())
        if not self.wait(3.0, arrived):
            raise RuntimeError('the blocks did not reach their new positions')
        self.wait(0.5)

    def reset_blocks(self):
        self.set_blocks({c: (*xy, 0.0) for c, xy in layout.START.items()})
