"""Collision-free planning with MoveIt 2, through its ROS interfaces."""
import rclpy
from geometry_msgs.msg import Pose
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (AttachedCollisionObject, CollisionObject, Constraints,
                             JointConstraint, PlanningScene)
from moveit_msgs.srv import ApplyPlanningScene
from rclpy.action import ActionClient
from shape_msgs.msg import SolidPrimitive

from kuka_pick_place import layout
from kuka_pick_place.motion import ARM

GRIPPER_LINKS = ['gripper_base', 'left_finger', 'right_finger', 'tcp']


def scene_boxes(wall):
    """Obstacles as (name, size, centre) in the robot base frame."""
    cx, cy, cz = layout.CAMERA
    boxes = [('table', (0.8, 1.2, 0.04), (0.62, 0.0, -0.022)),
             ('camera', (0.12, 0.45, 0.10), (cx, cy + 0.17, cz + 0.02)),
             ('camera_pole', (0.05, 0.05, 1.2), (cx, 0.66, 0.6))]
    for name, (x, y) in layout.BINS.items():
        boxes.append((f'bin_{name}',
                      (layout.BIN_INNER[0] + 2 * layout.BIN_WALL,
                       layout.BIN_INNER[1] + 2 * layout.BIN_WALL, layout.BIN_HEIGHT),
                      (x, y, layout.BIN_HEIGHT / 2)))
    if wall:
        # 15 mm larger than the real wall on every side, as a safety margin.
        sx, sy, sz = layout.WALL_SIZE
        boxes.append(('wall', (sx + 0.03, sy + 0.03, sz + 0.015),
                      (*layout.WALL_XY, (sz + 0.015) / 2)))
    return boxes


class MoveItPlanner:

    def __init__(self, node, speed):
        self.node, self.speed, self.holding = node, speed, False
        self.client = ActionClient(node, MoveGroup, '/move_action')
        self.scene = node.create_client(ApplyPlanningScene, '/apply_planning_scene')
        self.last_planning_time = 0.0

    def available(self, timeout):
        return (self.client.wait_for_server(timeout_sec=timeout)
                and self.scene.wait_for_service(timeout_sec=timeout))

    # ---- planning scene -------------------------------------------------
    def apply(self, scene):
        scene.is_diff = True
        scene.robot_state.is_diff = True
        future = self.scene.call_async(ApplyPlanningScene.Request(scene=scene))
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=10.0)
        if future.result() is None or not future.result().success:
            raise RuntimeError('MoveIt did not accept the planning scene')

    @staticmethod
    def box(name, size, centre, frame):
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = map(float, centre)
        pose.orientation.w = 1.0
        item = CollisionObject(id=name, operation=CollisionObject.ADD)
        item.header.frame_id = frame
        item.primitives = [SolidPrimitive(type=SolidPrimitive.BOX,
                                          dimensions=[float(s) for s in size])]
        item.primitive_poses = [pose]
        return item

    def add_obstacles(self, wall):
        scene = PlanningScene()
        scene.world.collision_objects = [
            self.box(name, size, centre, 'base_link')
            for name, size, centre in scene_boxes(wall)]
        self.apply(scene)

    def attach_block(self):
        """Tell MoveIt that the gripper now carries a block."""
        scene = PlanningScene()
        scene.robot_state.attached_collision_objects = [AttachedCollisionObject(
            link_name='tcp', touch_links=GRIPPER_LINKS,
            object=self.box('held_block', [layout.BLOCK] * 3, (0, 0, 0), 'tcp'))]
        self.apply(scene)
        self.holding = True

    def release_block(self):
        if not self.holding:
            return
        gone = CollisionObject(id='held_block', operation=CollisionObject.REMOVE)
        gone.header.frame_id = 'base_link'
        scene = PlanningScene()
        scene.robot_state.attached_collision_objects = [
            AttachedCollisionObject(link_name='tcp', object=gone)]
        scene.world.collision_objects = [gone]
        self.apply(scene)
        self.holding = False

    # ---- planning -------------------------------------------------------
    def plan(self, goal_joints):
        """Return [(time, positions, velocities), ...] or raise RuntimeError."""
        goal = MoveGroup.Goal()
        request = goal.request
        request.group_name = 'arm'
        request.pipeline_id = 'ompl'
        request.planner_id = 'RRTConnectkConfigDefault'
        request.num_planning_attempts = 4
        request.allowed_planning_time = 5.0
        request.max_velocity_scaling_factor = self.speed
        request.max_acceleration_scaling_factor = self.speed
        request.start_state.is_diff = True          # start from where the arm is
        request.goal_constraints = [Constraints(joint_constraints=[
            JointConstraint(joint_name=name, position=float(q), weight=1.0,
                            tolerance_above=0.001, tolerance_below=0.001)
            for name, q in zip(ARM, goal_joints)])]
        goal.planning_options.plan_only = True
        code = None
        for _ in range(3):
            accepted = self.client.send_goal_async(goal)
            rclpy.spin_until_future_complete(self.node, accepted)
            if accepted.result() is None or not accepted.result().accepted:
                continue
            done = accepted.result().get_result_async()
            rclpy.spin_until_future_complete(self.node, done)
            result = done.result().result
            code = result.error_code.val
            if code == 1:
                self.last_planning_time = result.planning_time
                return self.to_points(result.planned_trajectory.joint_trajectory)
        raise RuntimeError(f'MoveIt found no collision-free path (error code {code})')

    @staticmethod
    def to_points(trajectory):
        order = [trajectory.joint_names.index(name) for name in ARM]
        points = []
        for p in trajectory.points:
            t = p.time_from_start.sec + p.time_from_start.nanosec * 1e-9
            if t > 0:
                points.append((t, [p.positions[i] for i in order],
                               [p.velocities[i] for i in order]))
        return points
