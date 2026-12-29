"""Gazebo with the KUKA robot, camera, three blocks and three bins.

moveit:=true also starts MoveIt 2 and puts a wall between the two sides.
Then run one of: sort, chat, benchmark (see README.md).
"""
import os
import re

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            OpaqueFunction, RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def setup(context):
    pkg = get_package_share_directory('kuka_pick_place')

    def flag(name):
        return LaunchConfiguration(name).perform(context).lower() in ('true', '1')

    def read(*path):
        with open(os.path.join(pkg, *path), encoding='utf-8') as f:
            return f.read()

    urdf = re.sub(r'<!--.*?-->', '', read('urdf', 'kr6_pick_place.urdf'), flags=re.S)
    description = {'robot_description': ParameterValue(
        urdf.replace('@PKG@', pkg), value_type=str)}
    semantic = {'robot_description_semantic': ParameterValue(
        re.sub(r'<!--.*?-->', '', read('moveit', 'kr6.srdf'), flags=re.S), value_type=str)}
    moveit_settings = yaml.safe_load(read('moveit', 'moveit.yaml'))
    sim_time = {'use_sim_time': True}

    world = os.path.join(pkg, 'worlds', 'sorting.sdf')
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')),
        launch_arguments={
            'gz_args': f'-r {"" if flag("gui") else "-s --headless-rendering "}-v 2 {world}',
            'on_exit_shutdown': 'true'}.items())
    state_publisher = Node(
        package='robot_state_publisher', executable='robot_state_publisher',
        parameters=[description, sim_time])
    pose = '@geometry_msgs/msg/PoseStamped[gz.msgs.Pose'
    bridge = Node(
        package='ros_gz_bridge', executable='parameter_bridge', output='screen',
        arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
                   '/camera/image@sensor_msgs/msg/Image[gz.msgs.Image',
                   '/block_red/pose' + pose, '/block_green/pose' + pose,
                   '/block_blue/pose' + pose, '/wall/pose' + pose,
                   '/world/sorting/set_pose@ros_gz_interfaces/srv/SetEntityPose'])
    spawn = Node(
        package='ros_gz_sim', executable='create', output='screen',
        arguments=['-world', 'sorting', '-topic', 'robot_description', '-name', 'kr6'])
    controllers = Node(
        package='controller_manager', executable='spawner', output='screen',
        arguments=['joint_state_broadcaster', 'arm_controller', 'gripper_controller',
                   '--controller-manager-timeout', '120', '--switch-timeout', '60', '--service-call-timeout', '60'])
    actions = [gazebo, state_publisher, bridge, spawn,
               RegisterEventHandler(OnProcessExit(
                   target_action=spawn, on_exit=[controllers]))]

    if flag('moveit'):
        actions.append(Node(
            package='ros_gz_sim', executable='create', output='screen',
            arguments=['-world', 'sorting', '-name', 'wall',
                       '-file', os.path.join(pkg, 'worlds', 'wall.sdf')]))
        move_group = Node(
            package='moveit_ros_move_group', executable='move_group', output='screen',
            parameters=[description, semantic, moveit_settings, sim_time])
        # MoveIt needs joint states, so it starts after the controllers.
        actions.append(RegisterEventHandler(OnProcessExit(
            target_action=controllers, on_exit=[move_group])))
    if flag('rviz'):
        config = 'moveit.rviz' if flag('moveit') else 'view.rviz'
        actions.append(Node(
            package='rviz2', executable='rviz2',
            arguments=['-d', os.path.join(pkg, 'rviz', config)],
            parameters=[description, semantic, sim_time,
                        {'robot_description_kinematics':
                         moveit_settings['robot_description_kinematics']}]))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('moveit', default_value='false',
                              description='Use MoveIt 2 and add a wall to avoid'),
        DeclareLaunchArgument('gui', default_value='true', description='Show Gazebo'),
        DeclareLaunchArgument('rviz', default_value='false', description='Show RViz'),
        OpaqueFunction(function=setup),
    ])
