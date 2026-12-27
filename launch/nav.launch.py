"""Starts Nav2 for Spot:  ros2 launch launch/nav.launch.py [rviz:=true]   (the simulator must be running)"""
import sys
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ROOT = Path(__file__).resolve().parent.parent
SERVERS = {"nav2_controller": "controller_server", "nav2_planner": "planner_server",
           "nav2_behaviors": "behavior_server", "nav2_bt_navigator": "bt_navigator"}


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("rviz", default_value="false"),
        ExecuteProcess(cmd=["/usr/bin/python3", str(ROOT / "scripts/map_node.py")], output="screen"),
        # The simulator's /odom is the true position, so map and odom are the same place
        Node(package="tf2_ros", executable="static_transform_publisher", name="map_to_odom",
             arguments=["--frame-id", "map", "--child-frame-id", "odom"]),
        *[Node(package=pkg, executable=name, name=name, output="screen",
               parameters=[str(ROOT / "config/nav2.yaml")]) for pkg, name in SERVERS.items()],
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager",
             output="screen", parameters=[{"use_sim_time": True, "autostart": True, "bond_timeout": 0.0,
                                           "node_names": list(SERVERS.values())}]),
        Node(package="rviz2", executable="rviz2", arguments=["-d", str(ROOT / "config/nav.rviz")],
             parameters=[{"use_sim_time": True}], condition=IfCondition(LaunchConfiguration("rviz"))),
    ])
