"""The layered map, live, with its view in RViz2:  ros2 launch launch/map_view.launch.py [rviz:=false]
The simulator must be running with the lidar (./run.sh --lidar). Ctrl+C stops it and writes the maps into maps/."""
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ROOT = Path(__file__).resolve().parent.parent


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("maps_dir", default_value=str(ROOT / "maps")),
        # sigterm_timeout: saving takes a few seconds, give it time before the node is forced to stop
        ExecuteProcess(cmd=["/usr/bin/python3", str(ROOT / "scripts/map_live.py"), "--ros-args", "-p", ["maps_dir:=", LaunchConfiguration("maps_dir")]],
                       output="screen", sigterm_timeout="20"),
        # The simulator's /odom is the true position, so map and odom are the same place
        Node(package="tf2_ros", executable="static_transform_publisher", name="map_to_odom",
             arguments=["--frame-id", "map", "--child-frame-id", "odom"], parameters=[{"use_sim_time": True}]),
        Node(package="rviz2", executable="rviz2", arguments=["-d", str(ROOT / "config/map.rviz")],
             parameters=[{"use_sim_time": True}], condition=IfCondition(LaunchConfiguration("rviz"))),
    ])
