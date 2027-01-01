"""Nav2 on one floor:  ros2 launch launch/nav.launch.py [floor:=ground|upper] [rviz:=true]     (the simulator must be running)
RViz2 shows both floors in 3D; view:=flat shows the flat map Nav2 is using instead.
routes_only:=true starts just the map and the planner, without a simulator, for scripts/check_routes.py."""
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ROOT = Path(__file__).resolve().parent.parent
SETTINGS, TREE = str(ROOT / "config/nav2.yaml"), str(ROOT / "config/nav_tree.xml")


def start(context):
    said = lambda name: LaunchConfiguration(name).perform(context)
    floor, routes_only = said("floor"), said("routes_only") == "true"
    if floor not in ("ground", "upper"):
        raise RuntimeError(f"floor must be ground or upper, not {floor!r}")
    clock = {"use_sim_time": not routes_only}
    servers = [("nav2_map_server", "map_server", [{"yaml_filename": str(ROOT / f"maps/{floor}.yaml")}]), ("nav2_planner", "planner_server", [])]
    if not routes_only:
        servers += [("nav2_controller", "controller_server", []), ("nav2_behaviors", "behavior_server", []),
                    ("nav2_bt_navigator", "bt_navigator", [{"default_nav_through_poses_bt_xml": TREE}])]
    fixed = lambda parent, child: Node(package="tf2_ros", executable="static_transform_publisher", name=f"{parent}_to_{child}",
                                       arguments=["--frame-id", parent, "--child-frame-id", child], parameters=[clock])
    nodes = [Node(package=package, executable=name, name=name, output="screen", parameters=[SETTINGS, *extra, clock],
                  remappings=[("cmd_vel", "cmd_vel_nav")] if name == "controller_server" else []) for package, name, extra in servers]
    # The simulator's /odom is the true position, so map and odom are the same place
    nodes += [fixed("map", "odom")] + ([fixed("odom", "base_footprint")] if routes_only else [])
    if not routes_only:
        nodes += [ExecuteProcess(cmd=["/usr/bin/python3", str(ROOT / "scripts" / name)], output="screen") for name in ("see_obstacles.py", "lift_speed.py")]
    nodes.append(Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager", output="screen",
                      parameters=[clock, {"autostart": True, "bond_timeout": 0.0, "node_names": [name for _, name, _ in servers]}]))
    if said("rviz") == "true":
        view = {"3d": "nav_3d.rviz", "flat": "nav.rviz"}[said("view")]
        nodes += [ExecuteProcess(cmd=["/usr/bin/python3", str(ROOT / "scripts/show_3d.py")], output="screen"),
                  Node(package="rviz2", executable="rviz2", arguments=["-d", str(ROOT / "config" / view)], parameters=[clock])]
    return nodes


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument("floor", default_value="ground"), DeclareLaunchArgument("rviz", default_value="false"),
                              DeclareLaunchArgument("view", default_value="3d"),
                              DeclareLaunchArgument("routes_only", default_value="false"), OpaqueFunction(function=start)])
