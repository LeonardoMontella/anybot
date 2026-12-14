"""Nav2's nodes in ONE process (composition saves a lot of RAM), plus the anybot bridge. No map_server, AMCL or
RViz: the map and the pose come from the simulator. Started by anybot.ros.link with ANYBOT_ROS_PARAMS set."""

import os
import sys
from pathlib import Path

from launch import LaunchDescription
from launch.actions import ExecuteProcess, Shutdown
from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode


def generate_launch_description():
    params = os.environ["ANYBOT_ROS_PARAMS"]
    nodes = [("nav2_controller", "nav2_controller::ControllerServer", "controller_server"),
             ("nav2_planner", "nav2_planner::PlannerServer", "planner_server"),
             ("nav2_behaviors", "behavior_server::BehaviorServer", "behavior_server"),
             ("nav2_bt_navigator", "nav2_bt_navigator::BtNavigator", "bt_navigator"),
             ("nav2_lifecycle_manager", "nav2_lifecycle_manager::LifecycleManager", "lifecycle_manager")]
    container = ComposableNodeContainer(
        name="nav2_container", namespace="", package="rclcpp_components", executable="component_container_isolated",
        parameters=[params], output="screen", on_exit=Shutdown(),
        composable_node_descriptions=[ComposableNode(package=p, plugin=c, name=n, parameters=[params]) for p, c, n in nodes])
    bridge = ExecuteProcess(cmd=[sys.executable, str(Path(__file__).parent / "bridge_node.py")],
                            output="screen", on_exit=Shutdown())
    return LaunchDescription([bridge, container])
