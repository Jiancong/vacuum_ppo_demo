from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            Node(
                package="car_rl_bridge",
                executable="policy_node",
                name="car_rl_policy",
                output="screen",
                parameters=["config/policy_params.yaml"],
            )
        ]
    )
