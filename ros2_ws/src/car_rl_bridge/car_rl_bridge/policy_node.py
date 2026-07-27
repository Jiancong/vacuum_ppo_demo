"""Convert /odom into policy observations and publish safe /cmd_vel commands."""

from __future__ import annotations

import math
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from gymnasium import spaces
from nav_msgs.msg import Odometry
from rclpy.node import Node
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


class PolicyObservationEnv(gym.Env[np.ndarray, np.ndarray]):
    """Space-only environment required to load VecNormalize on the robot."""

    def __init__(self) -> None:
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(5,), dtype=np.float32
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        del options
        return np.zeros(5, dtype=np.float32), {}

    def step(self, action: np.ndarray):
        raise RuntimeError("PolicyObservationEnv only supplies observation spaces.")


class PolicyNode(Node):
    """Run a trained simulation policy with odometry from a physical base."""

    def __init__(self) -> None:
        super().__init__("car_rl_policy")
        self.declare_parameter("model_path", "artifacts/sac_car/policy.zip")
        self.declare_parameter("normalization_path", "artifacts/sac_car/vecnormalize.pkl")
        self.declare_parameter("goal_x", 1.0)
        self.declare_parameter("goal_y", 0.0)
        self.declare_parameter("max_linear_speed", 0.25)
        self.declare_parameter("max_angular_speed", 1.5)
        self.declare_parameter("odometry_timeout", 0.25)
        self.declare_parameter("left_wheel_sign", -1.0)
        self.declare_parameter("right_wheel_sign", -1.0)

        model_path = Path(self.get_parameter("model_path").value).expanduser()
        normalization_path = Path(
            self.get_parameter("normalization_path").value
        ).expanduser()
        self.policy_env = VecNormalize.load(
            normalization_path, DummyVecEnv([PolicyObservationEnv])
        )
        self.policy_env.training = False
        self.policy_env.norm_reward = False
        self.policy = SAC.load(model_path, env=self.policy_env)

        self.command_publisher = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(Odometry, "/odom", self.odometry_callback, 10)
        self.last_odometry_time: float | None = None
        self.last_command = Twist()
        self.create_timer(0.05, self.publish_safe_command)
        self.get_logger().info("RL policy node ready; waiting for /odom.")

    def odometry_callback(self, message: Odometry) -> None:
        pose = message.pose.pose
        orientation = pose.orientation
        yaw = math.atan2(
            2.0 * (orientation.w * orientation.z + orientation.x * orientation.y),
            1.0 - 2.0 * (orientation.y**2 + orientation.z**2),
        )
        goal_x = float(self.get_parameter("goal_x").value)
        goal_y = float(self.get_parameter("goal_y").value)
        dx, dy = goal_x - pose.position.x, goal_y - pose.position.y
        cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)

        # This observation exactly matches CarGoalEnv: target/body velocities/yaw rate.
        observation = np.array(
            [
                cos_yaw * dx + sin_yaw * dy,
                -sin_yaw * dx + cos_yaw * dy,
                message.twist.twist.linear.x,
                message.twist.twist.linear.y,
                message.twist.twist.angular.z,
            ],
            dtype=np.float32,
        )[None, :]
        normalized_observation = self.policy_env.normalize_obs(observation)
        action, _ = self.policy.predict(normalized_observation, deterministic=True)
        left, right = action[0]

        # Convert the learned normalized wheel commands to a bounded ROS velocity command.
        forward = 0.5 * (
            left * float(self.get_parameter("left_wheel_sign").value)
            + right * float(self.get_parameter("right_wheel_sign").value)
        )
        turn = 0.5 * (
            right * float(self.get_parameter("right_wheel_sign").value)
            - left * float(self.get_parameter("left_wheel_sign").value)
        )
        self.last_command = Twist()
        self.last_command.linear.x = float(
            np.clip(forward, -1.0, 1.0)
            * float(self.get_parameter("max_linear_speed").value)
        )
        self.last_command.angular.z = float(
            np.clip(turn, -1.0, 1.0)
            * float(self.get_parameter("max_angular_speed").value)
        )
        self.last_odometry_time = time.monotonic()

    def publish_safe_command(self) -> None:
        timeout = float(self.get_parameter("odometry_timeout").value)
        if self.last_odometry_time is None or time.monotonic() - self.last_odometry_time > timeout:
            self.command_publisher.publish(Twist())
            return
        self.command_publisher.publish(self.last_command)


def main() -> None:
    rclpy.init()
    node = PolicyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.command_publisher.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()
