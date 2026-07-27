"""Gymnasium environment for training a differential-drive car to reach goals."""

from __future__ import annotations

import math

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from car_model import OBSTACLE_AABBS, make_model


class CarGoalEnv(gym.Env[np.ndarray, np.ndarray]):
    """Reach a randomly placed goal using normalized left and right wheel speeds."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        render_mode: str | None = None,
        max_episode_steps: int = 500,
        action_repeat: int = 5,
        goal_radius: float = 0.18,
    ) -> None:
        self.model = make_model()
        self.data = mujoco.MjData(self.model)
        self.render_mode = render_mode
        self.max_episode_steps = max_episode_steps
        self.action_repeat = action_repeat
        self.goal_radius = goal_radius
        self.goal_mocap_id = self.model.body_mocapid[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "goal")
        ]
        self.car_geom_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("chassis", "left_wheel_geom", "right_wheel_geom")
        }
        self.obstacle_geom_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"obstacle_{index}")
            for index in range(1, len(OBSTACLE_AABBS) + 1)
        }
        self.goal = np.zeros(2, dtype=np.float64)
        self.previous_distance = 0.0
        self.elapsed_steps = 0
        self.renderer: mujoco.Renderer | None = None

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        # Relative goal x/y in the car frame, body-frame linear x/y velocity, yaw rate.
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32
        )

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        del options
        mujoco.mj_resetData(self.model, self.data)

        start_xy = self._sample_clear_point()
        yaw = self.np_random.uniform(-math.pi, math.pi)
        while True:
            self.goal = self._sample_clear_point()
            if np.linalg.norm(self.goal - start_xy) >= 1.0:
                break

        self.data.qpos[0:3] = (start_xy[0], start_xy[1], 0.08)
        self.data.qpos[3:7] = (
            math.cos(yaw / 2.0),
            0.0,
            0.0,
            math.sin(yaw / 2.0),
        )
        self.data.mocap_pos[self.goal_mocap_id] = (self.goal[0], self.goal[1], 0.01)
        mujoco.mj_forward(self.model, self.data)

        self.elapsed_steps = 0
        observation = self._observation()
        self.previous_distance = self._goal_distance()
        return observation, {"distance_to_goal": self.previous_distance}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.data.ctrl[:] = action * 8.0
        for _ in range(self.action_repeat):
            mujoco.mj_step(self.model, self.data)
        self.elapsed_steps += 1

        distance = self._goal_distance()
        success = distance < self.goal_radius
        collision = self._has_obstacle_collision()
        outside_arena = np.max(np.abs(self.data.qpos[0:2])) > 3.0
        invalid_state = not np.all(np.isfinite(self.data.qpos))
        terminated = success or collision or outside_arena or invalid_state
        truncated = self.elapsed_steps >= self.max_episode_steps

        reward = 5.0 * (self.previous_distance - distance) - 0.01 * float(action @ action)
        if success:
            reward += 10.0
        elif collision or outside_arena or invalid_state:
            reward -= 5.0

        self.previous_distance = distance
        return (
            self._observation(),
            reward,
            terminated,
            truncated,
            {
                "distance_to_goal": distance,
                "is_success": success,
                "collision": collision,
            },
        )

    def _sample_clear_point(self) -> np.ndarray:
        """Sample a point that does not overlap an obstacle or the car footprint."""
        while True:
            point = self.np_random.uniform(-2.0, 2.0, size=2)
            if all(
                abs(point[0] - x) > half_x + 0.35
                or abs(point[1] - y) > half_y + 0.35
                for x, y, half_x, half_y in OBSTACLE_AABBS
            ):
                return point

    def _has_obstacle_collision(self) -> bool:
        for contact_index in range(self.data.ncon):
            contact = self.data.contact[contact_index]
            contact_geoms = {contact.geom1, contact.geom2}
            if (
                contact_geoms & self.car_geom_ids
                and contact_geoms & self.obstacle_geom_ids
            ):
                return True
        return False

    def _observation(self) -> np.ndarray:
        yaw = self._yaw()
        cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
        world_offset = self.goal - self.data.qpos[0:2]
        goal_in_body = np.array(
            [
                cos_yaw * world_offset[0] + sin_yaw * world_offset[1],
                -sin_yaw * world_offset[0] + cos_yaw * world_offset[1],
            ]
        )
        world_velocity = self.data.qvel[0:2]
        body_velocity = np.array(
            [
                cos_yaw * world_velocity[0] + sin_yaw * world_velocity[1],
                -sin_yaw * world_velocity[0] + cos_yaw * world_velocity[1],
            ]
        )
        return np.array(
            [*goal_in_body, *body_velocity, self.data.qvel[5]], dtype=np.float32
        )

    def _yaw(self) -> float:
        w, x, y, z = self.data.qpos[3:7]
        return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    def _goal_distance(self) -> float:
        return float(np.linalg.norm(self.goal - self.data.qpos[0:2]))

    def render(self) -> np.ndarray:
        if self.render_mode != "rgb_array":
            raise RuntimeError("Set render_mode='rgb_array' before calling render().")
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        self.renderer.update_scene(self.data)
        return self.renderer.render()

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
