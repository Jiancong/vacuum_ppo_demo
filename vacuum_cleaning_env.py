"""Discrete Gymnasium environment for a battery-powered robot vacuum."""

from __future__ import annotations

import math
from enum import IntEnum

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from vacuum_model import (
    DOCK_POSITION,
    FURNITURE_AABBS,
    MAX_DIRT,
    ROOM_HALF_SIZE,
    make_vacuum_model,
)


class VacuumAction(IntEnum):
    FORWARD = 0
    TURN_LEFT = 1
    TURN_RIGHT = 2
    VACUUM = 3
    SLEEP = 4
    RETURN_TO_CHARGE = 5


class VacuumCleaningEnv(gym.Env[np.ndarray, int]):
    """Clean all dust in a room, then return to the charging dock."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 12}

    def __init__(
        self,
        render_mode: str | None = None,
        dirt_count: int = 4,
        max_episode_steps: int = 800,
        action_repeat: int = 8,
        clean_radius: float = 0.42,
        coverage_grid_size: int = 20,
    ) -> None:
        self.model = make_vacuum_model()
        self.data = mujoco.MjData(self.model)
        self.render_mode = render_mode
        self.dirt_count = min(dirt_count, MAX_DIRT)
        self.max_episode_steps = max_episode_steps
        self.action_repeat = action_repeat
        self.clean_radius = clean_radius
        self.coverage_grid_size = coverage_grid_size
        self.cell_size = (2 * ROOM_HALF_SIZE) / coverage_grid_size
        # Short-range dirt sensor: dust is only perceivable within this radius,
        # so the robot still has to explore the room to find it.
        self.dirt_sensor_range = 1.6
        self.battery = 1.0
        self.elapsed_steps = 0
        self.previous_dirt_distance = 0.0
        self.steps_since_clean = 0
        self.last_collision = False
        self.active_dirt = np.zeros(MAX_DIRT, dtype=bool)
        self.dirt_positions = np.zeros((MAX_DIRT, 2), dtype=np.float64)
        self.visited_cells: set[tuple[int, int]] = set()
        self.renderer: mujoco.Renderer | None = None

        self.dock_mocap_id = self._body_mocap_id("dock")
        self.dirt_mocap_ids = [self._body_mocap_id(f"dirt_{index}") for index in range(MAX_DIRT)]
        self.dirt_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"dirt_geom_{index}")
            for index in range(MAX_DIRT)
        ]
        self.car_geom_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("vacuum_chassis", "left_wheel_geom", "right_wheel_geom")
        }
        self.obstacle_geom_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in (
                "wall_north",
                "wall_south",
                "wall_east",
                "wall_west",
                "table",
                "sofa",
                "cabinet",
                "chair",
            )
        }

        self.action_space = spaces.Discrete(len(VacuumAction))
        # 8 lidar rays (8), dock offset (2), battery, coverage fraction, dock flag,
        # low-battery flag, body forward velocity, yaw rate, sin(yaw), cos(yaw) (6),
        # dirt sensor: visible flag + body-frame offset (3), bump sensor (1),
        # 5x5 egocentric visited map (25) = 47 dims.
        # Dust is only sensed within dirt_sensor_range — beyond that the vacuum
        # must explore to find it.
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(47,), dtype=np.float32
        )

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        del options
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = (*DOCK_POSITION, 0.08)
        self.data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        self.data.mocap_pos[self.dock_mocap_id] = (*DOCK_POSITION, 0.01)

        self.active_dirt[:] = False
        for index in range(self.dirt_count):
            position = self._sample_clear_point()
            self.dirt_positions[index] = position
            self.active_dirt[index] = True
            self.data.mocap_pos[self.dirt_mocap_ids[index]] = (*position, 0.004)
            self.model.geom_rgba[self.dirt_geom_ids[index], 3] = 1.0
        for index in range(self.dirt_count, MAX_DIRT):
            self.data.mocap_pos[self.dirt_mocap_ids[index]] = (10.0, 10.0, -1.0)
            self.model.geom_rgba[self.dirt_geom_ids[index], 3] = 0.0

        # Face into the room so forward motion leaves the dock immediately.
        self.data.qpos[0:3] = (*DOCK_POSITION, 0.08)
        self.data.qpos[3:7] = (
            math.cos(math.pi / 8),
            0.0,
            0.0,
            math.sin(math.pi / 8),
        )
        mujoco.mj_forward(self.model, self.data)
        self.battery = 1.0
        self.elapsed_steps = 0
        self.previous_dirt_distance = self._nearest_dirt_distance()
        self.steps_since_clean = 0
        self.last_collision = False
        self.visited_cells = {self._current_cell()}
        return self._observation(), self._info(collision=False, cleaned=0)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        action = VacuumAction(int(action))
        self._apply_action(action)
        for _ in range(self.action_repeat):
            mujoco.mj_step(self.model, self.data)
        self.elapsed_steps += 1

        collision = self._has_collision()
        self.last_collision = collision
        on_dock = self._is_on_dock()

        # Passive cleaning: driving over dust cleans it automatically, like a real
        # vacuum. The dedicated VACUUM action has a larger radius and is optional.
        passive_radius = 0.30 if action != VacuumAction.VACUUM else self.clean_radius
        cleaned = self._clean_dirt(passive_radius)
        remaining_dirt = bool(self.active_dirt[: self.dirt_count].any())

        # Coverage reward: visiting new floor cells drives exploration, exactly
        # like a real vacuum doing full-room coverage without knowing where dirt is.
        new_cells = self._mark_visited()
        reward = 0.5 * new_cells

        # Cleaning bonus on top of coverage — discovered by driving, not by targeting.
        reward += cleaned * 8.0
        if cleaned > 0:
            self.steps_since_clean = 0
        else:
            self.steps_since_clean += 1

        # Potential-based shaping: once dust enters the short-range sensor,
        # moving towards it is rewarded. Teaches "spot dust -> drive over it".
        current_dirt_distance = self._nearest_dirt_distance()
        if (
            cleaned == 0
            and remaining_dirt
            and self.previous_dirt_distance <= self.dirt_sensor_range
        ):
            reward += 2.0 * (self.previous_dirt_distance - current_dirt_distance)
        self.previous_dirt_distance = current_dirt_distance

        # Tiny living cost to encourage efficiency, but never enough to outweigh
        # coverage gains.
        reward -= 0.01

        if action == VacuumAction.VACUUM:
            self.battery -= 0.002
            # Vacuuming with no dust nearby just wastes battery.
            if cleaned == 0 and (not remaining_dirt or current_dirt_distance > self.clean_radius):
                reward -= 0.02
        elif action == VacuumAction.SLEEP:
            if on_dock:
                if self.battery < 1.0:
                    self.battery = min(1.0, self.battery + 0.04)
                    if self.battery < 0.6:
                        reward += 0.10  # charging when genuinely needed
                else:
                    reward -= 0.05  # camping on the dock with a full battery
            else:
                # Napping mid-room is idling, not a strategy.
                reward -= 0.05
        elif action == VacuumAction.RETURN_TO_CHARGE:
            if on_dock:
                self.battery = min(1.0, self.battery + 0.04)
                if self.battery < 0.6:
                    reward += 0.10
            else:
                self.battery -= 0.0008
                # Encourage using return-to-charge when battery is actually low.
                if self.battery < 0.35:
                    reward += 0.03
        else:
            self.battery -= 0.0008

        # Gentle low-battery pressure so the agent heads home before dying.
        if self.battery < 0.20:
            reward -= 0.03

        self.battery = float(np.clip(self.battery, 0.0, 1.0))
        all_clean = not self.active_dirt[: self.dirt_count].any()
        success = all_clean and on_dock
        invalid_state = not np.all(np.isfinite(self.data.qpos))
        battery_empty = self.battery <= 0.0 and not on_dock
        terminated = invalid_state or battery_empty or success
        truncated = self.elapsed_steps >= self.max_episode_steps

        if collision:
            reward -= 0.5
            self.data.qvel[:] = 0.0
        if battery_empty or invalid_state:
            reward -= 5.0
        if success:
            reward += 25.0
        elif all_clean and not on_dock:
            reward += 5.0

        return (
            self._observation(),
            reward,
            terminated,
            truncated,
            self._info(collision=collision, cleaned=cleaned),
        )

    def _apply_action(self, action: VacuumAction) -> None:
        # Positive wheel velocity drives the body towards +x (its heading).
        self.data.ctrl[:] = 0.0
        if action == VacuumAction.FORWARD:
            self.data.ctrl[:] = (8.0, 8.0)
        elif action == VacuumAction.TURN_LEFT:
            self.data.ctrl[:] = (-6.0, 6.0)
        elif action == VacuumAction.TURN_RIGHT:
            self.data.ctrl[:] = (6.0, -6.0)
        elif action == VacuumAction.RETURN_TO_CHARGE and not self._is_on_dock():
            dock_offset = np.asarray(DOCK_POSITION) - self.data.qpos[0:2]
            target_yaw = math.atan2(dock_offset[1], dock_offset[0])
            heading_error = self._wrap_angle(target_yaw - self._yaw())
            if abs(heading_error) > 0.25:
                self.data.ctrl[:] = (-6.0, 6.0) if heading_error > 0 else (6.0, -6.0)
            else:
                self.data.ctrl[:] = (8.0, 8.0)

    def _clean_dirt(self, radius: float | None = None) -> int:
        clean_radius = radius if radius is not None else self.clean_radius
        robot_xy = self.data.qpos[0:2]
        dirty_indices = np.flatnonzero(self.active_dirt)
        cleaned = 0
        for index in dirty_indices:
            if np.linalg.norm(self.dirt_positions[index] - robot_xy) <= clean_radius:
                self.active_dirt[index] = False
                self.model.geom_rgba[self.dirt_geom_ids[index], 3] = 0.0
                self.data.mocap_pos[self.dirt_mocap_ids[index]] = (10.0, 10.0, -1.0)
                cleaned += 1
        return cleaned

    def _observation(self) -> np.ndarray:
        yaw = self._yaw()
        rays = np.array(
            [self._ray_distance(yaw + angle) / ROOM_HALF_SIZE for angle in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
        )
        dock_offset = np.asarray(DOCK_POSITION) - self.data.qpos[0:2]
        cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)

        def to_body(vector: np.ndarray) -> np.ndarray:
            return np.array(
                [
                    cos_yaw * vector[0] + sin_yaw * vector[1],
                    -sin_yaw * vector[0] + cos_yaw * vector[1],
                ]
            )

        body_velocity = to_body(self.data.qvel[0:2])
        coverage_fraction = len(self.visited_cells) / (self.coverage_grid_size ** 2)
        low_battery = 1.0 if self.battery < 0.25 else 0.0
        visited_patch = self._visited_egocentric_patch(yaw)

        # Short-range dirt sensor: body-frame direction to the nearest dust,
        # but only when it is within sensor range. Otherwise zeros.
        dirt_offset = self._nearest_dirt_offset()
        dirt_distance = float(np.linalg.norm(dirt_offset))
        dirt_visible = bool(self.active_dirt[: self.dirt_count].any()) and (
            dirt_distance <= self.dirt_sensor_range
        )
        if dirt_visible:
            dirt_body = to_body(dirt_offset) / self.dirt_sensor_range
        else:
            dirt_body = np.zeros(2)

        return np.clip(
            np.array(
                [
                    *rays,
                    *(to_body(dock_offset) / ROOM_HALF_SIZE),
                    self.battery,
                    coverage_fraction,
                    float(self._is_on_dock()),
                    low_battery,
                    body_velocity[0] / 3.0,
                    np.clip(self.data.qvel[5] / 5.0, -1.0, 1.0),
                    math.sin(yaw),
                    math.cos(yaw),
                    float(dirt_visible),
                    *dirt_body,
                    float(self.last_collision),
                    *visited_patch,
                ],
                dtype=np.float32,
            ),
            -1.0,
            1.0,
        )

    def _current_cell(self) -> tuple[int, int]:
        x, y = self.data.qpos[0:2]
        cx = int((x + ROOM_HALF_SIZE) / self.cell_size)
        cy = int((y + ROOM_HALF_SIZE) / self.cell_size)
        return (
            min(max(cx, 0), self.coverage_grid_size - 1),
            min(max(cy, 0), self.coverage_grid_size - 1),
        )

    def _mark_visited(self) -> int:
        """Mark the robot's current cell visited; return number of newly visited cells."""
        new_cells = 0
        # Sample a few points around the robot to cover its footprint.
        for dx, dy in [(0.0, 0.0), (0.15, 0.0), (-0.15, 0.0), (0.0, 0.15), (0.0, -0.15)]:
            x = self.data.qpos[0] + dx
            y = self.data.qpos[1] + dy
            cx = int((x + ROOM_HALF_SIZE) / self.cell_size)
            cy = int((y + ROOM_HALF_SIZE) / self.cell_size)
            cell = (
                min(max(cx, 0), self.coverage_grid_size - 1),
                min(max(cy, 0), self.coverage_grid_size - 1),
            )
            if cell not in self.visited_cells:
                self.visited_cells.add(cell)
                new_cells += 1
        return new_cells

    def _visited_egocentric_patch(self, yaw: float) -> np.ndarray:
        """Return a 5x5 grid of visited flags centered on the robot, body-aligned.

        The robot faces +x in body frame. The patch is laid out row-by-row from
        back to front (relative to the robot), left to right. Each cell is 1.0 if
        that floor cell has been visited, 0.0 otherwise. This lets the policy see
        which directions still have unexplored territory.
        """
        patch = np.zeros(25, dtype=np.float32)
        cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
        cell_world = self.cell_size
        half = 2  # 5x5 patch, center is the robot
        for row in range(5):
            for col in range(5):
                # Body-frame offset: row 0 is behind (-y in body), row 4 is front (+y).
                # col 0 is left (-x in body), col 4 is right (+x in body).
                body_x = (col - half) * cell_world
                body_y = (row - half) * cell_world
                # Rotate body-frame offset to world frame.
                world_x = self.data.qpos[0] + cos_yaw * body_x + sin_yaw * body_y
                world_y = self.data.qpos[1] - sin_yaw * body_x + cos_yaw * body_y
                cx = int((world_x + ROOM_HALF_SIZE) / cell_world)
                cy = int((world_y + ROOM_HALF_SIZE) / cell_world)
                if 0 <= cx < self.coverage_grid_size and 0 <= cy < self.coverage_grid_size:
                    patch[row * 5 + col] = 1.0 if (cx, cy) in self.visited_cells else 0.0
                else:
                    patch[row * 5 + col] = 1.0  # out-of-bounds treated as "visited"
        return patch

    def _nearest_dirt_offset(self) -> np.ndarray:
        active_mask = self.active_dirt[: self.dirt_count]
        active_positions = self.dirt_positions[: self.dirt_count][active_mask]
        if len(active_positions) == 0:
            return np.zeros(2, dtype=np.float64)
        offsets = active_positions - self.data.qpos[0:2]
        return offsets[np.argmin(np.linalg.norm(offsets, axis=1))]

    def _nearest_dirt_distance(self) -> float:
        active_mask = self.active_dirt[: self.dirt_count]
        active_positions = self.dirt_positions[: self.dirt_count][active_mask]
        if len(active_positions) == 0:
            return 0.0
        return float(np.min(np.linalg.norm(active_positions - self.data.qpos[0:2], axis=1)))

    def _ray_distance(self, angle: float) -> float:
        origin = self.data.qpos[0:2]
        direction = np.array((math.cos(angle), math.sin(angle)))
        distances = [self._distance_to_room_boundary(origin, direction)]
        for x, y, half_x, half_y in FURNITURE_AABBS:
            distance = self._ray_aabb_distance(origin, direction, x, y, half_x, half_y)
            if distance is not None:
                distances.append(distance)
        return min(distances)

    @staticmethod
    def _ray_aabb_distance(
        origin: np.ndarray, direction: np.ndarray, x: float, y: float, half_x: float, half_y: float
    ) -> float | None:
        minimum = np.array((x - half_x, y - half_y))
        maximum = np.array((x + half_x, y + half_y))
        inverse = np.divide(1.0, direction, out=np.full(2, np.inf), where=direction != 0)
        near = (minimum - origin) * inverse
        far = (maximum - origin) * inverse
        entry, exit_ = np.max(np.minimum(near, far)), np.min(np.maximum(near, far))
        if entry <= exit_ and exit_ >= 0:
            return float(max(entry, 0.0))
        return None

    @staticmethod
    def _distance_to_room_boundary(origin: np.ndarray, direction: np.ndarray) -> float:
        candidates = []
        for coordinate, velocity in zip(origin, direction):
            if abs(velocity) > 1e-9:
                boundary = ROOM_HALF_SIZE if velocity > 0 else -ROOM_HALF_SIZE
                candidates.append((boundary - coordinate) / velocity)
        return float(min(distance for distance in candidates if distance >= 0))

    def _sample_clear_point(self) -> np.ndarray:
        while True:
            point = self.np_random.uniform(-2.55, 2.55, size=2)
            if np.linalg.norm(point - np.asarray(DOCK_POSITION)) < 0.55:
                continue
            if all(
                abs(point[0] - x) > half_x + 0.30
                or abs(point[1] - y) > half_y + 0.30
                for x, y, half_x, half_y in FURNITURE_AABBS
            ):
                return point

    def _has_collision(self) -> bool:
        for contact_index in range(self.data.ncon):
            contact = self.data.contact[contact_index]
            geoms = {contact.geom1, contact.geom2}
            if geoms & self.car_geom_ids and geoms & self.obstacle_geom_ids:
                return True
        return False

    def _is_on_dock(self) -> bool:
        return np.linalg.norm(self.data.qpos[0:2] - np.asarray(DOCK_POSITION)) <= 0.32

    def _body_mocap_id(self, name: str) -> int:
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        return int(self.model.body_mocapid[body_id])

    def _yaw(self) -> float:
        w, x, y, z = self.data.qpos[3:7]
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return (angle + math.pi) % (2 * math.pi) - math.pi

    def _info(self, *, collision: bool, cleaned: int) -> dict:
        return {
            "battery": self.battery,
            "coverage": len(self.visited_cells) / (self.coverage_grid_size ** 2),
            "dirt_cleaned": float(1.0 - self.active_dirt[: self.dirt_count].mean()),
            "remaining_dirt": int(self.active_dirt[: self.dirt_count].sum()),
            "on_dock": self._is_on_dock(),
            "collision": collision,
            "cleaned": cleaned,
        }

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
