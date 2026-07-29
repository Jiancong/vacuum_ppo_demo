"""Visualize a trained PPO, DQN, or A2C robot-vacuum policy."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from vacuum_cleaning_env import (
    OBSTACLE_CLEARANCE_M,
    RAY_LABELS,
    VacuumAction,
    VacuumCleaningEnv,
)
from vacuum_model import DOCK_POSITION, ROOM_H, ROOM_W

ACTION_NAMES = {
    int(VacuumAction.FORWARD): "前进",
    int(VacuumAction.TURN_LEFT): "左转",
    int(VacuumAction.TURN_RIGHT): "右转",
    int(VacuumAction.VACUUM): "吸尘",
    int(VacuumAction.SLEEP): "休眠",
    int(VacuumAction.RETURN_TO_CHARGE): "回充",
}


def _add_geom(
    scene: mujoco.MjvScene,
    index: int,
    *,
    geom_type: int,
    size: np.ndarray | list[float],
    pos: np.ndarray,
    mat: np.ndarray,
    rgba: np.ndarray | list[float],
    label: str = "",
) -> int:
    mujoco.mjv_initGeom(
        scene.geoms[index],
        type=geom_type,
        size=np.asarray(size, dtype=np.float64),
        pos=np.asarray(pos, dtype=np.float64),
        mat=np.asarray(mat, dtype=np.float64).reshape(9),
        rgba=np.asarray(rgba, dtype=np.float32),
    )
    scene.geoms[index].label = label
    return index + 1


def _heading_mat(dx: float, dy: float) -> np.ndarray:
    """3x3 rotation whose local +Z points horizontally toward (dx, dy)."""
    heading = np.array([dx, dy, 0.0], dtype=np.float64)
    heading /= max(float(np.linalg.norm(heading)), 1e-8)
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(up, heading)
    right /= max(float(np.linalg.norm(right)), 1e-8)
    up2 = np.cross(heading, right)
    return np.column_stack([right, up2, heading])


def _draw_cardinal_directions(
    scene: mujoco.MjvScene,
    idx: int,
    *,
    cx: float,
    cy: float,
    half_x: float,
    half_y: float,
    z: float,
    scale: float = 1.0,
) -> int:
    """Mark N/S/E/W around an axis-aligned rectangle.

    Floor-plan convention (see vacuum_model): +x = east, +y = north.
    """
    pad = 0.35 * scale
    arrow_len = 0.28 * scale
    arrow_rad = 0.04 * scale
    # (label, x, y, hx, hy, rgba) — arrow points outward along the cardinal.
    markers = (
        ("N", cx, cy + half_y + pad, 0.0, 1.0, [0.95, 0.22, 0.18, 0.95]),
        ("S", cx, cy - half_y - pad, 0.0, -1.0, [0.25, 0.65, 0.95, 0.95]),
        ("E", cx + half_x + pad, cy, 1.0, 0.0, [0.95, 0.78, 0.15, 0.95]),
        ("W", cx - half_x - pad, cy, -1.0, 0.0, [0.30, 0.88, 0.40, 0.95]),
    )
    identity = np.eye(3)
    for name, x, y, hx, hy, rgba in markers:
        idx = _add_geom(
            scene,
            idx,
            geom_type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.08 * scale, 0, 0],
            pos=np.array([x, y, z]),
            mat=identity,
            rgba=rgba,
            label=name,
        )
        idx = _add_geom(
            scene,
            idx,
            geom_type=mujoco.mjtGeom.mjGEOM_ARROW,
            size=[arrow_rad, arrow_rad, arrow_len],
            pos=np.array([x, y, z]),
            mat=_heading_mat(hx, hy),
            rgba=rgba,
            label=name,
        )
    return idx


def _draw_lidar_beams(scene: mujoco.MjvScene, idx: int, env: VacuumCleaningEnv) -> int:
    """Draw the 8 body-frame lidar rays from the robot to their hit points.

    Beams turn red when they hit something close (< 0.35 m, i.e. blocked) and
    stay cyan when the ray is still in open space. A faint translucent fan is
    also drawn so the angular coverage of the sensor is obvious at a glance.
    """
    yaw = env._yaw()
    rays = env.body_ray_distances()  # already subtracts robot_radius
    body_angles = np.linspace(-math.pi / 2, 3 * math.pi / 2, 8, endpoint=False)
    x = float(env.data.qpos[0])
    y = float(env.data.qpos[1])
    z = float(env.data.qpos[2]) + 0.04  # just above the floor so it does not z-fight

    origin = np.array([x, y, z])
    # Translucent fan polygon (8 spokes + chord) using thin capsules so the
    # angular sweep is visible even where a beam is short.
    for label_id, (angle_off, label) in enumerate(zip(body_angles, RAY_LABELS)):
        angle = yaw + angle_off
        dist = float(rays[label])
        end = np.array(
            [x + dist * math.cos(angle), y + dist * math.sin(angle), z]
        )
        blocked = dist < OBSTACLE_CLEARANCE_M
        rgba = [1.0, 0.25, 0.20, 0.85] if blocked else [0.20, 0.80, 1.0, 0.55]
        mujoco.mjv_connector(
            scene.geoms[idx],
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            width=0.012,
            from_=origin,
            to=end,
        )
        scene.geoms[idx].rgba[:] = rgba
        scene.geoms[idx].label = ""
        idx += 1
        # Small marker dot at the hit point (shows where each beam lands).
        hit_rgba = [1.0, 0.4, 0.3, 0.9] if blocked else [0.3, 0.85, 1.0, 0.8]
        mujoco.mjv_initGeom(
            scene.geoms[idx],
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=np.asarray([0.028, 0, 0], dtype=np.float64),
            pos=end,
            mat=np.eye(3).reshape(9),
            rgba=np.asarray(hit_rgba, dtype=np.float32),
        )
        scene.geoms[idx].label = ""
        idx += 1
    return idx


def _draw_dirt_sensor_ring(scene: mujoco.MjvScene, idx: int, env: VacuumCleaningEnv) -> int:
    """Draw the dirt-sensor footprint, clipped by walls/furniture like lidar.

    Instead of a perfect circle that leaks through walls, each sample along the
    ring is shortened to ``min(sensor_range, ray_hit)`` so the yellow outline
    hugs the occluders the same way the cyan lidar beams do.
    """
    x = float(env.data.qpos[0])
    y = float(env.data.qpos[1])
    z = float(env.data.qpos[2]) + 0.03
    max_radius = env.dirt_sensor_range
    n_seg = 64
    rgba = [0.95, 0.85, 0.20, 0.35]
    prev = None
    for i in range(n_seg + 1):
        ang = (i / n_seg) * 2.0 * math.pi
        # Same occlusion model as lidar: stop at the first wall/furniture hit.
        hit = env._ray_distance(ang) - env.robot_radius
        radius = min(max_radius, max(0.05, hit))
        pt = np.array([x + radius * math.cos(ang), y + radius * math.sin(ang), z])
        if prev is not None:
            mujoco.mjv_connector(
                scene.geoms[idx],
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                width=0.008,
                from_=prev,
                to=pt,
            )
            scene.geoms[idx].rgba[:] = rgba
            scene.geoms[idx].label = ""
            idx += 1
        prev = pt
    return idx


def draw_robot_markers(
    viewer,
    env: VacuumCleaningEnv,
    *,
    action_id: int,
    yaw_delta_deg: float,
    show_map: bool = True,
    show_lidar: bool = True,
) -> None:
    """Draw robot markers and an optional semi-transparent minimap (bottom-right)."""
    scene = viewer.user_scn
    scene.ngeom = 0
    idx = 0

    x, y = float(env.data.qpos[0]), float(env.data.qpos[1])
    z = float(env.data.qpos[2]) + 0.12
    yaw = env._yaw()
    center = np.array([x, y, z])

    # Lidar fan: 8 body-frame rays to their hit points (drawn first so they sit
    # under the robot markers).
    if show_lidar:
        idx = _draw_lidar_beams(scene, idx, env)

    # Short-range dirt sensor circle (where dust becomes visible to the robot).
    idx = _draw_dirt_sensor_ring(scene, idx, env)

    # Tiny center dot (no label).
    idx = _add_geom(
        scene,
        idx,
        geom_type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.035, 0, 0],
        pos=center,
        mat=np.eye(3),
        rgba=[1.0, 0.15, 0.15, 1.0],
    )

    # Green heading arrow.
    heading = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(up, heading)
    right /= max(float(np.linalg.norm(right)), 1e-8)
    up2 = np.cross(heading, right)
    arrow_mat = np.column_stack([right, up2, heading])
    idx = _add_geom(
        scene,
        idx,
        geom_type=mujoco.mjtGeom.mjGEOM_ARROW,
        size=[0.035, 0.035, 0.36],
        pos=center + heading * 0.02,
        mat=arrow_mat,
        rgba=[0.1, 0.95, 0.25, 1.0],
    )

    # Turn-assist arc around the robot while rotating (visual only, no labels).
    is_turn = action_id in (int(VacuumAction.TURN_LEFT), int(VacuumAction.TURN_RIGHT))
    if is_turn or abs(yaw_delta_deg) >= 8.0:
        if action_id == int(VacuumAction.TURN_LEFT):
            turn_sign = 1.0
        elif action_id == int(VacuumAction.TURN_RIGHT):
            turn_sign = -1.0
        else:
            turn_sign = 1.0 if yaw_delta_deg >= 0 else -1.0

        rgba = [0.15, 0.55, 1.0, 0.95] if turn_sign > 0 else [1.0, 0.35, 0.9, 0.95]
        degrees = abs(yaw_delta_deg)
        radius = 0.34
        span = math.radians(min(max(degrees, 30.0), 120.0))
        n_seg = 12
        prev = None
        for i in range(n_seg + 1):
            ang = yaw + turn_sign * (i / n_seg) * span
            pt = np.array(
                [x + radius * math.cos(ang), y + radius * math.sin(ang), z + 0.02]
            )
            if prev is not None:
                mujoco.mjv_connector(
                    scene.geoms[idx],
                    type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                    width=0.02,
                    from_=prev,
                    to=pt,
                )
                scene.geoms[idx].rgba[:] = rgba
                scene.geoms[idx].label = ""
                idx += 1
            prev = pt

        end_ang = yaw + turn_sign * span
        tip = np.array(
            [x + radius * math.cos(end_ang), y + radius * math.sin(end_ang), z + 0.02]
        )
        tangent = turn_sign * np.array([-math.sin(end_ang), math.cos(end_ang), 0.0])
        tip_right = np.cross(up, tangent)
        tip_right /= max(float(np.linalg.norm(tip_right)), 1e-8)
        tip_up = np.cross(tangent, tip_right)
        tip_mat = np.column_stack([tip_right, tip_up, tangent])
        idx = _add_geom(
            scene,
            idx,
            geom_type=mujoco.mjtGeom.mjGEOM_ARROW,
            size=[0.025, 0.025, 0.12],
            pos=tip - tangent * 0.04,
            mat=tip_mat,
            rgba=rgba,
        )

    if show_map:
        idx = _draw_corner_perception_map(scene, idx, env)

    # Cardinal directions on the apartment floor plan (+x east, +y north).
    idx = _draw_cardinal_directions(
        scene,
        idx,
        cx=ROOM_W * 0.5,
        cy=ROOM_H * 0.5,
        half_x=ROOM_W * 0.5,
        half_y=ROOM_H * 0.5,
        z=0.12,
        scale=1.15,
    )

    scene.ngeom = idx


def _draw_corner_perception_map(
    scene: mujoco.MjvScene, idx: int, env: VacuumCleaningEnv
) -> int:
    """Semi-transparent *discovered* map floating east of the apartment.

    Only cells the robot has actually observed (via lidar or by driving through
    them) are drawn — no cheating with the true wall/furniture positions. At
    episode start the panel is empty and fills in as the vacuum explores.

    The apartment is a rectangle [0, ROOM_W] x [0, ROOM_H]; the panel is a
    matching-aspect rectangle floated just east of it (outside the walls),
    sitting in the bottom-right of the orthographic top-down view.
    """
    # Panel placed just east of the east exterior wall (x = ROOM_W = 10).
    panel_x0 = ROOM_W + 0.6
    panel_y0 = 1.5
    # Keep the panel's aspect ratio close to the apartment's (10:8).
    panel_size_x = 2.4
    panel_size_y = panel_size_x * (ROOM_H / ROOM_W)
    map_z = 0.05
    cell_half = (panel_size_x / env.coverage_grid_size) * 0.48
    identity = np.eye(3)

    def world_to_panel(wx: float, wy: float) -> tuple[float, float]:
        u = (wx / ROOM_W) * panel_size_x
        v = (wy / ROOM_H) * panel_size_y
        return panel_x0 + u, panel_y0 + v

    def cell_to_panel(gx: int, gy: int) -> tuple[float, float]:
        # Cell (0,0) is the SW corner of the apartment; cell (N-1,N-1) is NE.
        wx = (gx + 0.5) * env.cell_size
        wy = (gy + 0.5) * env.cell_size
        return world_to_panel(wx, wy)

    # Translucent background board.
    cx = panel_x0 + panel_size_x * 0.5
    cy = panel_y0 + panel_size_y * 0.5
    idx = _add_geom(
        scene,
        idx,
        geom_type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[panel_size_x * 0.5 + 0.04, panel_size_y * 0.5 + 0.04, 0.008],
        pos=np.array([cx, cy, map_z]),
        mat=identity,
        rgba=[0.08, 0.10, 0.14, 0.45],
    )

    # Discovered free space (where a lidar ray passed through, or robot drove).
    for gx, gy in env.known_free_cells:
        px, py = cell_to_panel(gx, gy)
        idx = _add_geom(
            scene,
            idx,
            geom_type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[cell_half, cell_half, 0.006],
            pos=np.array([px, py, map_z + 0.010]),
            mat=identity,
            rgba=[0.30, 0.85, 0.30, 0.50],
        )

    # Discovered obstacles (where a lidar ray actually terminated).
    for gx, gy in env.known_obstacle_cells:
        px, py = cell_to_panel(gx, gy)
        idx = _add_geom(
            scene,
            idx,
            geom_type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[cell_half, cell_half, 0.012],
            pos=np.array([px, py, map_z + 0.018]),
            mat=identity,
            rgba=[0.40, 0.24, 0.10, 0.85],
        )

    # Visited cells drawn on top (green) so the robot's path is obvious.
    for gx, gy in env.visited_cells:
        px, py = cell_to_panel(gx, gy)
        idx = _add_geom(
            scene,
            idx,
            geom_type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[cell_half * 0.9, cell_half * 0.9, 0.006],
            pos=np.array([px, py, map_z + 0.012]),
            mat=identity,
            rgba=[0.20, 0.95, 0.40, 0.85],
        )

    # Dock — the dock is at the robot's home position, which the vacuum knows.
    dx, dy = world_to_panel(DOCK_POSITION[0], DOCK_POSITION[1])
    idx = _add_geom(
        scene,
        idx,
        geom_type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.07, 0.05, 0.012],
        pos=np.array([dx, dy, map_z + 0.022]),
        mat=identity,
        rgba=[0.15, 0.45, 0.95, 0.80],
    )

    # Dirt the robot has *sensed* at least once (remembered even if it left range).
    for i in range(env.episode_dirt_count):
        if not env.dirt_known[i]:
            continue
        dpx, dpy = world_to_panel(
            float(env.dirt_positions[i][0]), float(env.dirt_positions[i][1])
        )
        if env.active_dirt[i]:
            rgba = [0.95, 0.70, 0.10, 0.95]   # still there: yellow
        else:
            rgba = [0.45, 0.45, 0.45, 0.40]   # cleaned: faded
        idx = _add_geom(
            scene,
            idx,
            geom_type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.04, 0, 0],
            pos=np.array([dpx, dpy, map_z + 0.028]),
            mat=identity,
            rgba=rgba,
        )

    # Robot pose on the minimap.
    rx, ry = world_to_panel(float(env.data.qpos[0]), float(env.data.qpos[1]))
    idx = _add_geom(
        scene,
        idx,
        geom_type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.05, 0, 0],
        pos=np.array([rx, ry, map_z + 0.034]),
        mat=identity,
        rgba=[1.0, 0.2, 0.15, 0.95],
    )
    yaw = env._yaw()
    heading = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(up, heading)
    right /= max(float(np.linalg.norm(right)), 1e-8)
    up2 = np.cross(heading, right)
    arrow_mat = np.column_stack([right, up2, heading])
    idx = _add_geom(
        scene,
        idx,
        geom_type=mujoco.mjtGeom.mjGEOM_ARROW,
        size=[0.02, 0.02, 0.14],
        pos=np.array([rx, ry, map_z + 0.034]),
        mat=arrow_mat,
        rgba=[1.0, 0.85, 0.1, 0.95],
    )

    # Same world axes as the apartment: panel +u = east, +v = north.
    idx = _draw_cardinal_directions(
        scene,
        idx,
        cx=cx,
        cy=cy,
        half_x=panel_size_x * 0.5,
        half_y=panel_size_y * 0.5,
        z=map_z + 0.04,
        scale=0.45,
    )
    return idx


def format_ray_line(rays: dict[str, float]) -> str:
    parts = [f"{name}={rays[name]:.2f}m" for name in RAY_LABELS]
    return "  雷达(车体): " + " | ".join(parts)


def log_step_debug(
    *,
    step: int,
    metrics: dict,
    action_id: int,
    env: VacuumCleaningEnv,
    stuck_steps: int,
) -> None:
    hint = env.avoidance_hint()
    suggested_id = int(hint["suggested_action"])
    executed = ACTION_NAMES[int(metrics.get("action", action_id))]
    requested = ACTION_NAMES[action_id]
    suggested = ACTION_NAMES[suggested_id]
    pos = metrics["position"]
    displacement = metrics["displacement"]
    yaw = metrics["yaw_deg"]
    yaw_delta = metrics.get("yaw_delta_deg", 0.0)

    if metrics.get("escape_assist"):
        event = "脱困辅助"
    elif metrics["collision"]:
        event = "碰撞"
    elif metrics["stuck"]:
        event = f"卡住(连续{stuck_steps}步几乎不动)"
    else:
        event = "调试"

    lines = [
        f"--- [step {step}] {event} ---",
        (
            f"  位置: ({pos[0]:+.2f}, {pos[1]:+.2f})  "
            f"航向: {yaw:.0f}° (本步Δ航向 {yaw_delta:+.0f}°)  "
            f"本步位移: {displacement * 100:.1f}cm"
        ),
        f"  策略请求: {requested}  |  实际执行: {executed}  |  规则建议: {suggested}",
        f"  避障理由: {hint['reason']}",
    ]

    blocked = hint["blocked_directions"]
    if blocked:
        lines.append(f"  阻塞方向(<{OBSTACLE_CLEARANCE_M:.2f}m): {', '.join(blocked)}")
    else:
        lines.append("  阻塞方向: 无")

    lines.append(format_ray_line(hint["rays_m"]))
    lines.append(
        "  左右通道宽度: "
        f"左={hint['left_clearance_m']:.2f}m, 右={hint['right_clearance_m']:.2f}m"
    )

    contacts = metrics.get("contacts") or []
    if contacts:
        lines.append(f"  物理接触: {', '.join(contacts)}")
    else:
        lines.append("  物理接触: 无(可能离障碍物很近但未产生接触)")

    if metrics.get("escape_assist"):
        lines.append(
            f"  [脱困] 卡住后自动: 后退 + 大角度{executed} "
            f"(航向变化 {yaw_delta:+.0f}°)"
        )
    elif action_id != suggested_id and metrics["collision"]:
        lines.append(
            f"  [注意] 策略与建议不一致: 请求{requested}，规则建议{suggested}"
        )
    elif displacement < 0.012 and action_id in (
        int(VacuumAction.FORWARD),
        int(VacuumAction.RETURN_TO_CHARGE),
    ):
        lines.append(
            f"  [注意] 步进失败: {executed}后几乎没移动，可能顶在障碍物上"
        )

    print("\n".join(lines), flush=True)


# Battery fraction below which the demo forces a return-to-dock regardless of
# what the policy wants. Mirrors the env's auto_dock_below semantics, but is
# applied here so the viewer visibly transitions through the charging phase.
LOW_BATTERY_THRESHOLD = 0.20
# Battery fraction at which we stop charging and resume cleaning. Below the
# policy would immediately want to dock again; above wastes demo time.
CHARGE_RESUME_TARGET = 0.80


def run_episode(
    *,
    environment,
    model,
    vacuum_env: VacuumCleaningEnv,
    max_steps: int,
    debug: bool,
    debug_all: bool,
    viewer=None,
    show_map: bool = True,
    show_lidar: bool = True,
    episode: int = 1,
) -> dict:
    observation = environment.reset()
    action_counts: Counter[str] = Counter()
    cleaned_total = 0
    collision_count = 0
    stuck_count = 0
    stuck_run = 0
    escape_count = 0
    metrics: dict = {}

    # Low-battery demo state machine: cleaning -> returning -> charging -> cleaning.
    phase = "cleaning"
    last_phase = ""
    prev_on_dock = False
    dock_events = 0
    charge_events = 0

    print(
        f"\n===== 第 {episode} 回合开始 "
        f"(本局灰尘 {vacuum_env.episode_dirt_count} 个) =====",
        flush=True,
    )

    for step in range(max_steps):
        if viewer is not None and not viewer.is_running():
            break
        action, _ = model.predict(observation, deterministic=True)
        action_id = int(action[0])

        # ---- Low-battery / charging state machine -------------------------
        # We peek at the current battery + dock state (from the *previous*
        # step's info, which reflects the state before this action) and may
        # override the policy action so the demo visibly enters the docking
        # phase. The env already does the same override when auto_dock_below
        # is set, but running it here also lets us track and surface the
        # phase in the overlay + episode summary.
        if metrics:
            cur_battery = float(metrics.get("battery", 1.0))
            on_dock_now = bool(metrics.get("on_dock", False))
            if on_dock_now and cur_battery < CHARGE_RESUME_TARGET:
                # Sit on the dock and recharge up to the target.
                if phase != "charging":
                    phase = "charging"
                action_id = int(VacuumAction.SLEEP)
                action = np.array([action_id])
            elif cur_battery < LOW_BATTERY_THRESHOLD and not on_dock_now:
                # Battery below threshold and still roaming: head home.
                if phase != "returning":
                    phase = "returning"
                action_id = int(VacuumAction.RETURN_TO_CHARGE)
                action = np.array([action_id])
            else:
                # Battery healthy (or just topped up off the dock): let the
                # policy drive. Count one charge cycle when we leave the dock.
                if phase == "charging":
                    charge_events += 1
                phase = "cleaning"

        observation, _, done, info = environment.step(action)
        metrics = info[0]
        executed_id = int(metrics.get("action", action_id))
        action_counts[ACTION_NAMES[executed_id]] += 1
        cleaned_total += int(metrics.get("cleaned", 0))

        # Detect a docking event (transition onto the dock) for the summary.
        cur_on_dock = bool(metrics.get("on_dock", False))
        if cur_on_dock and not prev_on_dock:
            dock_events += 1
        prev_on_dock = cur_on_dock

        if metrics["collision"]:
            collision_count += 1
        if metrics.get("escape_assist"):
            escape_count += 1
        if metrics.get("stuck"):
            stuck_count += 1
            stuck_run += 1
        else:
            stuck_run = 0

        if phase != last_phase:
            print(
                f"[ep {episode} step {step}] phase: {last_phase or 'start'} -> {phase} "
                f"battery={metrics['battery']:.0%} on_dock={metrics.get('on_dock', False)}",
                flush=True,
            )
            last_phase = phase

        hint = vacuum_env.avoidance_hint()

        if viewer is not None:
            yaw_delta = float(metrics.get("yaw_delta_deg", 0.0))
            draw_robot_markers(
                viewer,
                vacuum_env,
                action_id=executed_id,
                yaw_delta_deg=yaw_delta,
                show_map=show_map,
                show_lidar=show_lidar,
            )
            action_label = ACTION_NAMES[executed_id]
            if executed_id in (
                int(VacuumAction.TURN_LEFT),
                int(VacuumAction.TURN_RIGHT),
            ) or abs(yaw_delta) >= 8.0:
                action_label = f"{action_label} {yaw_delta:+.0f}°"
            overlay_extra = ""
            if metrics["collision"] or metrics.get("stuck") or metrics.get("escape_assist"):
                overlay_extra = f" | {hint['reason'][:36]}"
            pos = metrics["position"]
            viewer.set_texts(
                (
                    None,
                    None,
                    f"Robot vacuum (ep {episode})  |  Heading: ^N(red) >E(yellow) vS(blue) <W(green)",
                    (
                        f"[{phase.upper()}] Battery {metrics['battery']:.0%} | "
                        f"Dirt left {metrics.get('remaining_dirt', '?')}/"
                        f"{metrics.get('episode_dirt_count', '?')} | "
                        f"Coverage {metrics['coverage']:.0%} | "
                        f"Action {action_label} | "
                        f"Center ({pos[0]:+.2f},{pos[1]:+.2f}) yaw={metrics['yaw_deg']:.0f}°"
                        f"{overlay_extra}"
                    ),
                )
            )
            viewer.sync()
            time.sleep(vacuum_env.model.opt.timestep * vacuum_env.action_repeat)

        should_log = debug_all or (
            debug
            and (
                metrics["collision"]
                or metrics.get("stuck")
                or metrics.get("escape_assist")
            )
        )
        if should_log:
            log_step_debug(
                step=step,
                metrics=metrics,
                action_id=action_id,
                env=vacuum_env,
                stuck_steps=stuck_run,
            )
        elif step % 50 == 0:
            rays = hint["rays_m"]
            print(
                f"step={step} phase={phase} action={ACTION_NAMES[executed_id]} "
                f"coverage={metrics['coverage']:.0%} battery={metrics['battery']:.0%} "
                f"前={rays['前']:.2f}m 左={rays['左']:.2f}m 右={rays['右']:.2f}m "
                f"Δ航向={metrics.get('yaw_delta_deg', 0):+.0f}°",
                flush=True,
            )

        if done[0]:
            break

    summary = {
        "coverage": metrics.get("coverage", 0.0),
        "battery": metrics.get("battery", 0.0),
        "on_dock": metrics.get("on_dock", False),
        "success": metrics.get("success", False),
        "cleaned": cleaned_total,
        "episode_dirt_count": metrics.get(
            "episode_dirt_count", vacuum_env.episode_dirt_count
        ),
        "remaining_dirt": metrics.get("remaining_dirt", 0),
        "collisions": collision_count,
        "stuck_events": stuck_count,
        "escape_assists": escape_count,
        "actions": dict(action_counts),
        "final_phase": phase,
        "dock_events": dock_events,
        "charge_events": charge_events,
    }
    print(
        f"第 {episode} 回合结束："
        f"dirt={summary['cleaned']}/{summary['episode_dirt_count']}, "
        f"coverage={summary['coverage']:.0%}, "
        f"battery={summary['battery']:.0%}, "
        f"on_dock={summary['on_dock']}, "
        f"success={summary['success']}, "
        f"collisions={summary['collisions']}, "
        f"stuck_events={summary['stuck_events']}, "
        f"escape_assists={summary['escape_assists']}, "
        f"dock_events={summary['dock_events']}, "
        f"charge_events={summary['charge_events']}, "
        f"final_phase={summary['final_phase']}",
        flush=True,
    )
    print("动作统计：", summary["actions"], flush=True)
    if charge_events > 0:
        print(
            f"本局触发了 {charge_events} 次低电回充（电量<{LOW_BATTERY_THRESHOLD:.0%} → 上桩充电 → "
            f"达到{CHARGE_RESUME_TARGET:.0%}后恢复清扫）。",
            flush=True,
        )
    if summary["success"]:
        print("本局灰尘已全部清完，即将重开新局。", flush=True)
    elif summary["coverage"] <= 0.10:
        print(
            "提示：覆盖率很低。若策略反复顶障碍物，需要重新训练；"
            "当前环境已在卡住时自动执行「后退+大角度转向」脱困。",
            flush=True,
        )
    return summary


def _lock_topdown_camera(viewer) -> None:
    """Set the viewer's default camera to a top-down orthographic view.

    The apartment occupies x in [0, 10], y in [0, 8] (center (5, 4)). The
    minimap floats just east of the apartment at roughly x in [11, 13],
    y in [2, 4]. Frame both: aim at (6.5, 3) and use a wide orthographic
    width so the apartment fills most of the window with the minimap in
    the bottom-right corner.
    """
    cam = viewer.cam
    # Look straight down: azimuth irrelevant, elevation = -90 (top-down).
    cam.azimuth = 0.0
    cam.elevation = -90.0
    cam.lookat[0] = 6.5   # shift east so the panel is on-screen
    cam.lookat[1] = 3.0   # roughly between apartment center and panel center
    cam.lookat[2] = 0.0
    cam.orthographic = 1
    cam.distance = 16.0   # wide enough for ~16 m across


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", choices=("ppo", "dqn", "a2c"), default="ppo")
    parser.add_argument("--model", type=Path, default=Path("artifacts/ppo_vacuum/policy.zip"))
    parser.add_argument(
        "--normalization",
        type=Path,
        help="Path to VecNormalize statistics; defaults beside --model.",
    )
    parser.add_argument("--max-steps", type=int, default=1_000)
    parser.add_argument(
        "--episodes",
        type=int,
        default=0,
        help="Number of episodes (0 = keep starting new episodes until window closed / Ctrl+C).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without MuJoCo viewer (avoids Windows OpenGL segfault on exit).",
    )
    parser.add_argument(
        "--no-map",
        action="store_true",
        help="Hide the semi-transparent perception minimap in the bottom-right corner.",
    )
    parser.add_argument(
        "--no-lidar",
        action="store_true",
        help="Hide the live lidar beams and dirt-sensor circle drawn around the robot.",
    )
    parser.add_argument(
        "--no-debug",
        action="store_true",
        help="Disable collision/stuck debug logs.",
    )
    parser.add_argument(
        "--debug-all",
        action="store_true",
        help="Print detailed logs every step (very verbose).",
    )
    args = parser.parse_args()
    debug = not args.no_debug

    if args.normalization is None:
        args.normalization = args.model.parent / "vecnormalize.pkl"
    if not args.model.exists() or not args.normalization.exists():
        raise FileNotFoundError(
            "缺少训练产物。请先运行："
            f"python train.py --algorithm {args.algorithm} --timesteps 200000\n"
            f"期望策略文件：{args.model}\n"
            f"期望归一化文件：{args.normalization}"
        )

    metadata_path = args.model.parent / "metadata.json"
    if metadata_path.exists():
        args.algorithm = json.loads(metadata_path.read_text(encoding="utf-8"))["algorithm"]

    environment = DummyVecEnv([VacuumCleaningEnv])
    environment = VecNormalize.load(args.normalization, environment)
    environment.training = False
    environment.norm_reward = False
    algorithm_class = {"ppo": PPO, "dqn": DQN, "a2c": A2C}[args.algorithm]
    model = algorithm_class.load(args.model, env=environment)
    vacuum_env = environment.venv.envs[0]
    show_map = not args.no_map
    show_lidar = not args.no_lidar

    # Headless mode: finish all episodes and exit cleanly without OpenGL.
    if args.headless:
        print("无界面评估（避免 Windows 上 MuJoCo viewer 段错误）。", flush=True)
        n_episodes = args.episodes if args.episodes > 0 else 5
        print(f"将连续跑 {n_episodes} 局；每局灰尘 4–6 个，全部清完后自动重开。", flush=True)
        for episode in range(1, n_episodes + 1):
            run_episode(
                environment=environment,
                model=model,
                vacuum_env=vacuum_env,
                max_steps=args.max_steps,
                debug=debug,
                debug_all=args.debug_all,
                viewer=None,
                show_map=False,
                show_lidar=False,
                episode=episode,
            )
        environment.close()
        print("评估结束。", flush=True)
        return

    print("扫地策略评估中：关闭窗口结束；每局灰尘全部清完后自动重开新局。", flush=True)
    print(
        f"低电回充：电量低于{LOW_BATTERY_THRESHOLD:.0%}时自动转入「回充」阶段，"
        f"上桩后转入「充电」阶段，充到{CHARGE_RESUME_TARGET:.0%}后恢复清扫。"
        f"切换会在面板标题（[CLEANING]/[RETURNING]/[CHARGING]）和日志里实时显示。",
        flush=True,
    )
    if show_map:
        print("右下角小地图：开始时为空，随机器人雷达扫描逐步画出障碍物（棕）与已探测空地（淡绿），机器人走过为深绿，充电桩为蓝，已感知的灰尘为黄。", flush=True)
    if show_lidar:
        print(
            "机器人周围：8 条雷达光束（青=通畅，红=被近距障碍挡住）；"
            f"外圈黄色虚环 = 灰尘传感器范围（{vacuum_env.dirt_sensor_range:.1f}m，进入此圈才会看见灰尘）。",
            flush=True,
        )
    if debug:
        print(
            "碰撞/卡住时会打印雷达、接触与避障建议；"
            "卡住时环境会自动「后退+大角度转向」。"
            "推荐加 --headless 避免退出时段错误。",
            flush=True,
        )

    viewer = mujoco.viewer.launch_passive(vacuum_env.model, vacuum_env.data)
    # Do not enable geom labels — they flood the robot with wheel/wall names.
    viewer.opt.label = mujoco.mjtLabel.mjLABEL_NONE
    # Orthographic top-down camera. The arena sits centered on the origin;
    # the SE-corner minimap (see _draw_corner_perception_map) ends up in the
    # bottom-right of the window.
    _lock_topdown_camera(viewer)
    episode = 0
    try:
        while viewer.is_running() and (args.episodes <= 0 or episode < args.episodes):
            episode += 1
            run_episode(
                environment=environment,
                model=model,
                vacuum_env=vacuum_env,
                max_steps=args.max_steps,
                debug=debug,
                debug_all=args.debug_all,
                viewer=viewer,
                show_map=show_map,
                show_lidar=show_lidar,
                episode=episode,
            )
    finally:
        # Do NOT call viewer.close() on Windows — that is a common segfault
        # trigger. Flush logs and hard-exit before OpenGL teardown.
        print("评估完成，正在退出（跳过 viewer.close 以避免段错误）…", flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        try:
            environment.close()
        except Exception:
            pass
        time.sleep(0.05)
        os._exit(0)


if __name__ == "__main__":
    main()
