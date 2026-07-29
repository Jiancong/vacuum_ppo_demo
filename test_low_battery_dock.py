"""Single-case low-battery docking test.

Scenario (no trained policy required):
  1. Place the robot in the living room with a clear line of sight to the dock.
  2. Battery is already below 20% → env ``auto_dock_below=0.20`` forces
     RETURN_TO_CHARGE.
  3. After reaching the dock, SLEEP on the dock until battery rises to 50%.

Usage:
    python test_low_battery_dock.py
    python test_low_battery_dock.py --viewer
"""

from __future__ import annotations

import argparse
import math
import time

import mujoco
import numpy as np

from vacuum_cleaning_env import VacuumAction, VacuumCleaningEnv
from vacuum_model import DOCK_POSITION

# Clear living-room spot (east of sofa/coffee table), facing the SE dock.
START_XY = (7.8, 1.5)
START_YAW_DEG = -30.0
LOW_BATTERY = 0.20
START_BATTERY = 0.18          # already below threshold → must return immediately
CHARGE_TARGET = 0.50
MAX_STEPS = 400


def _place(env: VacuumCleaningEnv, x: float, y: float, yaw_deg: float) -> None:
    env.data.qpos[0:3] = (x, y, 0.08)
    yaw = math.radians(yaw_deg)
    env.data.qpos[3:7] = (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))
    env.data.qvel[:] = 0.0
    env._previous_xy = np.array([x, y], dtype=np.float64)
    mujoco.mj_forward(env.model, env.data)


def _clear_dirt(env: VacuumCleaningEnv) -> None:
    env.active_dirt[:] = False
    for i in range(env.episode_dirt_count):
        env.model.geom_rgba[env.dirt_geom_ids[i], 3] = 0.0
        env.data.mocap_pos[env.dirt_mocap_ids[i]] = (10.0, 10.0, -1.0)


def run_case(*, viewer=None, verbose: bool = True) -> dict:
    env = VacuumCleaningEnv(
        max_episode_steps=MAX_STEPS + 50,
        auto_dock_below=LOW_BATTERY,
    )
    env.end_on_all_clean = False
    env.reset(seed=0)
    _clear_dirt(env)
    _place(env, *START_XY, START_YAW_DEG)
    env.battery = START_BATTERY
    env.previous_dock_distance = float(
        np.linalg.norm(env.data.qpos[0:2] - np.asarray(DOCK_POSITION))
    )

    if verbose:
        print(
            "=== 低电回充 case ===\n"
            f"起点: {START_XY}  朝向: {START_YAW_DEG:.0f}°  充电桩: {DOCK_POSITION}\n"
            f"起始电量: {START_BATTERY:.0%} (<{LOW_BATTERY:.0%} → 立即回充)  "
            f"充电目标: {CHARGE_TARGET:.0%}\n",
            flush=True,
        )

    phase = "returning"
    dock_step = -1
    charge_start_battery = None
    collisions = 0

    for step in range(MAX_STEPS):
        on_dock = env._is_on_dock()
        battery = float(env.battery)

        if on_dock and battery < CHARGE_TARGET:
            action = VacuumAction.SLEEP
            if phase != "charging":
                phase = "charging"
                charge_start_battery = battery
                dock_step = step
                if verbose:
                    print(
                        f"[step {step}] 已上桩 "
                        f"pos=({env.data.qpos[0]:.2f},{env.data.qpos[1]:.2f}) "
                        f"battery={battery:.1%} → 开始充电",
                        flush=True,
                    )
        else:
            # Below 20% and off dock: RETURN_TO_CHARGE (also enforced by env).
            action = VacuumAction.RETURN_TO_CHARGE

        _obs, _reward, terminated, truncated, info = env.step(int(action))
        if info["collision"]:
            collisions += 1

        if verbose and (step % 25 == 0 or info["on_dock"] and step == dock_step):
            pos = info["position"]
            print(
                f"[step {step}] phase={phase} "
                f"pos=({pos[0]:.2f},{pos[1]:.2f}) "
                f"yaw={info['yaw_deg']:.0f}° battery={info['battery']:.1%} "
                f"on_dock={info['on_dock']} action={VacuumAction(info['action']).name}",
                flush=True,
            )

        if viewer is not None:
            if not viewer.is_running():
                break
            viewer.sync()
            time.sleep(env.model.opt.timestep * env.action_repeat)

        if phase == "charging" and info["battery"] >= CHARGE_TARGET:
            if verbose:
                print(
                    f"[step {step}] 充电完成: "
                    f"{charge_start_battery:.1%} → {info['battery']:.1%}",
                    flush=True,
                )
            phase = "done"
            break

        if terminated or truncated:
            if verbose:
                print(
                    f"[step {step}] 回合结束 terminated={terminated} "
                    f"truncated={truncated} battery={info['battery']:.1%} "
                    f"on_dock={info['on_dock']}",
                    flush=True,
                )
            break

    result = {
        "success": phase == "done",
        "battery_below_threshold": START_BATTERY < LOW_BATTERY,
        "reached_dock": dock_step >= 0,
        "dock_step": dock_step,
        "charge_start_battery": charge_start_battery,
        "final_battery": float(env.battery),
        "final_on_dock": bool(env._is_on_dock()),
        "final_position": env.data.qpos[0:2].copy(),
        "collisions": collisions,
        "steps": step + 1,
        "phase": phase,
    }
    env.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Low-battery return-to-dock case")
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Open MuJoCo viewer while running the case.",
    )
    args = parser.parse_args()

    viewer = None
    if args.viewer:
        print("启动 MuJoCo viewer…", flush=True)
        env = VacuumCleaningEnv(auto_dock_below=LOW_BATTERY)
        env.end_on_all_clean = False
        env.reset(seed=0)
        viewer = mujoco.viewer.launch_passive(env.model, env.data)
        viewer.opt.label = mujoco.mjtLabel.mjLABEL_NONE
        # Run the case on this shared env so the viewer tracks the same state.
        _clear_dirt(env)
        _place(env, *START_XY, START_YAW_DEG)
        env.battery = START_BATTERY
        env.auto_dock_below = LOW_BATTERY
        env.previous_dock_distance = float(
            np.linalg.norm(env.data.qpos[0:2] - np.asarray(DOCK_POSITION))
        )
        env.max_episode_steps = MAX_STEPS + 50
        env.elapsed_steps = 0

        print(
            "=== 低电回充 case ===\n"
            f"起点: {START_XY}  朝向: {START_YAW_DEG:.0f}°  充电桩: {DOCK_POSITION}\n"
            f"起始电量: {START_BATTERY:.0%} (<{LOW_BATTERY:.0%} → 立即回充)  "
            f"充电目标: {CHARGE_TARGET:.0%}\n",
            flush=True,
        )

        phase = "returning"
        dock_step = -1
        charge_start_battery = None
        collisions = 0
        step = -1
        for step in range(MAX_STEPS):
            on_dock = env._is_on_dock()
            battery = float(env.battery)
            if on_dock and battery < CHARGE_TARGET:
                action = VacuumAction.SLEEP
                if phase != "charging":
                    phase = "charging"
                    charge_start_battery = battery
                    dock_step = step
                    print(
                        f"[step {step}] 已上桩 battery={battery:.1%} → 开始充电",
                        flush=True,
                    )
            else:
                action = VacuumAction.RETURN_TO_CHARGE
            _obs, _r, terminated, truncated, info = env.step(int(action))
            if info["collision"]:
                collisions += 1
            if step % 25 == 0:
                pos = info["position"]
                print(
                    f"[step {step}] phase={phase} "
                    f"pos=({pos[0]:.2f},{pos[1]:.2f}) "
                    f"battery={info['battery']:.1%} on_dock={info['on_dock']}",
                    flush=True,
                )
            if not viewer.is_running():
                break
            viewer.sync()
            time.sleep(env.model.opt.timestep * env.action_repeat)
            if phase == "charging" and info["battery"] >= CHARGE_TARGET:
                print(
                    f"[step {step}] 充电完成: "
                    f"{charge_start_battery:.1%} → {info['battery']:.1%}",
                    flush=True,
                )
                phase = "done"
                break
            if terminated or truncated:
                break

        result = {
            "success": phase == "done",
            "battery_below_threshold": START_BATTERY < LOW_BATTERY,
            "reached_dock": dock_step >= 0,
            "dock_step": dock_step,
            "charge_start_battery": charge_start_battery,
            "final_battery": float(env.battery),
            "final_on_dock": bool(env._is_on_dock()),
            "collisions": collisions,
            "steps": step + 1,
            "phase": phase,
        }
        print("关闭窗口结束。", flush=True)
        try:
            while viewer.is_running():
                time.sleep(0.1)
        finally:
            env.close()
    else:
        result = run_case(viewer=None, verbose=True)

    print("\n=== 结果 ===", flush=True)
    print(f"  起始电量 < 20%:     {result['battery_below_threshold']}")
    print(f"  到达充电桩:         {result['reached_dock']}  (step={result['dock_step']})")
    print(f"  最终在桩上:         {result['final_on_dock']}")
    start_bat = result["charge_start_battery"]
    print(
        f"  充电:               "
        f"{f'{start_bat:.0%}' if start_bat is not None else '—'} "
        f"→ {result['final_battery']:.0%}"
    )
    print(f"  碰撞次数:           {result['collisions']}")
    print(f"  总步数:             {result['steps']}")
    print(f"  case 成功:          {result['success']}", flush=True)
    if not result["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
