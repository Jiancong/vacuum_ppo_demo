"""Stress-test the RETURN-TO-CHARGE behaviour of a trained policy.

For each preset start point (one per room) we drop the robot there with a low
battery (~20%) and let the policy run for up to ``max_steps`` steps. We count
whether it reaches the dock, how many steps it took, how many collisions
happened, and the path length. This isolates homing performance from cleaning
performance — useful because the trained reward only shapes docking when the
battery is actually low.

Usage:
    python test_docking.py --model artifacts/ppo_vacuum/policy.zip
    python test_docking.py --model artifacts/ppo_vacuum/policy.zip --trials 10 --max-steps 400
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from vacuum_cleaning_env import VacuumAction, VacuumCleaningEnv
from vacuum_model import DOCK_POSITION

# Preset start points: one per room. Coordinates are inside each room, clear of
# furniture and door openings, facing roughly toward the dock (SE corner).
# (name, x, y, yaw_degrees)  — yaw is the heading at spawn.
START_POINTS: tuple[tuple[str, float, float, float], ...] = (
    ("主卧 BR1", 1.5, 5.5, -135.0),   # bedroom 1, south of bed, face SW toward dock
    ("次卧 BR2", 8.0, 5.5, -135.0),   # bedroom 2, south of bed, face SW
    ("书房 Study", 1.8, 1.5, 0.0),    # study, clear of desk/bookshelf, face east door
    ("客厅中央 Living", 7.8, 1.5, -30.0),  # living room, clear of furniture, face dock
    ("走廊 Corridor", 3.5, 4.0, -45.0),   # corridor, face SE
)


def _place_robot(env: VacuumCleaningEnv, x: float, y: float, yaw_deg: float) -> None:
    """Teleport the robot to (x, y) with the given heading."""
    env.data.qpos[0:3] = (x, y, 0.08)
    yaw = math.radians(yaw_deg)
    env.data.qpos[3:7] = (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))
    env.data.qvel[:] = 0.0
    env._previous_xy = np.array([x, y], dtype=np.float64)


def run_single_dock(
    *,
    environment,
    model,
    vacuum_env: VacuumCleaningEnv,
    start: tuple[str, float, float, float],
    max_steps: int,
    low_battery: float,
    return_action_id: int,
) -> dict:
    """Run one docking attempt from ``start``; return outcome metrics.

    ``return_action_id`` is the integer id of VacuumAction.RETURN_TO_CHARGE,
    passed in to avoid re-importing the enum here.
    """
    observation = environment.reset()
    name, x, y, yaw = start
    # Teleport to the requested start point (env.reset() put us on the dock).
    _place_robot(vacuum_env, x, y, yaw)
    # Force a low battery so the homing reward kicks in.
    vacuum_env.battery = low_battery
    vacuum_env.previous_dock_distance = float(
        np.linalg.norm(vacuum_env.data.qpos[0:2] - np.asarray(DOCK_POSITION))
    )
    # Re-observe after teleport so the policy/normaliser sees the new state.
    observation = environment.normalize_obs(vacuum_env._observation())

    collisions = 0
    stuck_events = 0
    path_length = 0.0
    prev_xy = vacuum_env.data.qpos[0:2].copy()
    docked = False
    dock_step = -1
    step = -1

    for step in range(max_steps):
        # Bias the test toward homing: always force RETURN_TO_CHARGE so we
        # isolate "can the docking controller get me home from here?" from
        # "will the policy choose to dock?".
        action = np.array([return_action_id])
        observation, _reward, done, info = environment.step(action)
        info = info[0]
        if info["collision"]:
            collisions += 1
        if info.get("stuck"):
            stuck_events += 1
        cur_xy = info["position"]
        path_length += float(np.linalg.norm(cur_xy - prev_xy))
        prev_xy = cur_xy.copy()
        if info["on_dock"]:
            docked = True
            dock_step = step + 1
            break
        if done[0]:
            break

    final_dist = float(
        np.linalg.norm(vacuum_env.data.qpos[0:2] - np.asarray(DOCK_POSITION))
    )
    return {
        "start": name,
        "docked": docked,
        "dock_step": dock_step,
        "final_distance_m": final_dist,
        "collisions": collisions,
        "stuck_events": stuck_events,
        "path_length_m": path_length,
        "steps": step + 1,
    }


def summarise(rows: Sequence[dict]) -> dict:
    docked = [r for r in rows if r["docked"]]
    return {
        "trials": len(rows),
        "success_rate": len(docked) / len(rows) if rows else 0.0,
        "mean_steps_to_dock": float(np.mean([r["dock_step"] for r in docked])) if docked else float("nan"),
        "mean_collisions": float(np.mean([r["collisions"] for r in rows])),
        "mean_path_m": float(np.mean([r["path_length_m"] for r in rows])),
        "mean_final_dist_m": float(np.mean([r["final_distance_m"] for r in rows])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", choices=("ppo", "dqn", "a2c"), default="ppo")
    parser.add_argument(
        "--model", type=Path, default=Path("artifacts/ppo_vacuum/policy.zip")
    )
    parser.add_argument(
        "--normalization", type=Path, help="Path to VecNormalize statistics."
    )
    parser.add_argument("--trials", type=int, default=5, help="Trials per start point.")
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--battery", type=float, default=0.20, help="Starting battery fraction.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.normalization is None:
        args.normalization = args.model.parent / "vecnormalize.pkl"
    if not args.model.exists() or not args.normalization.exists():
        raise FileNotFoundError(
            "缺少训练产物。请先运行："
            f"python train.py --algorithm {args.algorithm} --timesteps 500000\n"
            f"期望策略文件：{args.model}\n期望归一化文件：{args.normalization}"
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

    return_action_id = int(VacuumAction.RETURN_TO_CHARGE)
    print(
        f"回充专项测试：{len(START_POINTS)} 个起点 x {args.trials} 次 = "
        f"{len(START_POINTS) * args.trials} 次试验，电量 {args.battery:.0%}，"
        f"每局上限 {args.max_steps} 步。",
        flush=True,
    )
    print(f"充电桩位置：{DOCK_POSITION}（客厅东南角）\n", flush=True)

    all_rows: list[dict] = []
    header = (
        f"{'起点':<18} {'成功':>4} {'步数':>5} {'末距m':>7} "
        f"{'碰撞':>4} {'路径m':>7}"
    )
    print(header)
    print("-" * len(header))
    for start in START_POINTS:
        rows = []
        for _trial in range(args.trials):
            row = run_single_dock(
                environment=environment,
                model=model,
                vacuum_env=vacuum_env,
                start=start,
                max_steps=args.max_steps,
                low_battery=args.battery,
                return_action_id=return_action_id,
            )
            rows.append(row)
            all_rows.append(row)
        s = summarise(rows)
        print(
            f"{start[0]:<18} "
            f"{int(round(s['success_rate'] * s['trials'])):>2}/{s['trials']:<2} "
            f"{s['mean_steps_to_dock']:>5.0f} "
            f"{s['mean_final_dist_m']:>7.2f} "
            f"{s['mean_collisions']:>4.1f} "
            f"{s['mean_path_m']:>7.2f}"
        )

    print("\n=== 汇总 ===")
    overall = summarise(all_rows)
    print(
        f"总成功率：{overall['success_rate']:.0%}  "
        f"平均回充步数：{overall['mean_steps_to_dock']:.0f}  "
        f"平均碰撞：{overall['mean_collisions']:.1f}  "
        f"平均路径：{overall['mean_path_m']:.1f}m  "
        f"平均末距：{overall['mean_final_dist_m']:.2f}m",
        flush=True,
    )

    environment.close()
    print("\n回充测试结束。", flush=True)


if __name__ == "__main__":
    main()
