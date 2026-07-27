"""Visualize a trained PPO, DQN, or A2C robot-vacuum policy."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import mujoco.viewer
from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from vacuum_cleaning_env import VacuumAction, VacuumCleaningEnv

ACTION_NAMES = {
    int(VacuumAction.FORWARD): "前进",
    int(VacuumAction.TURN_LEFT): "左转",
    int(VacuumAction.TURN_RIGHT): "右转",
    int(VacuumAction.VACUUM): "吸尘",
    int(VacuumAction.SLEEP): "休眠",
    int(VacuumAction.RETURN_TO_CHARGE): "回充",
}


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
    args = parser.parse_args()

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
    observation = environment.reset()
    vacuum_env = environment.venv.envs[0]
    action_counts: Counter[str] = Counter()
    cleaned_total = 0

    viewer = mujoco.viewer.launch_passive(vacuum_env.model, vacuum_env.data)
    try:
        print("扫地策略评估中：关闭窗口结束。")
        for step in range(args.max_steps):
            if not viewer.is_running():
                break
            action, _ = model.predict(observation, deterministic=True)
            action_id = int(action[0])
            action_counts[ACTION_NAMES[action_id]] += 1
            observation, _, done, info = environment.step(action)
            metrics = info[0]
            cleaned_total += int(metrics.get("cleaned", 0))
            viewer.set_texts(
                (
                    None,
                    None,
                    "Robot vacuum",
                    (
                        f"Battery {metrics['battery']:.0%} | "
                        f"Coverage {metrics['coverage']:.0%} | "
                        f"Action {ACTION_NAMES[action_id]}"
                    ),
                )
            )
            viewer.sync()
            time.sleep(vacuum_env.model.opt.timestep * vacuum_env.action_repeat)
            if done[0]:
                print(
                    "回合结束："
                    f"coverage={metrics['coverage']:.0%}, "
                    f"battery={metrics['battery']:.0%}, "
                    f"on_dock={metrics['on_dock']}, "
                    f"cleaned={cleaned_total}, "
                    f"collision={metrics['collision']}"
                )
                print("动作统计：", dict(action_counts))
                if metrics["coverage"] <= 0.0 and metrics["on_dock"]:
                    print(
                        "提示：策略几乎一直停在充电桩附近，没有去清扫。"
                        "这是局部最优；可增加训练步数，或对比 DQN/A2C。"
                    )
                break
            if step % 50 == 0:
                print(
                    f"step={step} action={ACTION_NAMES[action_id]} "
                    f"coverage={metrics['coverage']:.0%} battery={metrics['battery']:.0%}"
                )
    finally:
        # Close the viewer first. On Windows, tearing down OpenGL after Python
        # garbage collection often causes a segmentation fault.
        try:
            viewer.close()
        except Exception:
            pass
        time.sleep(0.1)
        environment.close()


if __name__ == "__main__":
    main()
