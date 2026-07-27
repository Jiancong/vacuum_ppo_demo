"""Visualize a trained SAC car policy in the MuJoCo viewer."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco.viewer
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from car_goal_env import CarGoalEnv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("artifacts/sac_car/policy.zip"))
    parser.add_argument(
        "--normalization",
        type=Path,
        default=Path("artifacts/sac_car/vecnormalize.pkl"),
    )
    args = parser.parse_args()

    environment = DummyVecEnv([CarGoalEnv])
    environment = VecNormalize.load(args.normalization, environment)
    environment.training = False
    environment.norm_reward = False
    model = SAC.load(args.model, env=environment)
    observation = environment.reset()
    car_env = environment.venv.envs[0]

    with mujoco.viewer.launch_passive(car_env.model, car_env.data) as viewer:
        print("策略评估中：关闭窗口结束。")
        while viewer.is_running():
            action, _ = model.predict(observation, deterministic=True)
            observation, _, _, _ = environment.step(action)
            viewer.sync()
            time.sleep(car_env.model.opt.timestep * car_env.action_repeat)

    environment.close()


if __name__ == "__main__":
    main()
