"""Train a SAC policy that drives the MuJoCo car to random targets."""

from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import SAC
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from car_goal_env import CarGoalEnv


def make_env() -> Monitor:
    return Monitor(CarGoalEnv())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/sac_car"))
    args = parser.parse_args()

    check_env(CarGoalEnv(), warn=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    environment = DummyVecEnv([make_env])
    environment = VecNormalize(environment, norm_obs=True, norm_reward=False, clip_obs=10.0)
    model = SAC(
        "MlpPolicy",
        environment,
        learning_rate=3e-4,
        buffer_size=100_000,
        batch_size=256,
        learning_starts=2_000,
        gamma=0.99,
        tau=0.005,
        verbose=1,
    )
    model.learn(total_timesteps=args.timesteps)
    model.save(args.output_dir / "policy")
    environment.save(args.output_dir / "vecnormalize.pkl")
    environment.close()


if __name__ == "__main__":
    main()
