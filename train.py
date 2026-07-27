"""Train PPO, DQN, or A2C on the discrete robot-vacuum environment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from vacuum_cleaning_env import VacuumCleaningEnv


def make_env(rank: int = 0, seed: int = 0) -> Monitor:
    def _init():
        env = VacuumCleaningEnv()
        env.reset(seed=seed + rank)
        return Monitor(env)
    return _init


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", choices=("ppo", "dqn", "a2c"), default="ppo")
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--tensorboard-log", type=Path, default=Path("runs"))
    parser.add_argument(
        "--progress-bar",
        action="store_true",
        help="Show a terminal progress bar (requires rich and tqdm).",
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=4,
        help="Number of parallel environments for training.",
    )
    parser.add_argument(
        "--eval-freq",
        type=int,
        default=20_000,
        help="Evaluate the policy every N steps per env and keep the best checkpoint.",
    )
    parser.add_argument(
        "--n-eval-episodes",
        type=int,
        default=3,
        help="Number of evaluation episodes used to pick the best checkpoint.",
    )
    args = parser.parse_args()

    check_env(VacuumCleaningEnv(), warn=True)
    if args.output_dir is None:
        args.output_dir = Path("artifacts") / f"{args.algorithm}_vacuum"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Multiple parallel environments for faster data collection.
    env_fns = [make_env(rank=i, seed=args.seed) for i in range(args.n_envs)]
    vec_env_cls = SubprocVecEnv if args.n_envs > 1 else DummyVecEnv
    environment = vec_env_cls(env_fns)
    # norm_reward stabilizes the value function: raw episode returns here span
    # roughly -200..+200, which otherwise blows up the value loss.
    environment = VecNormalize(environment, norm_obs=True, norm_reward=True, clip_obs=10.0)

    # Separate evaluation env (single, deterministic).
    eval_env = DummyVecEnv([make_env(rank=0, seed=args.seed + 10_000)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0)
    eval_env.obs_rms = environment.obs_rms
    eval_env.ret_rms = environment.ret_rms

    common = {
        "policy": "MlpPolicy",
        "env": environment,
        "seed": args.seed,
        "verbose": 1,
        "tensorboard_log": str(args.tensorboard_log),
    }
    if args.algorithm == "ppo":
        # n_steps is per-env; with 4 envs, 2048 per env = 8192 total per update.
        model = PPO(**common, learning_rate=3e-4, n_steps=2048, batch_size=256, n_epochs=10)
    elif args.algorithm == "dqn":
        model = DQN(
            **common,
            learning_rate=1e-4,
            buffer_size=50_000,
            learning_starts=1_000,
            batch_size=128,
        )
    else:
        model = A2C(**common, learning_rate=7e-4, n_steps=128)

    # Periodic checkpoints for resume/inspection.
    checkpoint_callback = CheckpointCallback(
        save_freq=max(args.eval_freq, 10_000),
        save_path=str(args.output_dir / "checkpoints"),
        save_replay_buffer=(args.algorithm == "dqn"),
        save_vecnormalize=True,
        name_prefix=f"{args.algorithm}_vacuum",
    )

    # Keep the best model found during training.
    best_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(args.output_dir / "best"),
        log_path=str(args.output_dir / "eval_results"),
        eval_freq=args.eval_freq,
        n_eval_episodes=args.n_eval_episodes,
        deterministic=True,
        render=False,
    )

    model.learn(
        total_timesteps=args.timesteps,
        tb_log_name=f"{args.algorithm}_vacuum",
        progress_bar=args.progress_bar,
        callback=[checkpoint_callback, best_callback],
    )

    model.save(args.output_dir / "policy")
    environment.save(args.output_dir / "vecnormalize.pkl")
    (args.output_dir / "metadata.json").write_text(
        json.dumps(
            {
                "algorithm": args.algorithm,
                "seed": args.seed,
                "timesteps": args.timesteps,
                "n_envs": args.n_envs,
                "eval_freq": args.eval_freq,
                "n_eval_episodes": args.n_eval_episodes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    eval_env.close()
    environment.close()


if __name__ == "__main__":
    main()
