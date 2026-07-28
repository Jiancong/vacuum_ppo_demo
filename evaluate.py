"""Visualize a trained PPO, DQN, or A2C robot-vacuum policy."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import mujoco.viewer
from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from vacuum_cleaning_env import (
    OBSTACLE_CLEARANCE_M,
    RAY_LABELS,
    VacuumAction,
    VacuumCleaningEnv,
)

ACTION_NAMES = {
    int(VacuumAction.FORWARD): "前进",
    int(VacuumAction.TURN_LEFT): "左转",
    int(VacuumAction.TURN_RIGHT): "右转",
    int(VacuumAction.VACUUM): "吸尘",
    int(VacuumAction.SLEEP): "休眠",
    int(VacuumAction.RETURN_TO_CHARGE): "回充",
}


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


def run_episode(
    *,
    environment,
    model,
    vacuum_env: VacuumCleaningEnv,
    max_steps: int,
    debug: bool,
    debug_all: bool,
    viewer=None,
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

    print(f"\n===== 第 {episode} 回合开始 =====", flush=True)
    for step in range(max_steps):
        if viewer is not None and not viewer.is_running():
            break
        action, _ = model.predict(observation, deterministic=True)
        action_id = int(action[0])
        observation, _, done, info = environment.step(action)
        metrics = info[0]
        executed_id = int(metrics.get("action", action_id))
        action_counts[ACTION_NAMES[executed_id]] += 1
        cleaned_total += int(metrics.get("cleaned", 0))

        if metrics["collision"]:
            collision_count += 1
        if metrics.get("escape_assist"):
            escape_count += 1
        if metrics.get("stuck"):
            stuck_count += 1
            stuck_run += 1
        else:
            stuck_run = 0

        hint = vacuum_env.avoidance_hint()
        if viewer is not None:
            overlay_extra = ""
            if metrics["collision"] or metrics.get("stuck") or metrics.get("escape_assist"):
                overlay_extra = f" | {hint['reason'][:40]}"
            viewer.set_texts(
                (
                    None,
                    None,
                    f"Robot vacuum (ep {episode})",
                    (
                        f"Battery {metrics['battery']:.0%} | "
                        f"Coverage {metrics['coverage']:.0%} | "
                        f"Action {ACTION_NAMES[executed_id]}"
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
                f"step={step} action={ACTION_NAMES[executed_id]} "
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
        "cleaned": cleaned_total,
        "collisions": collision_count,
        "stuck_events": stuck_count,
        "escape_assists": escape_count,
        "actions": dict(action_counts),
    }
    print(
        f"第 {episode} 回合结束："
        f"coverage={summary['coverage']:.0%}, "
        f"battery={summary['battery']:.0%}, "
        f"on_dock={summary['on_dock']}, "
        f"cleaned={summary['cleaned']}, "
        f"collisions={summary['collisions']}, "
        f"stuck_events={summary['stuck_events']}, "
        f"escape_assists={summary['escape_assists']}",
        flush=True,
    )
    print("动作统计：", summary["actions"], flush=True)
    if summary["on_dock"]:
        print("成功回桩/在充电桩上。", flush=True)
    elif summary["coverage"] <= 0.10:
        print(
            "提示：覆盖率很低。若策略反复顶障碍物，需要重新训练；"
            "当前环境已在卡住时自动执行「后退+大角度转向」脱困。",
            flush=True,
        )
    return summary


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
        default=1,
        help="Number of episodes to play (default 1). Use 0 with viewer to loop until closed.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without MuJoCo viewer (avoids Windows OpenGL segfault on exit).",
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

    # Headless mode: finish all episodes and exit cleanly without OpenGL.
    if args.headless:
        print("无界面评估（避免 Windows 上 MuJoCo viewer 段错误）。", flush=True)
        n_episodes = max(args.episodes, 1)
        for episode in range(1, n_episodes + 1):
            run_episode(
                environment=environment,
                model=model,
                vacuum_env=vacuum_env,
                max_steps=args.max_steps,
                debug=debug,
                debug_all=args.debug_all,
                viewer=None,
                episode=episode,
            )
        environment.close()
        print("评估结束。", flush=True)
        return

    print("扫地策略评估中：关闭窗口结束。", flush=True)
    if debug:
        print(
            "碰撞/卡住时会打印雷达、接触与避障建议；"
            "卡住时环境会自动「后退+大角度转向」。"
            "推荐加 --headless 避免退出时段错误。",
            flush=True,
        )

    viewer = mujoco.viewer.launch_passive(vacuum_env.model, vacuum_env.data)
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
