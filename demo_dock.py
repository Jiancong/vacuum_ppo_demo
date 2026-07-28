"""Headless demo: clear dirt, then RETURN_TO_CHARGE until on dock.

Avoids MuJoCo viewer segfaults on Windows. Use this to verify docking works.
"""

from __future__ import annotations

import math

from vacuum_cleaning_env import VacuumAction, VacuumCleaningEnv


def main() -> None:
    env = VacuumCleaningEnv()
    obs, info = env.reset(seed=7)
    print(
        f"start pos=({info['position'][0]:+.2f},{info['position'][1]:+.2f}) "
        f"battery={info['battery']:.0%} remaining_dirt={info['remaining_dirt']}"
    )

    # Phase 1: greedy navigate to nearest dirt until all cleaned.
    for step in range(600):
        if not env.active_dirt[: env.episode_dirt_count].any():
            print(f"all dirt cleaned at step {step}")
            break
        offset = env._nearest_dirt_offset()
        target = math.atan2(offset[1], offset[0])
        err = env._wrap_angle(target - env._yaw())
        if abs(err) > 0.35:
            action = VacuumAction.TURN_LEFT if err > 0 else VacuumAction.TURN_RIGHT
        else:
            action = VacuumAction.FORWARD
        obs, _, term, trunc, info = env.step(int(action))
        if step % 50 == 0:
            print(
                f"[clean] step={step} cleaned_total={env.episode_dirt_count - info['remaining_dirt']} "
                f"pos=({info['position'][0]:+.2f},{info['position'][1]:+.2f}) "
                f"Δyaw={info['yaw_delta_deg']:+.0f}° escape={info['escape_assist']}"
            )
        if term or trunc:
            break

    # Phase 2: return to charge.
    print("开始回桩…")
    for step in range(400):
        obs, _, term, trunc, info = env.step(int(VacuumAction.RETURN_TO_CHARGE))
        if step % 25 == 0 or info["on_dock"] or term:
            print(
                f"[dock] step={step} pos=({info['position'][0]:+.2f},{info['position'][1]:+.2f}) "
                f"battery={info['battery']:.0%} on_dock={info['on_dock']} "
                f"Δyaw={info['yaw_delta_deg']:+.0f}°"
            )
        if info["on_dock"]:
            # Charge a few SLEEP steps on the dock.
            for _ in range(8):
                obs, _, _, _, info = env.step(int(VacuumAction.SLEEP))
            print(
                f"回桩成功并充电: battery={info['battery']:.0%} on_dock={info['on_dock']}"
            )
            break
        if term or trunc:
            print("回桩失败：回合结束仍未到桩。")
            break
    else:
        print("回桩失败：超过步数限制。")

    env.close()
    print("demo 结束（无界面，无段错误）。")


if __name__ == "__main__":
    main()
