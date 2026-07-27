# 虚拟扫地机器人强化学习环境

MuJoCo 房间内的圆形扫地机器人要避开墙体与家具、清除随机灰尘、管理电量，并在完成任务后返回充电桩。环境采用统一的离散动作，因此可直接比较 PPO、DQN 与 A2C。

## 动作和任务

| 动作 | 效果 |
| --- | --- |
| `0` 前进 | 双轮驱动，受到墙体和家具的真实物理碰撞限制 |
| `1` 左转 / `2` 右转 | 原地转向 |
| `3` 吸尘 | 清除清扫半径内的灰尘 |
| `4` 休眠 | 停止移动；仅在充电桩上补充电量 |
| `5` 返回充电 | 高层回桩动作，自动朝充电桩行驶并保留碰撞物理 |

观测包含 8 个方向的障碍距离、最近灰尘与充电桩的车体相对位置、电量、剩余灰尘比例、停靠状态、速度与航向。默认每回合 4 个灰尘，第一颗生成在充电桩附近，便于策略先学会清扫；碰撞只扣分不立即结束回合。清扫灰尘是主奖励，停在充电桩却还有灰尘会受罚；清扫完成并回桩获得任务完成奖励。

## 训练

```powershell
python -m pip install -r requirements.txt
python train.py --algorithm ppo --timesteps 200000 --seed 42
python train.py --algorithm dqn --timesteps 200000 --seed 42
python train.py --algorithm a2c --timesteps 200000 --seed 42
```

每次训练分别保存到 `artifacts/{algorithm}_vacuum/`，其中包含策略、观测归一化统计和算法元数据。使用同一随机种子、相同训练步数，并对每个算法运行多个种子，才是公平的比较方式。

## 训练可视化

训练默认不直接渲染 MuJoCo 窗口，因为逐帧渲染会显著降低采样速度。训练曲线会保存到 `runs/`，可在另一个终端启动 TensorBoard：

```powershell
python -m pip install -r requirements.txt
python train.py --algorithm ppo --timesteps 200000 --progress-bar
python -m tensorboard.main --logdir runs
```

浏览器打开 TensorBoard 显示的地址（通常是 `http://localhost:6006`），即可比较 `rollout/ep_rew_mean`、回合长度和不同算法的训练曲线。

可视化已训练策略：

```powershell
python evaluate.py --model artifacts/ppo_vacuum/policy.zip
```

## 主要文件

- `vacuum_model.py`：房间、家具、充电桩、灰尘与扫地机器人 MuJoCo 模型。
- `vacuum_cleaning_env.py`：离散 Gymnasium 环境、电量与清扫奖励逻辑。
- `train.py`：PPO、DQN、A2C 统一训练入口。
- `evaluate.py`：MuJoCo viewer 策略评估。

旧的 `car_goal_env.py`、`simple_car.py` 与 `ros2_ws/` 保留为目标导航与 ROS 2 部署参考；它们不适用于新的高层扫地动作。
