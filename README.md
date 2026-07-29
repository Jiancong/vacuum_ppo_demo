# 虚拟扫地机器人强化学习环境

MuJoCo 三室一厅户型里的圆形扫地机器人要避开外墙、内墙和家具、穿过门洞、清除随机灰尘、管理电量，并在完成任务后返回充电桩。环境采用统一的离散动作，因此可直接比较 PPO、DQN 与 A2C。

## 户型

10m × 8m 的三室一厅：主卧、次卧、书房、客厅，由内墙分隔，每间房有一个 1m 宽门洞连接走廊，机器人（直径 0.44m）可双向通行。充电桩位于客厅东南角靠墙位置。所有外墙和内墙都是真实物理几何体，雷达也对这些墙线段做精确求交，所以机器人穿过门洞时看到的雷达读数会真实地反映"前方通畅 / 左右是墙"。户型定义在 `vacuum_model.py` 的 `WALLS` / `DOORS` / `FURNITURE_AABBS`，需要改格局直接改这几个常量即可。

家具摆放有硬约束：靠墙缝要么 **贴死**（缝 < 0.30m，进不去），要么留出 **≥ 0.70m 可掉头通道**；禁止 `[0.30, 0.70)` 的「棺材缝」——进得去但转不过身。`make_vacuum_model()` 会跑 `assert_no_narrow_traps()`，违规直接报错。

## 动作和任务

| 动作 | 效果 |
| --- | --- |
| `0` 前进 | 双轮驱动，受到墙体和家具的真实物理碰撞限制 |
| `1` 左转 / `2` 右转 | 原地转向 |
| `3` 吸尘 | 清除清扫半径内的灰尘 |
| `4` 休眠 | 停止移动；仅在充电桩上补充电量 |
| `5` 返回充电 | 高层回桩动作，自动朝充电桩行驶并保留碰撞物理 |

观测共 **53 维**：雷达、充电桩相对位置、电量、覆盖率、短距灰尘传感、碰撞/卡住标志、已访问地图，以及 4 维通道特征（左右通道宽度、前方净距、是否过窄、是否死胡同——由左/前/右雷达启发式算出）。`is_dead_end` / `is_narrow` 只表示**难掉头**，不表示没灰；真实死角往往积灰更多，因此灰尘生成也偏向墙边/家具边。观测维数变更后需**重新训练**。每回合随机生成 **4–6 个灰尘**；**灰尘全部清完后本局立即结束并重开新局**（回桩仍有额外奖励，但不再作为重开条件）。碰撞只扣分不立即结束回合。

## 训练

```powershell
python -m pip install -r requirements.txt
python train.py --algorithm ppo --timesteps 500000 --seed 42
python train.py --algorithm dqn --timesteps 500000 --seed 42
python train.py --algorithm a2c --timesteps 500000 --seed 42
```

户型从单房间（6×6m）改成三室一厅（10×8m），房间更大、拓扑更复杂，建议把训练步数从原来的 20 万提到 **50 万**，PPO/DQN 训练时间约 20–40 分钟。

每次训练分别保存到 `artifacts/{algorithm}_vacuum/`，其中包含策略、观测归一化统计和算法元数据。使用同一随机种子、相同训练步数，并对每个算法运行多个种子，才是公平的比较方式。

## 训练可视化

训练默认不直接渲染 MuJoCo 窗口，因为逐帧渲染会显著降低采样速度。训练曲线会保存到 `runs/`，可在另一个终端启动 TensorBoard：

```powershell
python -m pip install -r requirements.txt
python train.py --algorithm ppo --timesteps 500000 --progress-bar
python -m tensorboard.main --logdir runs
```

浏览器打开 TensorBoard 显示的地址（通常是 `http://localhost:6006`），即可比较 `rollout/ep_rew_mean`、回合长度和不同算法的训练曲线。

可视化已训练策略（面板右下角有半透明感知地图）：

```powershell
python evaluate.py --model artifacts/ppo_vacuum/policy.zip
```

右下角小地图是一个**在线增量构建**的占据栅格图：每个回合开始时是**完全空白**的，机器人一边走一边用 8 路雷达扫描、把光束穿过的格子标成"已探测的空地"（淡绿）、把光束打到障碍物的格子标成"障碍物"（棕）；机器人实际走过的格子会再叠加成深绿；充电桩始终显示为蓝；只有进入过灰尘传感范围（1.6m）的灰尘才会显示为黄色，没扫过传感器的灰尘一开始是看不见的。地图浮动在户型东侧外侧（不在 playground 里），俯视相机下正好落在窗口的右下角。户型和小地图四边都标了方位：**↑北(+y) →东(+x) ↓南 ←西**（红/黄/蓝/绿箭头）。

机器人本体周围还会实时画出两条传感器范围：8 条**雷达光束**从车体射出到各自打到障碍物的落点（青色=通畅、红色=被近距障碍挡住）；外圈一圈**黄色轮廓**表示灰尘传感器范围（默认 1.6m），且会像雷达一样被墙/家具裁切——隔墙的灰尘看不见。不需要时可分别加 `--no-map` 或 `--no-lidar`。

### 低电自动回充（评估器内置）

评估演示不是「扫完即结束」：面板标题左侧会显示当前阶段 `[CLEANING]` / `[RETURNING]` / `[CHARGING]`，并在电量低时自动走完整套回充流程，无需训练策略学会主动回桩：

- 电量 **< 20%** 且不在桩上 → 强制 `返回充电`，进入 **`[RETURNING]`** 阶段；
- 一旦上桩且电量 **< 80%** → 强制 `休眠` 原地充电，进入 **`[CHARGING]`** 阶段；
- 充到 **≥ 80%** → 恢复 `清扫`，继续未完成的清扫任务。

每局结束时的日志会输出 `dock_events`（上桩次数）和 `charge_events`（完整充电次数）。阈值由 `evaluate.py` 顶部的 `LOW_BATTERY_THRESHOLD` / `CHARGE_RESUME_TARGET` 控制。

## 回充专项测试

电量低于 20% 时自动回桩充电的单 case（不依赖已训策略）：

```powershell
python test_low_battery_dock.py
python test_low_battery_dock.py --viewer
```

流程：客厅空旷点出发，电量已 <20% → 强制 `返回充电` → 上桩后 `休眠` 充电到 50%。环境开关 `auto_dock_below=0.20` 保证低电时动作被覆盖为回充。

多起点压力测试（需要已训策略）仍可用：

```powershell
python test_docking.py --model artifacts/ppo_vacuum/policy.zip
python test_docking.py --model artifacts/ppo_vacuum/policy.zip --trials 10 --max-steps 400 --battery 0.20
```

## 主要文件

- `vacuum_model.py`：三室一厅户型（外墙/内墙/门洞/家具/充电桩/灰尘/机器人）MuJoCo 模型，以及 `WALLS`/`DOORS`/`ROOM_BOUNDS` 数据结构供雷达求交使用。
- `vacuum_cleaning_env.py`：离散 Gymnasium 环境、电量与清扫奖励逻辑、基于墙线段的雷达求交。
- `train.py`：PPO、DQN、A2C 统一训练入口。
- `evaluate.py`：MuJoCo viewer 策略评估（含小地图、雷达光束、灰尘传感圈）。
- `test_docking.py`：从多个起点测试低电量回充成功率。

旧的 `car_goal_env.py`、`simple_car.py` 与 `ros2_ws/` 保留为目标导航与 ROS 2 部署参考；它们不适用于新的高层扫地动作。
