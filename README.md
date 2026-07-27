# 强化学习目标导航小车

这个项目分为三个层次：

1. `simple_car.py`：鼠标遥控的 MuJoCo 演示。按住左键前进，鼠标左右移动转向。
2. `car_goal_env.py` + `train.py`：在随机目标点上训练 SAC 强化学习策略。
3. `ros2_ws/src/car_rl_bridge`：在树莓派上把策略接到标准 ROS 2 `/odom` 与 `/cmd_vel` 接口。

## 本机训练

```powershell
python -m pip install -r requirements.txt
python train.py --timesteps 200000
python evaluate.py
```

训练输出在 `artifacts/sac_car/`，其中 `policy.zip` 和 `vecnormalize.pkl` 必须一起部署。

环境的动作是归一化左右轮速度，观测是目标在车体坐标系内的位置、车体线速度与偏航角速度。奖励来自接近目标的距离增益；到达目标、离开区域或超时将结束回合。

当前模型采用固定摩擦、质量和电机响应。为提高 sim-to-real 成功率，下一步应在 `CarGoalEnv.reset()` 随机化这些物理参数，并为观测加入编码器/IMU 噪声和通信延迟。

## 树莓派 ROS 2 部署

树莓派需要运行 Ubuntu 与对应版本的 ROS 2，并已安装 `numpy`、`gymnasium`、`stable-baselines3` 及其 PyTorch 依赖。复制训练生成的 `artifacts/sac_car/` 到树莓派，并修改 `config/policy_params.yaml` 中的绝对路径。

```bash
cd ~/car_rl/ros2_ws
colcon build --packages-select car_rl_bridge
source install/setup.bash
ros2 launch car_rl_bridge policy_node.launch.py
```

节点订阅 `/odom`（`nav_msgs/Odometry`）并发布 `/cmd_vel`（`geometry_msgs/Twist`）。底盘控制器必须自行负责：

- 将 `/cmd_vel` 转换为 H 桥/PWM 或发送给 ESP32/STM32；
- 从编码器和 IMU 融合并发布 `/odom`；
- 在命令超时、通信异常或急停时使电机断能。

未确定电机驱动器和编码器前，本项目不提供 GPIO/串口驱动。首次接车务必抬空轮子测试方向，再以低速、封闭区域和物理急停进行测试；`left_wheel_sign` 与 `right_wheel_sign` 用于校正电机方向。
