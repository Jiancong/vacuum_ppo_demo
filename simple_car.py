import time
import glfw
import mujoco
import numpy as np

from car_model import make_model

# 2. 加载物理模型
model = make_model()
data = mujoco.MjData(model)

# 3. 创建支持鼠标输入的 MuJoCo 渲染窗口
if not glfw.init():
    raise RuntimeError("无法初始化 GLFW。")

window = glfw.create_window(1200, 800, "MuJoCo 鼠标小车", None, None)
if not window:
    glfw.terminate()
    raise RuntimeError("无法创建渲染窗口。")

glfw.make_context_current(window)
glfw.swap_interval(1)

camera = mujoco.MjvCamera()
camera.type = mujoco.mjtCamera.mjCAMERA_FREE
camera.lookat[:] = (0.0, 0.0, 0.0)
camera.distance = 1.5
camera.azimuth = 90
camera.elevation = -25

option = mujoco.MjvOption()
scene = mujoco.MjvScene(model, maxgeom=1_000)
context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)

FORWARD_SPEED = -5.0
MAX_STEERING = 3.0
print("按住左键前进；鼠标向左或向右移动即可转向；关闭窗口结束仿真。")

try:
    while not glfw.window_should_close(window):
        frame_start = time.perf_counter()
        glfw.poll_events()

        width, height = glfw.get_framebuffer_size(window)
        mouse_x, _ = glfw.get_cursor_pos(window)
        mouse_position = np.clip(mouse_x / max(width, 1), 0.0, 1.0)
        steering = (mouse_position - 0.5) * 2.0 * MAX_STEERING
        moving = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS

        if moving:
            # 鼠标居中时两轮同向前进；偏向一侧时由两轮速度差实现转向。
            data.ctrl[0] = FORWARD_SPEED + steering
            data.ctrl[1] = FORWARD_SPEED - steering
        else:
            data.ctrl[:] = 0.0

        mujoco.mj_step(model, data)

        viewport = mujoco.MjrRect(0, 0, width, height)
        mujoco.mjv_updateScene(
            model, data, option, None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene
        )
        mujoco.mjr_render(viewport, scene, context)
        mujoco.mjr_overlay(
            mujoco.mjtFont.mjFONT_NORMAL,
            mujoco.mjtGridPos.mjGRID_TOPLEFT,
            viewport,
            "鼠标控制",
            "按住左键前进；左右移动鼠标转向",
            context,
        )
        glfw.swap_buffers(window)

        elapsed = time.perf_counter() - frame_start
        time.sleep(max(0.0, model.opt.timestep - elapsed))
finally:
    glfw.destroy_window(window)
    glfw.terminate()
