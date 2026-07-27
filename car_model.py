"""Shared MuJoCo model for simulation, training, and policy evaluation."""

import mujoco


OBSTACLE_AABBS = (
    (-0.8, 0.6, 0.25, 0.25),
    (0.7, -0.6, 0.30, 0.20),
    (1.2, 0.8, 0.20, 0.35),
    (-1.4, -0.8, 0.25, 0.30),
    (0.0, 1.5, 0.45, 0.12),
)


CAR_XML = """
<mujoco model="simple_car">
    <compiler angle="degree" coordinate="local"/>
    <option integrator="RK4" timestep="0.01" gravity="0 0 -9.81"/>

    <worldbody>
        <geom name="floor" type="plane" size="0 0 .05"
              rgba="0.8 0.8 0.8 1" friction="1.2 0.005 0.0001"/>
        <light directional="true" diffuse=".8 .8 .8" specular=".2 .2 .2"
               pos="0 0 5" dir="0 0 -1"/>

        <!-- Static obstacles: they collide with the car and cannot be pushed. -->
        <geom name="obstacle_1" type="box" pos="-0.8 0.6 0.2" size="0.25 0.25 0.2"
              rgba="0.8 0.25 0.1 1" friction="1.2 0.005 0.0001"/>
        <geom name="obstacle_2" type="box" pos="0.7 -0.6 0.2" size="0.3 0.2 0.2"
              rgba="0.8 0.25 0.1 1" friction="1.2 0.005 0.0001"/>
        <geom name="obstacle_3" type="box" pos="1.2 0.8 0.2" size="0.2 0.35 0.2"
              rgba="0.8 0.25 0.1 1" friction="1.2 0.005 0.0001"/>
        <geom name="obstacle_4" type="box" pos="-1.4 -0.8 0.2" size="0.25 0.3 0.2"
              rgba="0.8 0.25 0.1 1" friction="1.2 0.005 0.0001"/>
        <geom name="obstacle_5" type="box" pos="0 1.5 0.2" size="0.45 0.12 0.2"
              rgba="0.8 0.25 0.1 1" friction="1.2 0.005 0.0001"/>

        <!-- The goal is visual only and is moved through data.mocap_pos. -->
        <body name="goal" mocap="true" pos="1 0 0.01">
            <geom name="goal_marker" type="cylinder" size="0.12 0.01"
                  rgba="1 0.2 0.1 0.8" contype="0" conaffinity="0"/>
        </body>

        <body name="car_body" pos="0 0 0.08">
            <freejoint name="root"/>
            <geom name="chassis" type="box" size="0.2 0.15 0.05"
                  rgba="0 0.7 0 1" mass="1.0"/>

            <body name="left_wheel" pos="0.1 0.17 0">
                <joint name="left_wheel_joint" type="hinge" axis="0 1 0"
                       limited="false" damping="0.01"/>
                <geom name="left_wheel_geom" type="cylinder" size="0.08 0.02"
                      euler="90 0 0" rgba="0.1 0.1 0.1 1" mass="0.2"
                      friction="1.2 0.005 0.0001"/>
            </body>

            <body name="right_wheel" pos="0.1 -0.17 0">
                <joint name="right_wheel_joint" type="hinge" axis="0 1 0"
                       limited="false" damping="0.01"/>
                <geom name="right_wheel_geom" type="cylinder" size="0.08 0.02"
                      euler="90 0 0" rgba="0.1 0.1 0.1 1" mass="0.2"
                      friction="1.2 0.005 0.0001"/>
            </body>
        </body>
    </worldbody>

    <actuator>
        <velocity name="left_motor" joint="left_wheel_joint" kv="1.0"
                  ctrllimited="true" ctrlrange="-8 8"
                  forcelimited="true" forcerange="-0.5 0.5"/>
        <velocity name="right_motor" joint="right_wheel_joint" kv="1.0"
                  ctrllimited="true" ctrlrange="-8 8"
                  forcelimited="true" forcerange="-0.5 0.5"/>
    </actuator>
</mujoco>
"""


def make_model() -> mujoco.MjModel:
    """Build a fresh model so environments do not share mutable state."""
    return mujoco.MjModel.from_xml_string(CAR_XML)
