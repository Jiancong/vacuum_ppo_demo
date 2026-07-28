"""MuJoCo model for a robot vacuum operating inside a furnished room."""

from __future__ import annotations

import mujoco

# Collision bitmasks:
#   1 = floor/chassis, 2 = wheels/obstacles
# Chassis touches only the floor (keeps the body upright).
# Drive wheels touch both floor and furniture/walls.
FLOOR_MASK = "1"
OBSTACLE_MASK = "2"
CHASSIS_COLLIDE = f'contype="{FLOOR_MASK}" conaffinity="{FLOOR_MASK}"'
WHEEL_COLLIDE = f'contype="{OBSTACLE_MASK}" conaffinity="3"'
OBSTACLE_COLLIDE = f'contype="{OBSTACLE_MASK}" conaffinity="{OBSTACLE_MASK}"'

ROOM_HALF_SIZE = 3.0
MAX_DIRT = 16
DOCK_POSITION = (-2.35, -2.25)
FURNITURE_AABBS = (
    (0.0, 0.2, 0.65, 0.40),  # Table
    (1.85, -1.2, 0.35, 0.75),  # Sofa
    (-1.25, 1.55, 0.55, 0.30),  # Cabinet
    (1.55, 1.65, 0.25, 0.55),  # Chair
)


def _dirt_xml() -> str:
    return "\n".join(
        f"""
        <body name="dirt_{index}" mocap="true" pos="10 10 -1">
            <geom name="dirt_geom_{index}" type="cylinder" size="0.055 0.003"
                  rgba="0.25 0.18 0.08 1" contype="0" conaffinity="0"/>
        </body>"""
        for index in range(MAX_DIRT)
    )


VACUUM_XML = f"""
<mujoco model="vacuum_room">
    <compiler angle="degree" coordinate="local"/>
    <option integrator="RK4" timestep="0.01" gravity="0 0 -9.81"/>

    <worldbody>
        <geom name="floor" type="plane" size="0 0 .05" rgba="0.82 0.78 0.67 1"
              friction="1.2 0.005 0.0001" contype="{FLOOR_MASK}" conaffinity="3"/>
        <light directional="true" diffuse=".8 .8 .8" pos="0 0 5" dir="0 0 -1"/>

        <!-- Four physical walls form the room boundary. -->
        <geom name="wall_north" type="box" pos="0 3.05 .35" size="3.1 .05 .35" rgba=".9 .9 .9 1"
              {OBSTACLE_COLLIDE}/>
        <geom name="wall_south" type="box" pos="0 -3.05 .35" size="3.1 .05 .35" rgba=".9 .9 .9 1"
              {OBSTACLE_COLLIDE}/>
        <geom name="wall_east" type="box" pos="3.05 0 .35" size=".05 3.1 .35" rgba=".9 .9 .9 1"
              {OBSTACLE_COLLIDE}/>
        <geom name="wall_west" type="box" pos="-3.05 0 .35" size=".05 3.1 .35" rgba=".9 .9 .9 1"
              {OBSTACLE_COLLIDE}/>

        <!-- Fixed furniture is solid and blocks the robot wheels. -->
        <geom name="table" type="box" pos="0 .2 .25" size=".65 .4 .25" rgba=".45 .28 .12 1"
              {OBSTACLE_COLLIDE}/>
        <geom name="sofa" type="box" pos="1.85 -1.2 .3" size=".35 .75 .3" rgba=".2 .35 .65 1"
              {OBSTACLE_COLLIDE}/>
        <geom name="cabinet" type="box" pos="-1.25 1.55 .35" size=".55 .3 .35" rgba=".35 .22 .12 1"
              {OBSTACLE_COLLIDE}/>
        <geom name="chair" type="box" pos="1.55 1.65 .25" size=".25 .55 .25" rgba=".55 .36 .18 1"
              {OBSTACLE_COLLIDE}/>

        <!-- The charging dock is visible but non-colliding. -->
        <body name="dock" mocap="true" pos="-2.35 -2.25 .01">
            <geom name="dock_geom" type="box" size=".25 .16 .02" rgba=".1 .35 .95 1"
                  contype="0" conaffinity="0"/>
        </body>

        {_dirt_xml()}

        <body name="vacuum_body" pos="-2.35 -2.25 .08">
            <freejoint name="root"/>
            <geom name="vacuum_chassis" type="cylinder" size=".22 .06" rgba=".15 .75 .35 1" mass="1.2"
                  friction="0.4 0.001 0.0001" {CHASSIS_COLLIDE}/>
            <body name="left_wheel" pos="0 .22 0">
                <joint name="left_wheel_joint" type="hinge" axis="0 1 0" limited="false" damping=".01"/>
                <geom name="left_wheel_geom" type="cylinder" size=".08 .025" euler="90 0 0"
                      rgba=".08 .08 .08 1" mass=".15" friction="1.2 .005 .0001" {WHEEL_COLLIDE}/>
            </body>
            <body name="right_wheel" pos="0 -.22 0">
                <joint name="right_wheel_joint" type="hinge" axis="0 1 0" limited="false" damping=".01"/>
                <geom name="right_wheel_geom" type="cylinder" size=".08 .025" euler="90 0 0"
                      rgba=".08 .08 .08 1" mass=".15" friction="1.2 .005 .0001" {WHEEL_COLLIDE}/>
            </body>
        </body>
    </worldbody>

    <actuator>
        <velocity name="left_motor" joint="left_wheel_joint" kv="1"
                  ctrllimited="true" ctrlrange="-8 8" forcelimited="true" forcerange="-1 1"/>
        <velocity name="right_motor" joint="right_wheel_joint" kv="1"
                  ctrllimited="true" ctrlrange="-8 8" forcelimited="true" forcerange="-1 1"/>
    </actuator>
</mujoco>
"""


def make_vacuum_model() -> mujoco.MjModel:
    """Build an isolated mutable model for one environment instance."""
    return mujoco.MjModel.from_xml_string(VACUUM_XML)
