"""MuJoCo model for a robot vacuum in a 3-bedroom apartment (~10m x 8m).

Floor plan (top view, +x east, +y north, origin = SW corner):

    y=8  +----------------------------------------+
         |        BR1            |    BR2         |
         |     主卧 4x3.5        | 次卧 3.5x3.5   |
         |                      |                |
    y=4.5+   wall[0..3]   +      |  wall[5,6,7]   |
         |              door     |    door        |
         | ST  door  corridor    +   (to living)  |
         | 书房 1.5-2.5   x=3..4                  |
         | 3x3.5                                    |
    y=3.5+-----+                                   |
         |     |          LIVING 客厅 6x4.5        |
         |     |          (含充电桩 SE 角)         |
    y=0  +-----+-----------------------------------+
        x=0   3   4                            10

Exterior walls close the 10x8 rectangle. Interior walls separate BR1, BR2,
study, and living room, each with a 1m door opening so the 0.44m-diameter
robot can pass through. The corridor (x in [3,4], y in [0,4.5]) is open and
links all rooms.
"""

from __future__ import annotations

import mujoco

# Collision bitmasks (unchanged from the single-room version).
FLOOR_MASK = "1"
OBSTACLE_MASK = "2"
CHASSIS_COLLIDE = f'contype="{FLOOR_MASK}" conaffinity="{FLOOR_MASK}"'
WHEEL_COLLIDE = f'contype="{OBSTACLE_MASK}" conaffinity="3"'
OBSTACLE_COLLIDE = f'contype="{OBSTACLE_MASK}" conaffinity="{OBSTACLE_MASK}"'

# Apartment extent: x in [0, ROOM_W], y in [0, ROOM_H].
ROOM_W = 10.0
ROOM_H = 8.0
ROOM_BOUNDS = ((0.0, ROOM_W), (0.0, ROOM_H))
ROOM_CENTER = (ROOM_W / 2.0, ROOM_H / 2.0)
# Kept for backward-compat; use the larger half-extent so normalised
# dock/ray offsets stay within [-1, 1].
ROOM_HALF_SIZE = max(ROOM_W, ROOM_H) / 2.0

MAX_DIRT = 16
WALL_THICKNESS = 0.10
WALL_HEIGHT = 0.35

# Charging dock in the SE corner of the living room, against the walls.
DOCK_POSITION = (ROOM_W - 0.6, 0.6)

# All wall segments as (x1, y1, x2, y2). DOOR OPENINGS ARE ALREADY REMOVED —
# each listed segment is solid wall, never an opening. This same list drives
# both the MuJoCo XML generation (visual + physical obstacles) and the env's
# lidar raycaster, so what the robot sees matches what it physically collides.
WALLS: tuple[tuple[float, float, float, float], ...] = (
    # --- Exterior walls (closed loop, full perimeter) ---
    (0.0, 0.0, ROOM_W, 0.0),        # south exterior
    (ROOM_W, 0.0, ROOM_W, ROOM_H),  # east exterior
    (ROOM_W, ROOM_H, 0.0, ROOM_H),  # north exterior
    (0.0, ROOM_H, 0.0, 0.0),        # west exterior

    # --- BR1 (主卧) south wall at y=4.5: solid x in [0,3], door x in [3,4] ---
    (0.0, 4.5, 3.0, 4.5),
    # --- BR1 east wall at x=4 separating BR1 from corridor, y in [4.5,8] ---
    (4.0, 4.5, 4.0, 8.0),

    # --- BR2 (次卧) south wall at y=4.5: solid x in [6.5,7.5] and [8.5,10] ---
    (6.5, 4.5, 7.5, 4.5),
    (8.5, 4.5, 10.0, 4.5),
    # --- BR2 west wall at x=6.5 separating BR2 from living room, y in [4.5,8] ---
    (6.5, 4.5, 6.5, 8.0),

    # --- Study (书房) north wall at y=3.5 separating study from BR1, x in [0,3] ---
    (0.0, 3.5, 3.0, 3.5),
    # --- Study east wall at x=3: solid y in [0,1.5] and [2.5,3.5], door y in [1.5,2.5] ---
    (3.0, 0.0, 3.0, 1.5),
    (3.0, 2.5, 3.0, 3.5),
)

# Door openings (documentation only — already absent from WALLS).
DOORS: tuple[tuple[float, float, float, float], ...] = (
    (3.0, 4.5, 4.0, 4.5),    # BR1 door (corridor <-> BR1)
    (7.5, 4.5, 8.5, 4.5),    # BR2 door (living room <-> BR2)
    (3.0, 1.5, 3.0, 2.5),    # Study door (study <-> corridor)
    (4.0, 4.5, 6.5, 4.5),    # Corridor <-> BR1-BR2 open archway (no wall at all)
)

# Furniture as (cx, cy, half_x, half_y, name). Solid, blocks wheels.
# Placed clear of door openings and the dock (DOCK at (9.4, 0.6)).
FURNITURE_AABBS: tuple[tuple[float, float, float, float, str], ...] = (
    # BR1: bed + wardrobe
    (1.5, 6.5, 1.2, 0.7, "bed"),         # bed against north wall
    (3.3, 5.2, 0.4, 0.5, "wardrobe1"),
    # BR2: bed + wardrobe
    (8.5, 6.5, 1.0, 0.7, "bed2"),
    (7.1, 5.2, 0.4, 0.5, "wardrobe2"),
    # Study: desk + bookshelf
    (1.2, 2.7, 0.8, 0.35, "desk"),
    (2.4, 0.8, 0.4, 0.5, "bookshelf"),
    # Living room: sofa + coffee table + TV cabinet
    (5.5, 1.0, 0.8, 0.4, "sofa"),
    (6.5, 2.5, 0.6, 0.3, "coffee_table"),
    (9.2, 3.0, 0.5, 0.2, "tv_cabinet"),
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


def _wall_box_xml(name: str, x1: float, y1: float, x2: float, y2: float) -> str:
    """Thin box geom for a wall segment along (x1,y1) -> (x2,y2)."""
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    dx = abs(x2 - x1)
    dy = abs(y2 - y1)
    # Half-extents: thickness perpendicular, full length along the wall.
    hx = max(dx / 2.0, WALL_THICKNESS / 2.0)
    hy = max(dy / 2.0, WALL_THICKNESS / 2.0)
    return (
        f'        <geom name="{name}" type="box" '
        f'pos="{cx:.3f} {cy:.3f} {WALL_HEIGHT / 2:.3f}" '
        f'size="{hx:.3f} {hy:.3f} {WALL_HEIGHT / 2:.3f}" rgba=".9 .9 .9 1" '
        f'{OBSTACLE_COLLIDE}/>'
    )


def _walls_xml() -> str:
    return "\n".join(
        _wall_box_xml(f"wall_{i}", x1, y1, x2, y2)
        for i, (x1, y1, x2, y2) in enumerate(WALLS)
    )


def _furniture_xml() -> str:
    lines = []
    for cx, cy, hx, hy, name in FURNITURE_AABBS:
        h = 0.25  # uniform furniture height; visual difference is footprint only
        lines.append(
            f'        <geom name="{name}" type="box" '
            f'pos="{cx:.3f} {cy:.3f} {h:.3f}" '
            f'size="{hx:.3f} {hy:.3f} {h:.3f}" rgba=".45 .28 .12 1" {OBSTACLE_COLLIDE}/>'
        )
    return "\n".join(lines)


VACUUM_XML = f"""
<mujoco model="vacuum_apartment">
    <compiler angle="degree" coordinate="local"/>
    <option integrator="RK4" timestep="0.01" gravity="0 0 -9.81"/>

    <worldbody>
        <geom name="floor" type="plane" size="0 0 .05" rgba="0.82 0.78 0.67 1"
              friction="1.2 0.005 0.0001" contype="{FLOOR_MASK}" conaffinity="3"/>
        <light directional="true" diffuse=".8 .8 .8" pos="5 4 8" dir="0 0 -1"/>

{_walls_xml()}

{_furniture_xml()}

        <!-- Charging dock: visible but non-colliding. -->
        <body name="dock" mocap="true" pos="{DOCK_POSITION[0]} {DOCK_POSITION[1]} .01">
            <geom name="dock_geom" type="box" size=".25 .16 .02" rgba=".1 .35 .95 1"
                  contype="0" conaffinity="0"/>
        </body>

        {_dirt_xml()}

        <body name="vacuum_body" pos="{DOCK_POSITION[0]} {DOCK_POSITION[1]} .08">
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
