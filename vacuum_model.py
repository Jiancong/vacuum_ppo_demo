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

# Robot diameter ≈ 0.44 m; keep at least this much free around every door so
# furniture can never seal a room shut. The padded keep-out is a rectangle
# spanning the door opening plus DOOR_CLEARANCE_M on each side.
ROBOT_DIAMETER = 0.44
DOOR_CLEARANCE_M = 0.55  # > robot diameter — path through each door stays open
# Furniture↔wall / furniture↔furniture gaps must be either sealed (too narrow
# to enter) or wide enough to enter *and turn around*. The forbidden band is
# the classic vacuum trap: "fits the body, cannot reverse out".
NARROW_GAP_MIN = 0.30          # gaps below this count as sealed (impassable)
NARROW_GAP_MAX = 0.70          # gaps in [MIN, MAX) are traps — forbidden
TURN_AISLE_M = NARROW_GAP_MAX  # passable aisle must be ≥ this

# Wall inner faces used by narrow-trap checks: exterior + key interior partitions.
# Each entry: (name, pos, vertical). Vertical ⇒ wall is x=pos; else y=pos.
_WALL_INNERS = (
    ("west", 0.0, True),
    ("east", ROOM_W, True),
    ("south", 0.0, False),
    ("north", ROOM_H, False),
    # Interior partitions (only the solid segments matter via span overlap below).
    ("br1_east", 4.0, True),       # BR1 / corridor at x=4, y in [4.5, 8]
    ("br2_west", 6.5, True),       # BR2 / living at x=6.5, y in [4.5, 8]
    ("study_east", 3.0, True),     # study / corridor at x=3, y in [0, 3.5]
    ("br1_south", 4.5, False),     # BR1 south at y=4.5, x in [0, 3]
    ("study_north", 3.5, False),   # study north at y=3.5, x in [0, 3]
)

# Furniture as (cx, cy, half_x, half_y, name). Solid, blocks wheels.
# Placement rule: flush to a wall OR leave ≥ TURN_AISLE_M — never a trap gap.
FURNITURE_AABBS: tuple[tuple[float, float, float, float, str], ...] = (
    # BR1: bed flush to north wall with a wide west aisle; wardrobe flush to west.
    (2.0, 7.35, 1.0, 0.55, "bed"),          # north face ≈ y=7.9, west edge x=1.0 (≥0.7m aisle)
    (0.40, 5.1, 0.35, 0.45, "wardrobe1"),   # flush west wall (left ≈ 0.05)
    # BR2: bed flush to north with ≥0.70m aisle from west partition; wardrobe flush east.
    (8.15, 7.30, 0.9, 0.55, "bed2"),        # west edge 7.25 (≥0.70 from x=6.5)
    (9.55, 5.5, 0.35, 0.45, "wardrobe2"),   # flush east wall (right ≈ 9.90)
    # Study: desk/bookshelf flush to west & south — aisle along the east door kept open.
    (0.55, 1.8, 0.45, 0.35, "desk"),        # flush west
    (0.55, 0.40, 0.55, 0.30, "bookshelf"),  # flush west+south (was trap gap 0.65m)
    # Living: sofa flush south; coffee table centered with clear aisles; TV flush east.
    (5.5, 0.50, 0.8, 0.35, "sofa"),         # flush south wall
    (6.5, 2.5, 0.55, 0.30, "coffee_table"),
    (9.55, 2.8, 0.35, 0.25, "tv_cabinet"),  # flush east wall
)


def _door_keepout(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float, float, float]:
    """Axis-aligned keep-out box around a door opening (min_x, min_y, max_x, max_y)."""
    pad = DOOR_CLEARANCE_M
    return (
        min(x1, x2) - pad,
        min(y1, y2) - pad,
        max(x1, x2) + pad,
        max(y1, y2) + pad,
    )


def _aabb_overlaps_keepout(
    cx: float, cy: float, hx: float, hy: float,
    keepout: tuple[float, float, float, float],
) -> bool:
    kmin_x, kmin_y, kmax_x, kmax_y = keepout
    return not (
        cx + hx <= kmin_x
        or cx - hx >= kmax_x
        or cy + hy <= kmin_y
        or cy - hy >= kmax_y
    )


def assert_rooms_connected() -> None:
    """Raise if any furniture intersects a door keep-out corridor.

    Call this at model-build time so a blocked doorway fails loudly instead of
    silently making a room unreachable.
    """
    blocked: list[str] = []
    for dx1, dy1, dx2, dy2 in DOORS:
        keepout = _door_keepout(dx1, dy1, dx2, dy2)
        for cx, cy, hx, hy, name in FURNITURE_AABBS:
            if _aabb_overlaps_keepout(cx, cy, hx, hy, keepout):
                blocked.append(
                    f"{name} blocks door ({dx1},{dy1})->({dx2},{dy2}) "
                    f"keepout={keepout}"
                )
    if blocked:
        raise ValueError(
            "Furniture seals a doorway — rooms must stay connected:\n  "
            + "\n  ".join(blocked)
        )


# Approximate solid spans for interior walls (min, max along the wall axis).
# Exterior walls span the full room; interiors only the solid segments in WALLS.
_WALL_SPANS: dict[str, tuple[float, float]] = {
    "west": (0.0, ROOM_H),
    "east": (0.0, ROOM_H),
    "south": (0.0, ROOM_W),
    "north": (0.0, ROOM_W),
    "br1_east": (4.5, ROOM_H),
    "br2_west": (4.5, ROOM_H),
    "study_east": (0.0, 3.5),
    "br1_south": (0.0, 3.0),
    "study_north": (0.0, 3.0),
}


def _furniture_wall_gap(
    cx: float, cy: float, hx: float, hy: float,
    wall_name: str, wall_pos: float, vertical: bool,
) -> float | None:
    """Clearance between a furniture AABB and a wall inner face.

    Returns the gap in meters, or None if the furniture does not face that wall
    (no overlapping span along the wall's solid segment).
    """
    span = _WALL_SPANS.get(wall_name)
    if span is None:
        return None
    s0, s1 = span
    if vertical:
        # Wall is x = wall_pos; furniture must overlap wall span in y.
        f0, f1 = cy - hy, cy + hy
        if f1 <= s0 or f0 >= s1:
            return None
        # Which side of the wall is the furniture on?
        if cx + hx <= wall_pos:
            return wall_pos - (cx + hx)  # furniture west of wall
        if cx - hx >= wall_pos:
            return (cx - hx) - wall_pos  # furniture east of wall
        return None  # overlapping the wall plane
    f0, f1 = cx - hx, cx + hx
    if f1 <= s0 or f0 >= s1:
        return None
    if cy + hy <= wall_pos:
        return wall_pos - (cy + hy)
    if cy - hy >= wall_pos:
        return (cy - hy) - wall_pos
    return None


def _furniture_pair_gap(
    a: tuple[float, float, float, float, str],
    b: tuple[float, float, float, float, str],
) -> tuple[float, str] | None:
    """Axis-aligned gap between two AABBs if they form a parallel corridor.

    Returns (gap, axis) when the boxes nearly align on one axis (overlap on the
    other) so a narrow channel can form between them; else None.
    """
    ax, ay, ahx, ahy, _ = a
    bx, by, bhx, bhy, _ = b
    y_overlap = min(ay + ahy, by + bhy) - max(ay - ahy, by - bhy)
    x_overlap = min(ax + ahx, bx + bhx) - max(ax - ahx, bx - bhx)
    if ax + ahx <= bx - bhx and y_overlap > 0.05:
        return (bx - bhx) - (ax + ahx), "x"
    if bx + bhx <= ax - ahx and y_overlap > 0.05:
        return (ax - ahx) - (bx + bhx), "x"
    if ay + ahy <= by - bhy and x_overlap > 0.05:
        return (by - bhy) - (ay + ahy), "y"
    if by + bhy <= ay - ahy and x_overlap > 0.05:
        return (ay - ahy) - (by + bhy), "y"
    return None


def assert_no_narrow_traps() -> None:
    """Raise if furniture leaves a coffin-corridor against a wall or peer.

    Real vacuums (and this sim) get stuck in gaps that are just wide enough to
    enter but too narrow to turn around. Layout rule: gap < NARROW_GAP_MIN
    (sealed) OR gap ≥ TURN_AISLE_M (passable). Everything in between is banned.
    """
    traps: list[str] = []
    for cx, cy, hx, hy, name in FURNITURE_AABBS:
        for wall_name, wall_pos, vertical in _WALL_INNERS:
            gap = _furniture_wall_gap(cx, cy, hx, hy, wall_name, wall_pos, vertical)
            if gap is None:
                continue
            if NARROW_GAP_MIN <= gap < TURN_AISLE_M:
                traps.append(
                    f"{name} vs {wall_name} wall: gap={gap:.2f}m "
                    f"(forbidden band [{NARROW_GAP_MIN:.2f}, {TURN_AISLE_M:.2f}) m) "
                    f"— flush to wall or leave ≥{TURN_AISLE_M:.2f}m aisle"
                )
    for i, a in enumerate(FURNITURE_AABBS):
        for b in FURNITURE_AABBS[i + 1 :]:
            pair = _furniture_pair_gap(a, b)
            if pair is None:
                continue
            gap, axis = pair
            if NARROW_GAP_MIN <= gap < TURN_AISLE_M:
                traps.append(
                    f"{a[4]} vs {b[4]} ({axis}-gap={gap:.2f}m) "
                    f"— seal (<{NARROW_GAP_MIN:.2f}m) or open (≥{TURN_AISLE_M:.2f}m)"
                )
    if traps:
        raise ValueError(
            "Narrow furniture corridors would trap the robot:\n  "
            + "\n  ".join(traps)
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
    assert_rooms_connected()
    assert_no_narrow_traps()
    return mujoco.MjModel.from_xml_string(VACUUM_XML)
