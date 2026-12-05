"""Fictitious tic-tac-toe board to test the global navigation without camera or robot.

Frame: origin bottom left, x right, y up, units mm. The planner does not depend on the
frame orientation, so this test map uses a simple y-up frame (the real system uses y down).
"""

import random
import matplotlib.pyplot as plt
from shapely.geometry import box
from shapely.affinity import rotate
from global_navigation import ROBOT_W

ARENA_W, ARENA_H = 600, 600   # mm
CELL = 200                    # mm: 600 / 3
PIECE = 80                    # mm, size of a piece
CROSS_THICK = 25              # mm, thickness of the bars of a cross


# --- Positions ---
def cell_centre(row, col):
    """Centre (x, y) in mm of a cell. Row 0 = top."""
    return ((col + 0.5) * CELL, (2 - row + 0.5) * CELL)


def random_position(row, col, size, rng=random):
    """Random centre (x, y) in mm inside the cell, so that a piece
    of this size stays entirely inside it."""
    margin = size / 2 * 1.5           # half size + safety for the rotated crosses
    x_min = col * CELL + margin
    x_max = (col + 1) * CELL - margin
    y_min = (2 - row) * CELL + margin
    y_max = (3 - row) * CELL - margin
    return (rng.uniform(x_min, x_max), rng.uniform(y_min, y_max))


# --- Shapes ---
def square(cx, cy, side, angle=0):
    """Square piece ("O") centred on (cx, cy)."""
    h = side / 2
    return rotate(box(cx - h, cy - h, cx + h, cy + h), angle, origin=(cx, cy))


def cross(cx, cy, size, thickness, angle=45):
    """Cross piece ("X") centred on (cx, cy)."""
    a, e = size / 2, thickness / 2
    c = box(cx - a, cy - e, cx + a, cy + e).union(box(cx - e, cy - a, cx + e, cy + a))
    return rotate(c, angle, origin=(cx, cy))


# --- Map ---
def generate_test_map(gameboard, thymio_pos, goal_cell, seed=None):
    """Place each piece of the board at a random position inside its cell.

    gameboard  : 3x3 list with "O", "X" or None (row 0 = top)
    thymio_pos : (x, y) in mm
    goal_cell  : (row, col) of the target cell
    seed       : fixes the random positions (same map at every run), None = random
    Returns (obstacles, thymio_pos, goal): shapely polygons, (x, y), (x, y).
    """
    rng = random.Random(seed)
    obstacles = []
    for row in range(3):
        for col in range(3):
            if gameboard[row][col] == "O":
                obstacles.append(square(*random_position(row, col, PIECE, rng), PIECE))
            elif gameboard[row][col] == "X":
                obstacles.append(cross(*random_position(row, col, PIECE, rng), PIECE, CROSS_THICK))
    return obstacles, thymio_pos, cell_centre(*goal_cell)


# --- Display ---
def show_map(obstacles, thymio_pos, goal, ax=None, size=4):
    """Draw the board, the pieces, the Thymio (real size) and the goal."""
    if ax is None:
        _, ax = plt.subplots(figsize=(size, size * ARENA_H / ARENA_W))
    ax.plot([0, ARENA_W, ARENA_W, 0, 0], [0, 0, ARENA_H, ARENA_H, 0], "k-", lw=2)
    for i in range(1, 3):  # tic-tac-toe grid
        ax.plot([i * CELL, i * CELL], [0, ARENA_H], color="gray", lw=1.5)   # vertical
        ax.plot([0, ARENA_W], [i * CELL, i * CELL], color="gray", lw=1.5)   # horizontal
    for obs in obstacles:
        x, y = obs.exterior.xy
        ax.fill(x, y, color="black")
    # Thymio drawn at its real size: a disc of radius ROBOT_W / 2
    ax.add_patch(plt.Circle(thymio_pos, ROBOT_W / 2, color="tab:green", alpha=0.6, label="thymio"))
    ax.plot(*goal, "s", color="tab:blue", ms=18, label="goal")
    ax.set_aspect("equal")
    ax.set_xlim(-30, ARENA_W + 30)
    ax.set_ylim(-30, ARENA_H + 30)
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.legend(loc="upper left")
    return ax
