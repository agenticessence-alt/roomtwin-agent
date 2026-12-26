"""2D A* pathfinding on scanned room occupancy grids with obstacle avoidance & standoff snapping."""

from __future__ import annotations

import heapq
import math
from typing import Any, Optional, Sequence

SQRT2 = math.sqrt(2.0)

# 8-connected neighbor offsets: (dc, dr, step_cost)
_NEIGHBORS: tuple[tuple[int, int, float], ...] = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, SQRT2),
    (1, -1, SQRT2),
    (-1, 1, SQRT2),
    (-1, -1, SQRT2),
)


def world_to_grid(x: float, z: float, grid_meta: dict[str, Any]) -> tuple[int, int]:
    """Convert world (x, z) coordinates in meters to clamped grid (col, row) indices."""
    resolution = float(grid_meta["resolution"])
    origin_x = float(grid_meta["origin_x"])
    origin_z = float(grid_meta["origin_z"])
    width = int(grid_meta["width"])
    height = int(grid_meta["height"])

    col = int(math.floor((float(x) - origin_x) / resolution))
    row = int(math.floor((float(z) - origin_z) / resolution))
    col = max(0, min(width - 1, col))
    row = max(0, min(height - 1, row))
    return (col, row)


def grid_to_world(col: int, row: int, grid_meta: dict[str, Any]) -> tuple[float, float]:
    """Convert grid (col, row) indices to the world (x, z) center of that cell in meters."""
    resolution = float(grid_meta["resolution"])
    origin_x = float(grid_meta["origin_x"])
    origin_z = float(grid_meta["origin_z"])
    x = origin_x + (int(col) + 0.5) * resolution
    z = origin_z + (int(row) + 0.5) * resolution
    return (x, z)


def find_nearest_free(
    col: int,
    row: int,
    grid: Sequence[Sequence[int]],
    max_radius: int = 15,
) -> Optional[tuple[int, int]]:
    """Find the closest free cell (grid[r][c] == 0) to (col, row) within `max_radius` cells."""
    height = len(grid)
    if height == 0:
        return None
    width = len(grid[0])
    if width == 0:
        return None

    c0 = max(0, min(width - 1, int(col)))
    r0 = max(0, min(height - 1, int(row)))
    if grid[r0][c0] == 0:
        return (c0, r0)

    best: Optional[tuple[int, int]] = None
    best_dist2 = float("inf")
    radius = max(1, int(max_radius))

    r_min = max(0, r0 - radius)
    r_max = min(height - 1, r0 + radius)
    c_min = max(0, c0 - radius)
    c_max = min(width - 1, c0 + radius)

    for r in range(r_min, r_max + 1):
        dr = r - r0
        dr2 = dr * dr
        row_data = grid[r]
        for c in range(c_min, c_max + 1):
            if row_data[c] != 0:
                continue
            dc = c - c0
            d2 = dc * dc + dr2
            if d2 <= radius * radius and d2 < best_dist2:
                best_dist2 = d2
                best = (c, r)

    return best


def _octile_heuristic(c1: int, r1: int, c2: int, r2: int) -> float:
    dx = abs(c1 - c2)
    dy = abs(r1 - r2)
    return max(dx, dy) + (SQRT2 - 1.0) * min(dx, dy)


def _astar_grid(
    start: tuple[int, int],
    goal: tuple[int, int],
    grid: Sequence[Sequence[int]],
) -> Optional[list[tuple[int, int]]]:
    """Run 8-connected A* with strict diagonal corner-cutting prevention."""
    height = len(grid)
    width = len(grid[0])
    if start == goal:
        return [start]

    sc, sr = start
    gc, gr = goal
    if grid[sr][sc] != 0 or grid[gr][gc] != 0:
        return None

    open_heap: list[tuple[float, float, int, int]] = []
    heapq.heappush(open_heap, (_octile_heuristic(sc, sr, gc, gr), 0.0, sc, sr))

    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    g_score: dict[tuple[int, int], float] = {start: 0.0}
    closed: set[tuple[int, int]] = set()

    while open_heap:
        _, current_g, cc, cr = heapq.heappop(open_heap)
        current = (cc, cr)
        if current in closed:
            continue
        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return path

        closed.add(current)

        for dc, dr, step_cost in _NEIGHBORS:
            nc = cc + dc
            nr = cr + dr
            if nc < 0 or nc >= width or nr < 0 or nr >= height:
                continue
            if grid[nr][nc] != 0:
                continue
            # Prevent diagonal corner-cutting across occupied orthogonal neighbors
            if dc != 0 and dr != 0:
                if grid[cr][nc] != 0 or grid[nr][cc] != 0:
                    continue

            neighbor = (nc, nr)
            if neighbor in closed:
                continue

            tentative_g = current_g + step_cost
            if tentative_g < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score = tentative_g + _octile_heuristic(nc, nr, gc, gr)
                heapq.heappush(open_heap, (f_score, tentative_g, nc, nr))

    return None


def _simplify_collinear(cells: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Remove redundant intermediate points on collinear grid segments."""
    if len(cells) <= 2:
        return list(cells)
    simplified: list[tuple[int, int]] = [cells[0]]
    for idx in range(1, len(cells) - 1):
        prev_c, prev_r = simplified[-1]
        cur_c, cur_r = cells[idx]
        next_c, next_r = cells[idx + 1]
        dx1, dy1 = cur_c - prev_c, cur_r - prev_r
        dx2, dy2 = next_c - cur_c, next_r - cur_r
        # Cross product == 0 and same direction -> collinear
        if dx1 * dy2 == dy1 * dx2 and (dx1 * dx2 + dy1 * dy2) > 0:
            continue
        simplified.append((cur_c, cur_r))
    simplified.append(cells[-1])
    return simplified


def _candidate_standoff_goals(
    start_xz: tuple[float, float],
    goal_xz: tuple[float, float],
    occupancy_data: dict[str, Any],
    standoff_m: float,
) -> list[tuple[int, int]]:
    """Rank free cells near an obstacle goal, preferring standoff_m facing start_xz."""
    grid = occupancy_data["grid"]
    height = len(grid)
    width = len(grid[0])
    resolution = float(occupancy_data["resolution"])
    gc, gr = world_to_grid(goal_xz[0], goal_xz[1], occupancy_data)

    sx, sz = start_xz
    gx, gz = goal_xz
    vec_x = sx - gx
    vec_z = sz - gz
    vec_norm = math.hypot(vec_x, vec_z)
    if vec_norm > 1e-6:
        dir_x, dir_z = vec_x / vec_norm, vec_z / vec_norm
    else:
        dir_x, dir_z = 0.0, 1.0

    search_radius = max(18, int(math.ceil((standoff_m + 1.8) / max(resolution, 0.02))))
    r_min = max(0, gr - search_radius)
    r_max = min(height - 1, gr + search_radius)
    c_min = max(0, gc - search_radius)
    c_max = min(width - 1, gc + search_radius)

    scored: list[tuple[float, int, int]] = []
    for r in range(r_min, r_max + 1):
        row_data = grid[r]
        for c in range(c_min, c_max + 1):
            if row_data[c] != 0:
                continue
            wx, wz = grid_to_world(c, r, occupancy_data)
            d_goal = math.hypot(wx - gx, wz - gz)
            d_start = math.hypot(wx - sx, wz - sz)
            if d_goal > 1e-6:
                ux = (wx - gx) / d_goal
                uz = (wz - gz) / d_goal
                facing = ux * dir_x + uz * dir_z  # +1 facing start, -1 opposite side
            else:
                facing = 1.0
            # Prefer cells close to standoff_m, on the side facing start, and not far from start
            standoff_err = abs(d_goal - standoff_m)
            # Slightly penalize being farther than necessary from the obstacle itself
            score = (
                1.4 * standoff_err
                + 0.65 * d_goal
                + 0.25 * d_start
                + 0.45 * (1.0 - facing)
            )
            scored.append((score, c, r))

    scored.sort(key=lambda item: item[0])
    return [(c, r) for _, c, r in scored[:40]]


def plan_path(
    start_xyz: list[float],
    goal_xyz: list[float],
    occupancy_data: dict[str, Any],
    standoff_m: float = 0.55,
) -> dict[str, Any]:
    """Plan an obstacle-free 2D A* path on `occupancy_data` from `start_xyz` to `goal_xyz`.

    Returns:
        {
            "ok": bool,
            "waypoints": [[x, floor_y, z], ...],
            "distance_m": float,
            "snapped_goal": [x, floor_y, z],
            "error": Optional[str],
        }
    """
    if not occupancy_data or "grid" not in occupancy_data:
        return {
            "ok": False,
            "waypoints": [],
            "distance_m": 0.0,
            "snapped_goal": list(goal_xyz) if len(goal_xyz) >= 3 else [0.0, 0.0, 0.0],
            "error": "Occupancy grid is missing or empty.",
        }

    grid = occupancy_data["grid"]
    if not grid or not grid[0]:
        return {
            "ok": False,
            "waypoints": [],
            "distance_m": 0.0,
            "snapped_goal": list(goal_xyz) if len(goal_xyz) >= 3 else [0.0, 0.0, 0.0],
            "error": "Occupancy grid has zero dimensions.",
        }

    floor_y = float(occupancy_data.get("floor_y", 0.0))
    sx, sz = float(start_xyz[0]), float(start_xyz[2])
    gx, gz = float(goal_xyz[0]), float(goal_xyz[2])

    start_cell = world_to_grid(sx, sz, occupancy_data)
    if grid[start_cell[1]][start_cell[0]] != 0:
        snapped_start = find_nearest_free(start_cell[0], start_cell[1], grid, max_radius=20)
        if snapped_start is None:
            return {
                "ok": False,
                "waypoints": [],
                "distance_m": 0.0,
                "snapped_goal": [round(gx, 4), round(floor_y, 4), round(gz, 4)],
                "error": "Start position is inside an obstacle with no nearby free cell.",
            }
        start_cell = snapped_start

    raw_goal_cell = world_to_grid(gx, gz, occupancy_data)
    candidate_goals: list[tuple[int, int]] = []
    if grid[raw_goal_cell[1]][raw_goal_cell[0]] == 0:
        candidate_goals.append(raw_goal_cell)
    else:
        candidate_goals.extend(
            _candidate_standoff_goals((sx, sz), (gx, gz), occupancy_data, standoff_m=standoff_m)
        )
        nearest = find_nearest_free(raw_goal_cell[0], raw_goal_cell[1], grid, max_radius=25)
        if nearest is not None and nearest not in candidate_goals:
            candidate_goals.append(nearest)

    if not candidate_goals:
        return {
            "ok": False,
            "waypoints": [],
            "distance_m": 0.0,
            "snapped_goal": [round(gx, 4), round(floor_y, 4), round(gz, 4)],
            "error": "No walkable free cell found near target goal.",
        }

    cell_path: Optional[list[tuple[int, int]]] = None
    chosen_goal: Optional[tuple[int, int]] = None

    for candidate in candidate_goals:
        path = _astar_grid(start_cell, candidate, grid)
        if path is not None:
            cell_path = path
            chosen_goal = candidate
            break

    # If the originally free goal was in a disconnected pocket, fall back to reachable standoff cells
    if cell_path is None and grid[raw_goal_cell[1]][raw_goal_cell[0]] == 0:
        for candidate in _candidate_standoff_goals((sx, sz), (gx, gz), occupancy_data, standoff_m=standoff_m):
            if candidate == raw_goal_cell:
                continue
            path = _astar_grid(start_cell, candidate, grid)
            if path is not None:
                cell_path = path
                chosen_goal = candidate
                break

    if cell_path is None or chosen_goal is None:
        return {
            "ok": False,
            "waypoints": [],
            "distance_m": 0.0,
            "snapped_goal": [round(gx, 4), round(floor_y, 4), round(gz, 4)],
            "error": "No obstacle-free path exists between start and goal.",
        }

    simplified = _simplify_collinear(cell_path)
    waypoints: list[list[float]] = []
    for c, r in simplified:
        wx, wz = grid_to_world(c, r, occupancy_data)
        waypoints.append([round(wx, 4), round(floor_y, 4), round(wz, 4)])

    total_dist = 0.0
    for idx in range(1, len(waypoints)):
        dx = waypoints[idx][0] - waypoints[idx - 1][0]
        dz = waypoints[idx][2] - waypoints[idx - 1][2]
        total_dist += math.hypot(dx, dz)

    snapped_x, snapped_z = grid_to_world(chosen_goal[0], chosen_goal[1], occupancy_data)
    snapped_goal = [round(snapped_x, 4), round(floor_y, 4), round(snapped_z, 4)]

    return {
        "ok": True,
        "waypoints": waypoints,
        "distance_m": round(total_dist, 4),
        "snapped_goal": snapped_goal,
        "error": None,
    }
