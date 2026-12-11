import math
from dataclasses import replace

import numpy as np
import pytest

from tb4_mission.frontier import GridMap
from tb4_mission.right_wall import RightWallFollower, WallSettings, observe_walls
from test_right_wall import scan_outline


def live_grid():
    cells = np.full((100, 140), -1, dtype=np.int8)
    return GridMap(140, 100, .05, -2., -2., 0., cells.ravel())


def update_from_scan(grid, scan, x, y, yaw):
    # Only carve space up to the first return. Cells behind it stay unknown.
    angles = yaw + np.arange(len(scan.ranges))*scan.angle_increment
    distance = np.asarray(scan.ranges)
    samples = np.arange(.02, 3., .024)
    ix = np.floor((x+np.cos(angles)[:, None]*samples-grid.origin_x)/grid.resolution).astype(int)
    iy = np.floor((y+np.sin(angles)[:, None]*samples-grid.origin_y)/grid.resolution).astype(int)
    free = ((samples < distance[:, None]-.04) & (ix >= 0) & (iy >= 0) & (ix < grid.width) & (iy < grid.height))
    grid.data[iy[free]*grid.width+ix[free]] = 0
    hits = distance < 3.
    for angle, d in zip(angles[hits], distance[hits]):
        col, row = grid.world_to_cell(x+d*math.cos(angle), y+d*math.sin(angle))
        if grid.inside(col, row):
            grid.data[row*grid.width+col] = 100


outline = [(-3., -.65), (1.24, -.65), (1.24, .02), (1.94, .02), (1.94, -.65), (4., -.65)]


def observation(grid, x, y, yaw, vertices=outline):
    scan = scan_outline((x, y), yaw, vertices)
    update_from_scan(grid, scan, x, y, yaw)
    return observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .66)


def test_pass_from_unknown_grid_sees_the_side_face_and_rejoins():
    grid = live_grid()
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    x = y = yaw = 0.
    states, view_time = [], 0.
    max_left = 0.
    for step in range(180):
        obs = observation(grid, x, y, yaw)
        v, w = follower.command(obs, yaw, step*.2, position=(x, y), map_pose=(x, y, yaw), grid=grid)
        if not states or states[-1] != follower.state:
            states.append(follower.state)
        if follower.state == 'viewing_protrusion':
            # Both ends of the measured face are simultaneously in the central camera band.
            ends = [(a-x, .02-y) for a in (1.24, 1.94)]
            if all(.6 <= math.hypot(dx, dy) <= 1.8 and -dy/math.hypot(dx, dy) >= .5 and
                   abs(math.remainder(math.atan2(dy, dx)-yaw, math.tau)) < math.radians(28)
                   for dx, dy in ends):
                view_time += .2
        max_left = max(max_left, y)
        if follower.pass_completed:
            break
        x += .2*v*math.cos(yaw+.1*w)
        y += .2*v*math.sin(yaw+.1*w)
        yaw += .2*w
    assert states == ['approaching_protrusion', 'viewing_protrusion', 'following']
    assert follower.pass_completed and view_time >= .6
    assert max_left < .68  # Compact pass while keeping both ends in view.


@pytest.mark.parametrize('condition', ['unknown', 'occupied', 'continuous_wall', 'virtual_side'])
def test_requires_measured_tip_and_known_left_clearance(condition):
    grid = live_grid()
    walls = outline if condition != 'continuous_wall' else [(-3., -.65), (1.24, -.65), (1.24, 3.)]
    obs = observation(grid, 0., 0., 0., walls)
    if condition == 'virtual_side':
        obs = replace(obs, virtual_side=True)
    if condition in ('unknown', 'occupied'):
        col, row = grid.world_to_cell(.63, .44)
        grid.data[row*grid.width+col] = -1 if condition == 'unknown' else 100
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    follower.command(obs, 0., 0., grid=grid, map_pose=(0., 0., 0.))
    assert follower.state == 'following' and follower.protrusion_pass is None


@pytest.mark.parametrize('condition', ['new_obstacle', 'hidden_side'])
def test_abandons_the_pass_if_live_evidence_no_longer_supports_it(condition):
    grid = live_grid()
    obs = observation(grid, 0., 0., 0.)
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    follower.command(obs, 0., 0., grid=grid, map_pose=(0., 0., 0.))
    route = follower.protrusion_pass
    assert route is not None
    end = route.path[-1]
    if condition == 'new_obstacle':
        col, row = grid.world_to_cell(*end)
        grid.data[row*grid.width+col] = 100
        pose = (0., 0., 0.)
    else:
        pose = (*end, 0.)
        obs = replace(obs, physical_faces=())
    assert follower.command(obs, 0., .2, grid=grid, map_pose=pose) == (0., 0.)
    assert follower.state == 'following' and not follower.pass_completed
