"""Explain missed fixed wall faces using recorded camera poses, offline only."""
import csv
import math

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from analyze_run import draw_sim_floor, plot_output


def occlusion_bounds(world, patches, vis):
    """Certify patches with an opaque cross-section in every valid viewing cone."""
    cells = world.data.reshape(world.height, world.width)
    occupied = np.argwhere(cells >= 65).tolist()
    barriers = {patch: [] for patch in patches}
    cosine = vis.ranking_min_incidence
    slope = math.tan(math.acos(cosine))
    for nx, ny in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        for row, col in occupied:
            # Even a different occupied face in the same quantized patch would
            # count in the evaluator, so include all matching world cell faces.
            patch = vis._patch_key(world, col, row, nx, ny)
            if patch not in barriers:
                continue
            tangent = row if nx else col
            barrier = None
            depth = 1
            while (depth-.5)*world.resolution < .6*cosine:
                spread = (depth-.5)*slope
                lo, hi = math.floor(tangent-spread), math.floor(tangent+1+spread)
                line = ((col+depth*nx, i) if nx else (i, row+depth*ny) for i in range(lo, hi+1))
                if all(not world.inside(x, y) or not 0 <= cells[y, x] <= 25 for x, y in line):
                    barrier = (depth-.5)*world.resolution
                    break
                depth += 1
            barriers[patch].append(barrier)
    return {p: max(bounds) for p, bounds in barriers.items() if bounds and None not in bounds}


def missed_reason(world, vis, patch, samples, camera):
    """Test actual cell-face midpoints, before quantization to a 25 cm patch."""
    best = 0
    nx, ny = patch[2:]
    yaw = world.origin_yaw
    normal = np.array([math.cos(yaw)*nx-math.sin(yaw)*ny, math.sin(yaw)*nx+math.cos(yaw)*ny])
    for x, y in samples:
        dx, dy = x-camera[:, 0], y-camera[:, 1]
        dist = np.hypot(dx, dy)
        use = (.6 <= dist) & (dist <= vis.max_range)
        if not use.any():
            continue
        best = max(best, 1)
        use &= -(dx*normal[0]+dy*normal[1]) >= vis.ranking_min_incidence*dist
        if not use.any():
            continue
        best = max(best, 2)
        bearing = np.arctan2(dy, dx)
        offset = (bearing-camera[:, 2]+math.pi) % math.tau-math.pi
        use &= (offset >= vis.camera_angles[0]) & (offset <= vis.camera_angles[-1])
        if not use.any():
            continue
        best = 3
        for i in np.flatnonzero(use):
            hit = vis._first_face(world, *camera[i, :2], bearing[i], vis.max_range+.001)
            if hit is not None and vis._patch_key(world, *hit[:2], *hit[4:]) == patch:
                return 'between_sampled_rays'
    return ('range', 'incidence', 'camera_heading', 'occluded_or_unknown')[best]


def wall_diagnostics(directory, world, inventory, states, vis, poses, trace):
    barriers = occlusion_bounds(world, set().union(*states.values()), vis)
    with (directory/'sim-fixed-wall-patches.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('world_x', 'world_y', 'normal_grid_x', 'normal_grid_y', 'state', 'occlusion_barrier_m'))
        for state, patches in states.items():
            for px, py, nx, ny in sorted(patches):
                distance = barriers.get((px, py, nx, ny))
                writer.writerow((px*vis.patch_size, py*vis.patch_size, nx, ny, state,
                                 round(distance, 4) if distance is not None else ''))
    unseen = states['unseen']
    samples = {patch: [] for patch in unseen}
    # Extract each exposed face with the same free/occupied rules as the inventory.
    free = (inventory >= 0) & (inventory <= 25)
    for nx, ny in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        rows, cols = np.nonzero((inventory >= 65) & np.roll(free, (-ny, -nx), axis=(0, 1)))
        for row, col in zip(rows.tolist(), cols.tolist()):
            if not world.inside(col+nx, row+ny):
                continue
            patch = vis._patch_key(world, col, row, nx, ny)
            if patch in samples:
                samples[patch].append(world.cell_to_world(col+.5*nx, row+.5*ny))
    camera = poses[:, 1:4].copy()
    camera[:, 0] += .08*np.cos(camera[:, 2])
    camera[:, 1] += .08*np.sin(camera[:, 2])
    with (directory/'sim-unseen-wall-reasons.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('world_x', 'world_y', 'normal_grid_x', 'normal_grid_y', 'limiting_condition'))
        for patch in sorted(unseen):
            reason = (missed_reason(world, vis, patch, samples[patch], camera)
                      if len(camera) and samples[patch] else 'insufficient_samples')
            writer.writerow((patch[0]*vis.patch_size, patch[1]*vis.patch_size, *patch[2:], reason))

    fig, ax = plt.subplots(figsize=(8, 10), layout='constrained')
    draw_sim_floor(ax, world)
    ax.plot(trace[:, 1], trace[:, 2], color='#2668a0', linewidth=.9)
    # Subsample arrows for legibility. Diagnosis above uses every frame-matched pose.
    arrows = []
    for stamp, x, y, heading in poses[:, :4]:
        if not arrows or (stamp-arrows[-1][0] > 1 and
                          (math.dist((x, y), arrows[-1][1:3]) >= 1.0 or
                           abs(math.remainder(heading-arrows[-1][3], math.tau)) >= 1.15)):
            arrows.append((stamp, x, y, heading))
    if arrows:
        _, x, y, yaw = np.array(arrows).T
        ax.quiver(x, y, .52*np.cos(yaw), .52*np.sin(yaw), angles='xy', scale_units='xy',
                  scale=1, color='#193b6a', width=.003, zorder=3)
    colors = {'observed': '#269058', 'partial': '#e7a133', 'unseen': '#bb1848'}
    handles = [Line2D([], [], color='#2668a0', label='Route / camera heading')]
    for state, color in colors.items():
        ax.add_collection(LineCollection([vis.patch_segment(world, p) for p in sorted(states[state])],
                                         colors=color, linewidths=2.2))
        handles.append(Line2D([], [], color=color, lw=3, label=f'{state.capitalize()} ({len(states[state])})'))
    ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, -.13), ncol=2)
    ax.set_title('Fixed wall faces and recorded camera headings', loc='left')
    with plot_output(directory/'sim-wall-headings.png') as output:
        fig.savefig(output, dpi=160)
    plt.close(fig)
