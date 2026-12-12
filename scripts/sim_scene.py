"""Compose the recorded 092909 world. Only the simulator reads the layout."""
from dataclasses import replace
import math
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from tb4_mission.map_io import load_map_yaml

BUNDLED = Path(__file__).resolve().parents[1]/'simulation'/'092909'


def finite(values):
    numbers = np.asarray(values, dtype=float)
    if not np.isfinite(numbers).all():
        raise ValueError('Layout contains a non-finite coordinate')
    return numbers


def layers():
    grid = load_map_yaml(BUNDLED/'map.yaml')
    original = grid.data.reshape(grid.height, grid.width)
    labels = np.asarray(Image.open(BUNDLED/'objects.png'))[::-1]
    cells = original.copy()
    cells[labels != 0] = 0
    return grid, labels, replace(grid, data=cells.ravel())


def reachable_inventory(fixed, start):
    """Restrict offline wall inventory to the same connected floor in every layout."""
    import cv2
    cells = fixed.data.reshape(fixed.height, fixed.width)
    free = (cells==0).astype(np.uint8)
    traversable = cv2.distanceTransform(free,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)*fixed.resolution>.22
    _,regions = cv2.connectedComponents(traversable.astype(np.uint8), connectivity=4)
    sx,sy = fixed.world_to_cell(*start[:2])
    if regions[sy,sx] == 0:
        raise ValueError('Invalid free-space start for evaluating fixed walls')
    radius = math.ceil(.22/fixed.resolution)+1
    reachable = cv2.dilate((regions==regions[sy,sx]).astype(np.uint8),
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2))
    return np.where((reachable==0)&(cells==0),-1,cells)


def compose(layout_path):
    return compose_layout(yaml.safe_load(Path(layout_path).read_text()))


def compose_layout(layout):
    grid, labels, fixed = layers()
    original = grid.data.reshape(grid.height, grid.width)
    cells = fixed.data.reshape(grid.height, grid.width).copy()
    taken = np.zeros_like(cells, dtype=bool)
    poses = {}
    for obj in layout['objects']:
        name, label = obj['name'], obj['label']
        yy, xx = np.nonzero(labels == label)
        if not isinstance(name, str) or not name or name in poses or label == 0 or not len(xx):
            raise ValueError(f'Unknown footprint or duplicate object name: {name} / {label}')
        x, y, yaw = finite([obj['x'], obj['y'], obj.get('yaw_deg', 0)])
        col, row = grid.world_to_cell(x, y)
        cx, cy = (xx.min()+xx.max())//2, (yy.min()+yy.max())//2
        # Rotate on the grid about the footprint anchor. Inverse sampling fills
        # rotated footprints without the pinholes produced by forward rounding.
        dx, dy = xx-cx, yy-cy
        radius = math.ceil(np.hypot(dx, dy).max())+1
        u, v = np.meshgrid(np.arange(-radius, radius+1), np.arange(-radius, radius+1))
        a = math.radians(yaw)
        c, s = math.cos(a), math.sin(a)
        sx, sy = np.rint(cx+c*u+s*v).astype(int), np.rint(cy-s*u+c*v).astype(int)
        inside = (sx >= 0) & (sy >= 0) & (sx < grid.width) & (sy < grid.height)
        use = inside & (labels[sy.clip(0, grid.height-1), sx.clip(0, grid.width-1)] == label)
        tx, ty = col+u[use], row+v[use]
        if (not len(tx) or tx.min()<0 or ty.min()<0 or tx.max()>=grid.width or ty.max()>=grid.height
                or np.any(cells[ty, tx] != 0) or taken[ty, tx].any()):
            raise ValueError(f'{name} overlaps a fixed wall, unknown space, another object or the map edge')
        taken[ty, tx] = True
        cells[ty, tx] = original[sy[use], sx[use]]
        poses[name] = (*grid.cell_to_world(col, row), a)

    markers = []
    used_ids = set()
    for tag in layout.get('markers', []):
        ident = tag['id']
        if not isinstance(ident, int) or not 1 <= ident <= 1022 or ident in used_ids:
            raise ValueError(f'Invalid or duplicate ArUco ID: {ident}')
        used_ids.add(ident)
        x, y, normal, height, size = finite([tag[k] for k in ('x','y','normal_deg','height','size')])
        if size <= 0 or height <= 0:
            raise ValueError(f'Marker {ident} needs positive height and size')
        angle = math.radians(normal)
        if 'object' in tag:
            if tag['object'] not in poses:
                raise ValueError(f'Marker {ident} references missing object {tag["object"]}')
            ox, oy, rot = poses[tag['object']]
            c, s = math.cos(rot), math.sin(rot)
            x, y, angle = ox+c*x-s*y, oy+s*x+c*y, angle+rot
        col,row = grid.world_to_cell(x,y)
        if not grid.inside(col,row):
            raise ValueError(f'Marker {ident} outside map')
        markers.append(dict(id=ident, x=x, y=y, normal_rad=angle, height=height, size=size))
    start = finite(layout['start'])
    if start.shape != (3,):
        raise ValueError('Expected start: [x, y, yaw_rad]')
    return replace(grid, data=cells.ravel()), tuple(start), poses, markers


def preview(path, grid, start, poses, markers):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 14), layout='constrained')
    draw_layout(ax, grid, start, poses, markers)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def draw_layout(ax, grid, start, poses, markers):
    cells = grid.data.reshape(grid.height, grid.width)
    extent = (grid.origin_x, grid.origin_x+grid.width*grid.resolution,
              grid.origin_y, grid.origin_y+grid.height*grid.resolution)
    ax.imshow(np.where(cells<0, .84, np.where(cells>0, .2, 1)), extent=extent, origin='lower',
              cmap='gray', vmin=0, vmax=1, interpolation='nearest')
    for name, (x,y,_) in poses.items():
        ax.annotate(name.replace('post-', 'P'), (x,y), xytext=(3,2), textcoords='offset points',
                    color='#195a85', fontsize=6)
    for tag in markers:
        ax.plot(tag['x'], tag['y'], '*', color='#b53a44')
        ax.annotate(str(tag['id']), (tag['x'], tag['y']), color='#b53a44')
    ax.quiver(*start[:2], math.cos(start[2]), math.sin(start[2]), color='#108265', scale=18)
    ax.set(title='092909 world layout · P = post group', xlabel='world x (m)', ylabel='world y (m)')
