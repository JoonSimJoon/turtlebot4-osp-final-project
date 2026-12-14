"""Generate reproducible experiments on the recorded 092909 floor plan."""
import math

import numpy as np
from scipy import ndimage
import yaml

from sim_scene import BUNDLED, compose_layout, layers
from sim_world import RecordedWorld


class UnavailableLayout(ValueError):
    """This sampled arrangement has insufficient space for the requested layout."""


def mounts(solid, angles, size, resolution):
    """Sample printed faces with occupied backing and a clear front across the paper."""
    y, x = np.nonzero(solid & ~ndimage.binary_erosion(solid))
    edge = np.column_stack((x, y))
    candidates = []
    for angle in angles:
        rad = math.radians(angle)
        normal = np.array([math.cos(rad), math.sin(rad)])
        tangent = np.array([-normal[1], normal[0]])
        centers = edge + .55 * normal
        valid = np.ones(len(edge), dtype=bool)
        for offset in np.linspace(-size * 9/14, size * 9/14, 7):
            paper = centers + offset/resolution * tangent
            for depth, backing in ((-.8, True), (.5, False)):
                ix, iy = np.rint(paper + depth * normal).astype(int).T
                valid &= (ix >= 0) & (iy >= 0) & (ix < solid.shape[1]) & (iy < solid.shape[0])
                valid &= solid[iy.clip(0, solid.shape[0]-1), ix.clip(0, solid.shape[1]-1)] == backing
        candidates.extend((x, y, angle) for x, y in centers[valid])
    if not candidates:
        raise ValueError('No supported marker faces in footprint')
    return candidates


def navigable(grid):
    free = grid.data.reshape(grid.height, grid.width) == 0
    clearance = ndimage.distance_transform_edt(free) * grid.resolution
    regions, _ = ndimage.label(clearance > RecordedWorld.radius + grid.resolution)
    main = np.bincount(regions.ravel())[1:].argmax() + 1
    return clearance, regions == main


class LayoutGenerator:
    def __init__(self):
        self.grid, labels, fixed = layers()
        default = yaml.safe_load((BUNDLED/'layout.yaml').read_text())
        self.posts = [obj for obj in default['objects'] if obj['label'] > 2]
        obstacles, _, _, _ = compose_layout(dict(objects=self.posts, start=default['start']))
        clearance, reachable = navigable(obstacles)
        self.box_cells = np.argwhere(reachable & (clearance > .9))
        res = self.grid.resolution
        self.wall_mounts = mounts(fixed.data.reshape(labels.shape) > 0, range(0, 360, 90), .22, res)
        self.box_mounts = {}
        for label in (1, 2):
            y, x = np.where(labels == label)
            mask = np.pad(labels[y.min():y.max()+1, x.min():x.max()+1] == label, 4)
            cx, cy = (x.max()-x.min())//2 + 4, (y.max()-y.min())//2 + 4
            self.box_mounts[label] = [((px-cx)*res, (py-cy)*res, a)
                                      for px, py, a in mounts(mask, range(0, 360, 15), .18, res)]

    def generate(self, seed, wall_count):
        rng = np.random.default_rng(seed)
        boxes = []
        for row, col in self.box_cells[rng.permutation(len(self.box_cells))]:
            x, y = map(float, self.grid.cell_to_world(col, row))
            if any(math.hypot(x-b['x'], y-b['y']) < 1.8 for b in boxes):
                continue
            boxes.append(dict(name=f'box-{len(boxes)+1}', label=1+len(boxes)%2,
                              x=x, y=y, yaw_deg=int(rng.integers(4))*90))
            if len(boxes) == 4:
                break
        if len(boxes) != 4:
            raise UnavailableLayout('Could not fit four separated boxes')
        layout = dict(start=[0., 0., 0.], objects=boxes+self.posts, markers=[])
        grid, _, poses, _ = compose_layout(layout)
        clearance, reachable = navigable(grid)
        starts = np.argwhere(reachable & (clearance > .5))
        row, col = starts[rng.integers(len(starts))]
        layout['start'] = [*map(float, grid.cell_to_world(col, row)), float(rng.uniform(-math.pi, math.pi))]
        RecordedWorld(grid, layout['start'])

        def accessible(x, y, degrees):
            a = math.radians(degrees)
            for d in np.linspace(.08, .75, 18):
                col, row = grid.world_to_cell(x + d*math.cos(a), y + d*math.sin(a))
                if not grid.inside(col, row) or grid.data[row*grid.width+col] != 0:
                    return False
            return reachable[row, col]

        # Keep IDs comparable: 817 is on a wall, 43 on a box; 42 changes support.
        ids = iter((817, 42, 43))
        tags = layout['markers']
        for i in rng.permutation(len(self.wall_mounts)):
            px, py, angle = self.wall_mounts[i]
            x, y = map(float, grid.cell_to_world(px, py))
            if accessible(x, y, angle) and all(math.hypot(x-t['x'], y-t['y']) > 1. for t in tags):
                tags.append(dict(id=next(ids), x=x, y=y, normal_deg=angle, height=.24, size=.22))
            if len(tags) == wall_count:
                break
        if len(tags) != wall_count:
            raise UnavailableLayout('Too few accessible fixed wall faces')
        for i in rng.permutation(len(boxes)):
            box = boxes[i]
            ox, oy, rot = poses[box['name']]
            options = self.box_mounts[box['label']]
            for j in rng.permutation(len(options)):
                x, y, angle = options[j]
                wx = ox + math.cos(rot)*x - math.sin(rot)*y
                wy = oy + math.sin(rot)*x + math.cos(rot)*y
                if accessible(wx, wy, angle+box['yaw_deg']):
                    tags.append(dict(id=next(ids), object=box['name'], x=float(x), y=float(y),
                                     normal_deg=angle, height=.24, size=.18))
                    break
            if len(tags) == 3:
                return layout
        raise UnavailableLayout('Too few accessible box faces')


def placement_keys(layout):
    """Identify the four independent placement conditions in world coordinates."""
    boxes = {o['name']: o for o in layout['objects'] if o['label'] in (1, 2)}
    walls, on_boxes = [], []
    for tag in layout['markers']:
        x, y = tag['x'], tag['y']
        if 'object' in tag:
            box = boxes[tag['object']]
            a = math.radians(box['yaw_deg'])
            on_boxes.append((round(box['x']+x*math.cos(a)-y*math.sin(a), 5),
                             round(box['y']+x*math.sin(a)+y*math.cos(a), 5)))
        else:
            walls.append((x, y))
    return {('start', tuple(layout['start'][:2])),
            ('boxes', tuple(sorted((o['x'], o['y']) for o in boxes.values()))),
            ('walls', tuple(sorted(walls))), ('box_markers', tuple(sorted(on_boxes)))}
