"""Offline geometric reference tours. No ROS inputs, recorded trajectory or marker list."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, permutations
import math
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse.csgraph import dijkstra

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]/'scripts'))
from sim_scene import BUNDLED, layers
from sim_world import RecordedWorld, camera_calibration
from score_exposure import Exposure, side_sites
from tb4_mission.box_inspection import Box, BoxInspection
from tb4_mission.launch_config import smoothing_limits
from tb4_mission.map_io import load_map_yaml

CAL = camera_calibration(BUNDLED, 640)
W, _, K = CAL[:3]
ANGLES = tuple(math.atan((K[2]-i*(W-1))/K[0]) for i in (.08,.92))
LIMITS = smoothing_limits(.23,.6)
R = RecordedWorld.radius
SITES = list(side_sites(layers()[2]))
STEP = .1


@dataclass(frozen=True)
class View:
    xy: tuple
    yaw: float
    kind: str
    mask: int = 0  # full faces of the respective box
    dwell: float = .4


def profile(distance, axis):
    """Zero-speed endpoints, acceleration and braking plateaux, 10 Hz aligned."""
    if distance < 1.e-8:
        return 0., 0., 0., 0.
    acc, brake = LIMITS['max_accel'][axis], -LIMITS['max_decel'][axis]
    peak = min(LIMITS['max_velocity'][axis], math.sqrt(2*distance/(1/acc+1/brake)))
    ta, tb = peak/acc, peak/brake
    duration = distance/peak+(ta+tb)/2
    return duration, ta, tb, peak


def seconds(distance, axis):
    return math.ceil(profile(distance, axis)[0]*10)/10


def bearing(a, b):
    return math.atan2(b[1]-a[1], b[0]-a[0])


def turn(a, b):
    return math.remainder(b-a, math.tau)


def rectangle(grid, label, anchor):
    """Transport the box's occupied footprint to the requested axis-aligned layout."""
    _, labels, _ = layers()
    y, x = np.nonzero(labels == label)
    x, y = x-(x.min()+x.max())//2, y-(y.min()+y.max())//2
    centre, size, angle = cv2.minAreaRect(np.column_stack([x, y]).astype(np.float32))
    vertices = cv2.boxPoints((centre, (size[0]+1, size[1]+1), angle))
    return Box(anchor+vertices.astype(float)*grid.resolution)


def box_model(grid, box):
    return BoxInspection(box, ANGLES, (.08, 0., 0.), R)


def wall_views(grid, safe, side):
    """Cover all sampled points visible from the bank, then suppress redundant stations."""
    normal = 1 if side == 'west' else -1
    x0, x1 = (-8.6, -6.45) if normal == 1 else (.05, 2.25)
    xs, ys = np.meshgrid(np.arange(x0, x1, .2), np.arange(-5., 14.1, .2))
    xy = np.column_stack((xs.ravel(), ys.ravel()))
    xy = xy[[safe(p) for p in xy]]
    angles = (math.pi if normal == 1 else 0.) + np.deg2rad([-55, -36, -18, 0, 18, 36, 55])
    n = len(angles)
    def visibility(points):
        poses = np.column_stack((np.arange(len(points)*n), np.repeat(points, n, axis=0), np.tile(angles,len(points))))
        camera = Exposure(grid, poses, CAL)
        visible = np.zeros((len(poses), len(SITES)), dtype=bool)
        for j, (label, _, _, x, y, _) in enumerate(SITES):
            if side == label:
                hits = camera.times(x, y, math.pi if normal == -1 else 0., .22)
                visible[hits.astype(int), j] = True
        return visible.reshape(len(points), n, -1)

    visible = visibility(xy)
    # Search near occlusion boundaries at native grid spacing for missed sites.
    extra = []
    u,v = np.meshgrid(np.arange(.35,1.9,.05), np.arange(-1.7,1.71,.05))
    for j, (label, _, _, x, y, _) in enumerate(SITES):
        if label != side or visible[:,:,j].any():
            continue
        points = np.column_stack((x+normal*u.ravel(),y+v.ravel()))
        points = points[[safe(p) for p in points]]
        if not len(points):
            continue
        yaw = np.arctan2(y-points[:,1], x-points[:,0])
        cam = Exposure(grid, np.column_stack((np.arange(len(points)),points,yaw)), CAL)
        ids = cam.times(x,y,math.pi if normal == -1 else 0.,.22).astype(int)
        extra.extend(points[ids])
    if extra:
        xy = np.vstack((xy, extra))
        visible = np.vstack((visible,visibility(np.array(extra))))
    # Cover with one or two optical bearings at a station. Prefer the least
    # additional turning to resume the right-hand traversal of that side.
    heading = -math.pi/2 if normal == 1 else math.pi/2
    options = [(j,) for j in range(n)] + list(combinations(range(n), 2))
    costs, masks = [], []
    for js in options:
        angle = max(abs(turn(angles[j], heading)) for j in js)
        costs.append(3.0 + 2*angle/.6 + (1.1 if len(js)==2 else 0.))
        masks.append(visible[:, js].any(axis=1))
    masks = np.array(masks)
    costs = np.array(costs)[:, None]
    lane = -7.55 if normal == 1 else .9
    costs = costs + 2.4*abs(xy[:, 0]-lane)
    # Collapse equal visibility sets before the binary covering solve.
    flat = masks.reshape(-1, len(SITES))
    index = np.nonzero(flat.any(1))[0]
    index = index[np.argsort(costs.ravel()[index], kind='stable')]
    _, first = np.unique(np.packbits(flat[index],axis=1), axis=0, return_index=True)
    ids = index[first]
    can = flat[ids].any(0)
    result = milp(costs.ravel()[ids], integrality=1, bounds=Bounds(0.,1.),
                  constraints=LinearConstraint(csr_matrix(flat[ids][:,can].T, dtype=float), 1., np.inf),
                  options={'mip_rel_gap': .001})
    if not result.success:
        raise RuntimeError(result.message)
    selected = [np.unravel_index(k, costs.shape) for k in ids[result.x > .5]]
    counts = sum(masks[k,i].astype(int) for k,i in selected)
    stops = []
    for k, i in reversed(selected):
        counts -= masks[k,i]
        js = options[k]
        need = masks[k,i] & (counts == 0)
        if not need.any():
            continue
        for j in sorted(range(n), key=lambda u: abs(turn(angles[u], heading))):
            if visible[i,j,need].all():
                js = (j,)
                break
        counts += visible[i,js,:].any(axis=0)
        stops.append([View(tuple(xy[i]), angles[j], side) for j in js])
    return sorted(stops, key=lambda s: s[0].xy[1])


def box_views(grid, safe, box, label):
    """Try opposite diagonals and single-side viewpoints. Do not use tag poses."""
    inspector = box_model(grid, box)
    center = box.vertices.mean(0)
    candidates = {}
    for deg in range(0, 360, 4):
        theta = math.radians(deg)
        axis = np.array([math.cos(theta), math.sin(theta)])
        for radius in (.88, 1.06, 1.24, 1.4):
            p = center + radius*axis
            if not safe(p):
                continue
            camera = p-.08*axis
            yaw = theta-math.pi
            mask, angles = 0, []
            for side in range(4):
                m, normal = box.face(side)
                cosine = (camera-m)@normal/np.linalg.norm(camera-m)
                if cosine >= .5 and inspector._visible(grid, camera, yaw, side):
                    mask |= 1 << side
                    angles.append(cosine)
            if mask:
                quality = min(angles)-.16*abs(radius-1.15)
                candidates.setdefault(mask, []).append((quality, View(tuple(p), yaw, label, mask, .8)))
    # Keep diverse viewpoints per side mask, ranked by worst incidence.
    bank = {}
    for mask, items in candidates.items():
        bank[mask] = []
        for q, view in sorted(items, key=lambda t:-t[0]):
            if all(math.dist(view.xy, other.xy) >= .23 for other in bank[mask]):
                bank[mask].append(view)
                if len(bank[mask]) == 3:
                    break
    return bank


def load_geometry(directory):
    import yaml
    grid = load_map_yaml(directory/'world/map.yaml')
    layout = yaml.safe_load((directory/'world/layout.yaml').read_text())
    assert tuple(layout['start']) == (0.,0.,0.)
    boxes = []
    for o in layout['objects']:
        if o['name'] in ('box-1', 'box-2'):
            assert o['yaw_deg'] == 0 and o['label'] == len(boxes)+1
            xy = grid.cell_to_world(*grid.world_to_cell(o['x'],o['y']))
            boxes.append(rectangle(grid, o['label'], np.array(xy)))
    return grid, boxes


class Roads:
    def __init__(self, grid):
        self.g = grid
        raw = (grid.data.reshape(grid.height, grid.width)==0).astype(np.uint8)
        # Account for cell extent, quantisation and sampling between endpoints.
        self.dist = cv2.distanceTransform(raw, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)*grid.resolution
        free = self.dist >= R+.085
        _, labels = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
        self.free = (labels == labels[grid.world_to_cell(0,0)[::-1]]) & free
        assert self.safe((0.,0.))
        self.origin = np.array([grid.origin_x, grid.origin_y])

    def safe(self, p):
        x, y = self.g.world_to_cell(*p)
        return self.g.inside(x,y) and self.free[y,x]

    def prepare(self, views):
        points = sorted(set(v.xy for v in views))
        h,w = self.free.shape
        ids = np.full((h,w), -1)
        ys,xs = np.nonzero(self.free)
        ids[ys,xs] = np.arange(len(xs))
        self.centres = np.column_stack(self.g.cell_to_world(xs,ys))
        self.nodes = {p:int(ids[self.g.world_to_cell(*p)[::-1]]) for p in points}
        self.indices = {p:i for i,p in enumerate(points)}
        assert min(self.nodes.values()) >= 0
        links = []
        for dx,dy in ((1,0),(0,1),(1,1),(1,-1)):
            a = ids[ys,xs]
            b = ids[(ys+dy)%h,(xs+dx)%w]
            good = (b>=0) & (ys+dy>=0) & (ys+dy<h) & (xs+dx<w)
            links.append((a[good],b[good],np.full(good.sum(), math.hypot(dx,dy))))
        i,j,c = map(np.concatenate,zip(*links))
        graph = csr_matrix((c,(i,j)),shape=(len(xs),len(xs)))
        _, self.pred = dijkstra(graph, directed=False, indices=list(self.nodes.values()), return_predecessors=True)
        self.leg = lru_cache(None)(self._leg)
        self.path = lru_cache(None)(self._path)

    def straight(self, a, b):
        steps = math.ceil(math.dist(a,b)/.023)+1
        pix = np.floor((np.linspace(a,b,steps)-self.origin)/self.g.resolution).astype(int)
        return self.free[pix[:,1],pix[:,0]].all()

    def _path(self, a, b):
        if a == b:
            return (a,)
        if self.straight(a,b):
            return a,b
        i = self.nodes[b]
        pred = self.pred[self.indices[a]]
        seq = []
        while i != self.nodes[a]:
            i = int(pred[i])
            if i < 0:
                raise ValueError('Disconnected path')
            seq.append(i)
        line = [a]+list(map(tuple,self.centres[seq[-2::-1]]))+[b]
        out, start = [a], 0
        while start < len(line)-1:
            lo, hi = start+1, len(line)-1
            if self.straight(out[-1],line[hi]):
                lo = hi
            else:
                while hi-lo>1:
                    mid = (lo+hi)//2
                    if self.straight(out[-1],line[mid]):
                        lo = mid
                    else:
                        hi = mid
            out.append(line[lo])
            start = lo
        return tuple(out)

    def _leg(self, a, b):
        def cost(line):
            yaw, time = a.yaw, b.dwell
            for p,q in zip(line, line[1:]):
                heading = bearing(p,q)
                time += seconds(abs(turn(yaw,heading)),2)+seconds(math.dist(p,q),0)
                yaw = heading
            return time+seconds(abs(turn(yaw,b.yaw)),2)
        paths = [self.path(a.xy,b.xy)]
        if len(paths[0])>2:
            paths.append(tuple(reversed(self.path(b.xy,a.xy))))
        return min((cost(p), p) for p in paths)

    def time(self, views):
        return sum(self.leg(a,b)[0] for a,b in zip(views,views[1:]))


def alternatives(road, sequences):
    # Preserve only the least expensive internal tour per pair of endpoints.
    best = {}
    for path in sequences:
        t = road.time(path)
        key = path[0],path[-1]
        if key not in best or t < best[key][0]:
            best[key] = t, path
    return list(best.values())


def box_options(road, bank):
    from itertools import product
    def covers():
        for n in range(2,5):
            for masks in combinations(bank,n):
                if np.bitwise_or.reduce(masks) != 15:
                    continue
                if any(np.bitwise_or.reduce(masks[:i]+masks[i+1:]) == 15 for i in range(n)):
                    continue
                for group in product(*(bank[k] for k in masks)):
                    yield from permutations(group)
    result = alternatives(road, covers())
    if not result:
        raise ValueError('No full box survey with the current views')
    return result


def wall_options(road, stops, reverse_allowed):
    from itertools import product
    def orders():
        for group in product(*(permutations(s) for s in stops)):
            seq = sum(group, ())
            yield seq
            if reverse_allowed:
                yield seq[::-1]
    return alternatives(road, orders())


def order(road, initial, groups, fixed=False):
    """Subset DP with endpoint costs for directed blocks. No terminal return unless specified."""
    states = {(0, initial): (0.,(initial,))}
    for _ in range(len(groups)):
        next_states = {}
        for (mask,last),(time,path) in states.items():
            for i, choices in enumerate(groups):
                if mask & (1<<i):
                    continue
                for dt, subpath in choices:
                    cost = time + road.leg(last,subpath[0])[0] + dt
                    key = mask|(1<<i), subpath[-1]
                    if key not in next_states or cost < next_states[key][0]:
                        next_states[key] = cost,path+subpath
                if fixed:
                    break
        states = next_states
    return min(states.values(),key=lambda item:item[0])


def design(grid, boxes):
    road = Roads(grid)
    west, east = [wall_views(grid, road.safe, side) for side in ('west','east')]
    banks = [box_views(grid, road.safe, box, 'box'+str(i+1)) for i,box in enumerate(boxes)]
    start = View((0.,0.),0.,'start',dwell=0.)
    def gate(x,y,yaw,kind):
        # Nearest collision-free approach to each perimeter passage.
        if road.safe((x,y)):
            p = x,y
        else:
            iy,ix = np.nonzero(road.free)
            points = np.column_stack(grid.cell_to_world(ix,iy))
            p = tuple(points[np.argmin(np.linalg.norm(points-[x,y],axis=1))])
        return View(p,yaw,kind,dwell=0.)
    east_gate = gate(1.,0.,math.pi/2,'lap')
    north = gate(-3.35,11.6,math.pi,'north')
    south = gate(-3.35,-3.9,0.,'south')
    road.prepare([start,east_gate,north,south]+[v for s in west+east for v in s]+
                 [v for bank in banks for items in bank.values() for v in items])
    groups = [box_options(road,bank) for bank in banks]
    # North along the east wall, west through the north corridor, south down
    # the west wall, then east through the south corridor and back to the gate.
    def split(stations, limits):
        prev = -math.inf
        for end in [*limits,math.inf]:
            block = [s for s in stations if prev<=s[0].xy[1]<end]
            if block:
                yield block
            prev = end
    ew = list(split(east,[-.01,3.,8.5]))
    ww = list(split(west,[1.,7.]))
    loop = [[[east_gate]],*ew[1:],[[north]],*[list(reversed(b)) for b in reversed(ww)],[[south]],ew[0],[[east_gate]]]
    lap_sec, lap = order(road,start,[wall_options(road,b,False) for b in loop],fixed=True)
    _, tail = order(road,east_gate,groups)
    _, free = order(road,start,[wall_options(road,b,True) for b in ew+ww]+groups)
    loop_path = trim(road, lap+tail[1:])
    last_gate = max(i for i,v in enumerate(loop_path) if v.kind=='lap')
    return road, loop_path, trim(road, free), road.time(loop_path[:last_gate+1])


def trajectory(road, path):
    """Sample all acceleration-limited in-place turns, advances and holds at 10 Hz."""
    samples = [[*path[0].xy,path[0].yaw]]
    visits = []
    def move(end,axis):
        p = np.array(samples[-1])
        change = np.array(end)-p
        change[2] = turn(p[2],end[2])
        distance = np.linalg.norm(change)
        duration,ta,tb,v = profile(distance,axis)
        if duration == 0:
            return
        steps = math.ceil(10*duration)
        t = np.linspace(0,duration,steps+1)[1:]
        progress = np.where(t<ta, v*t*t/(2*ta), np.where(t>duration-tb,
                            distance-v*(duration-t)**2/(2*tb), v*(t-ta/2)))
        samples.extend(p+np.outer(progress/distance,change))
    for a,b in zip(path,path[1:]):
        time,line = road.leg(a,b)
        before = len(samples)
        for p,q in zip(line,line[1:]):
            yaw = bearing(p,q)
            move((*p,yaw),2)
            move((*q,yaw),0)
        move((*b.xy,b.yaw),2)
        visits.append((len(samples)-1,b))
        samples.extend([samples[-1]]*round(10*b.dwell))
        assert len(samples)-before == round(time*10)
    return np.column_stack((np.arange(len(samples))*.1,samples)),visits


def trim(road, path):
    """Local time descent using the actual 10 Hz wall exposures during manoeuvres."""
    # Use full-length paths here. The mission deadline is applied independently
    # when reporting the results. No tag geometry is used to prune stops.
    @lru_cache(None)
    def leg_counts(a,b):
        track,_ = trajectory(road,(a,b))
        poses = track[1:]
        counts = np.zeros(len(SITES), dtype=np.int32)
        if not len(poses):
            return counts
        cam = Exposure(road.g,poses,CAL)
        lo,hi = poses[:,1:3].min(0)-1.89,poses[:,1:3].max(0)+1.89
        for i,(_,_,_,x,y,n) in enumerate(SITES):
            if lo[0]<=x<=hi[0] and lo[1]<=y<=hi[1]:
                counts[i] = len(cam.times(x,y,0. if n==1 else math.pi,.22))
        return counts

    counts = sum(leg_counts(a,b) for a,b in zip(path,path[1:]))
    required = counts >= 3
    while True:
        best = .01
        choice = None
        for i,v in enumerate(path):
            if v.kind not in ('east','west'):
                continue
            # A missing terminal waypoint is an admissible open ending on B.
            a = path[i-1]
            suffix = path[i+1:i+2]
            original = (a,v)+suffix
            before = road.time(original)
            old_hits = sum(leg_counts(x,y) for x,y in zip(original,original[1:]))
            candidates = [()] + [(View(v.xy,v.yaw+math.radians(delta),v.kind),)
                                 for delta in (-30,-15,15,30)]
            for replacement in candidates:
                sub = (a,)+replacement+suffix
                gain = before-road.time(sub)
                if gain <= best:
                    continue
                after = counts-old_hits+sum(leg_counts(x,y) for x,y in zip(sub,sub[1:]))
                if np.all(after[required] >= 3):
                    best, choice = gain,(path[:i]+replacement+path[i+1:],after)
        if choice is None:
            return path
        path,counts = choice
