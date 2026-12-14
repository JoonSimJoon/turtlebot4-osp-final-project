"""Local geometry for tracing a box and obstacles too close to pass between."""
import math

import cv2
import numpy as np

from .right_wall import LEG_MAX_WIDTH_M, bridge_chair_legs, leg_guide_segments
from .wall_perimeter import PerimeterBand


class LegWallEvidence:
    """Remember the aisle-facing virtual boundary in 5 cm map-frame bins."""

    spacing = .05

    def __init__(self):
        self.seen = set()
        self.confirmed = set()
        self.last_stamp = None

    def record(self, segments, pose, stamp):
        if self.last_stamp is not None and stamp-self.last_stamp < 250_000_000:
            return
        self.last_stamp = stamp
        if not segments:
            return
        c, s = math.cos(pose[2]), math.sin(pose[2])
        points = np.vstack([np.linspace(edge.start, edge.end,
                            1+max(1, math.ceil(math.dist(edge.start, edge.end)/self.spacing)))
                            for edge in segments])
        xy = points @ np.array([[c, s], [-s, c]]) + pose[:2]
        bins = set(map(tuple, np.rint(xy/self.spacing).astype(int)))
        self.confirmed.update(self.seen.intersection(bins))
        self.seen.update(bins)

    def points(self):
        return np.asarray(list(self.confirmed)).reshape(-1, 2)*self.spacing


def exclude_leg_wall_boxes(grid, boxes, corners, wall_gap, leg_gap, observed=(), *, perimeter=None):
    """Filter only the inspection targets. Keep the original occupancy grid."""
    if not boxes:
        return []
    if perimeter is None:
        perimeter = PerimeterBand(grid)
    occupied = (np.asarray(grid.data).reshape(grid.height, grid.width) >= 65).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(occupied, connectivity=8)
    legs = []
    for label, (x, y, w, h, _) in enumerate(stats[1:], 1):
        if math.hypot(w-1, h-1)*grid.resolution > LEG_MAX_WIDTH_M:
            continue
        rows, cols = np.nonzero(labels[y:y+h, x:x+w] == label)
        points = np.column_stack(grid.cell_to_world(cols+x, rows+y))
        if perimeter.contains(points).all():
            legs.append(points)
    observed = np.asarray(observed).reshape(-1, 2)
    observed = observed[perimeter.contains(observed)]
    accepted = []
    for box in boxes:
        if not perimeter.contains(box.vertices).any():
            accepted.append(box)
            continue
        polygon = box.vertices.astype(np.float32)
        center = box.vertices.mean(axis=0)
        radius = np.linalg.norm(box.vertices-center, axis=1).max()+wall_gap
        nearby = observed[np.linalg.norm(observed-center, axis=1) <= radius]
        reason = None
        if any(cv2.pointPolygonTest(polygon, tuple(p), True) >= -wall_gap for p in nearby):
            reason = 'near_observed_leg_wall'
        else:
            # Older logs have no scan boundary geometry. Rebuild links only
            # between separate compact returns outside this candidate.
            runs = [leg-center for leg in legs if math.dist(leg[0], center) <= radius+leg_gap+2*LEG_MAX_WIDTH_M
                    and all(cv2.pointPolygonTest(polygon, tuple(p), True) < -grid.resolution/2 for p in leg)]
            # Runs and their straight guide are expressed relative to the box.
            pose = (*center, 0.)
            links = perimeter.supported_edges(bridge_chair_legs(runs, [], leg_gap), pose)
            for link in leg_guide_segments(links, perimeter, pose):
                length = math.dist(link.start, link.end)
                points = center+np.linspace(link.start, link.end, 1+math.ceil(length/grid.resolution))
                if any(cv2.pointPolygonTest(polygon, tuple(p), True) >= -wall_gap for p in points):
                    reason = 'near_mapped_leg_wall'
                    break
        if reason and box.multi_corner_support:
            # The virtual guide can overlap an independently supported box.
            # Only retain the target. Navigation still checks physical clearance.
            for index in box.corner_indices:
                corners[index]['leg_wall_overlap'] = reason
            reason = None
        if reason:
            for index in box.corner_indices:
                if 0 <= index < len(corners):
                    corners[index]['inspection_filter'] = reason
        else:
            accepted.append(box)
    return accepted

def _ellipse(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))


def combined_boundary(grid, vertices, clearance, returns):
    """Join occupied surfaces whose rotation footprints overlap. Unknown stays unknown."""
    cells = np.array([grid.world_to_cell(*p) for p in vertices], dtype=np.int32)
    pad = math.ceil(2.2/grid.resolution)
    lo = np.maximum(cells.min(axis=0)-pad, 0)
    hi = np.minimum(cells.max(axis=0)+pad+1, [grid.width, grid.height])
    if np.any(hi <= lo):
        return None
    data = np.asarray(grid.data).reshape(grid.height, grid.width)[lo[1]:hi[1], lo[0]:hi[0]]
    core = np.zeros(data.shape, np.uint8)
    cv2.fillConvexPoly(core, cells-lo, 1)
    occupied = (data > 25).astype(np.uint8)
    if len(returns):
        c, s = math.cos(grid.origin_yaw), math.sin(grid.origin_yaw)
        offsets = returns-np.array([grid.origin_x, grid.origin_y])
        pixels = np.floor((offsets@np.array([[c,-s],[s,c]]))/grid.resolution).astype(int)-lo
        xs, ys = pixels.T
        inside = (xs >= 0) & (xs < core.shape[1]) & (ys >= 0) & (ys < core.shape[0])
        occupied[ys[inside], xs[inside]] = 1
    external = occupied & (1-cv2.dilate(core, _ellipse(max(1, round(.06/grid.resolution)))))
    if not external.any():
        return None
    inflated = cv2.dilate(core | occupied, _ellipse(math.ceil(clearance/grid.resolution)))
    _, labels = cv2.connectedComponents(inflated)
    x, y = (cells-lo).mean(axis=0).astype(int)
    if not (0 <= x < core.shape[1] and 0 <= y < core.shape[0]) or not core[y,x]:
        return None
    rows, cols = np.nonzero(external & (labels == labels[y,x]))
    if not len(rows):
        return None
    # A boundary cut by our local window might be an entire room wall.
    if min(rows.min(), cols.min()) == 0 or rows.max() == core.shape[0]-1 or cols.max() == core.shape[1]-1:
        return None
    pixels = np.column_stack((cols+lo[0], rows+lo[1])).astype(np.float32)
    support = cv2.convexHull(pixels).reshape(-1, 2)
    corners = [grid.cell_to_world(x+dx,y+dy) for x,y in support for dx in (-.5,.5) for dy in (-.5,.5)]
    hull = cv2.convexHull(np.float32([*vertices,*corners])).reshape(-1, 2)
    centers = np.array([grid.cell_to_world(x,y) for x,y in pixels])
    return hull, centers


def clockwise_ring(hull, gap):
    """Offset every edge, connecting adjacent tangents with arcs around the vertices."""
    vertices = cv2.convexHull(np.float32(hull), clockwise=True).reshape(-1, 2).astype(float)
    edges = np.roll(vertices,-1,axis=0)-vertices
    lengths = np.linalg.norm(edges,axis=1)
    normals = np.column_stack((-edges[:,1], edges[:,0]))/lengths[:,None]
    ring = []
    for i,(a, edge, length, normal) in enumerate(zip(vertices,edges,lengths,normals)):
        # An even count includes the middle of a straight face.
        count = 2*max(1, math.ceil(length/.20))
        ring.extend(a+gap*normal+edge*k/count for k in range(count))
        yaw = math.atan2(normal[1],normal[0])
        nxt = normals[(i+1) % len(vertices)]
        turn = (yaw-math.atan2(nxt[1],nxt[0])) % math.tau
        for angle in np.linspace(yaw,yaw-turn,max(1,math.ceil(turn/.22)),endpoint=False):
            ring.append(a+edge+gap*np.array([math.cos(angle),math.sin(angle)]))
    return np.asarray(ring)
