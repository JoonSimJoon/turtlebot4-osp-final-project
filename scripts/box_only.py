"""Reproducible 092909 layout trials. Used only for scene setup and offline checks."""
import argparse
import csv
import json
import math
from pathlib import Path
import random
import subprocess
import sys

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/tb4_mission'))
from sim_scene import BUNDLED, compose_layout
from sim_world import RecordedWorld
from simulate import scene_layout
from tb4_mission.map_io import load_map_yaml

ROOT = BUNDLED.parents[1]
BASE = BUNDLED/'layout.yaml'
CASES = BUNDLED/'comparison/box-only/cases.csv'
BOXES = ('box-1', 'box-2')
PRESETS = {
    'shift': (-5.95, -.5, -2.65, 4.75),
    'close': (-3.30, 4.65, -2.05, 4.82),
    'far': (-5.95, -3.35, -3.45, 9.0),
    'posts': (-5.95, 5.05, -.50, 2.25),
}


def layouts(seed=92909, count=10):
    """Choose cell centres on the original floor, retaining every post."""
    base = scene_layout(BASE)
    boxes = {o['name']: (o['x'], o['y']) for o in base['objects'] if o['name'] in BOXES}
    static = [o for o in base['objects'] if o['name'] not in BOXES]
    floor, start, _, _ = compose_layout(dict(base, objects=static, markers=[]))
    free = (floor.data.reshape(floor.height, floor.width) == 0).astype('uint8')
    clearance = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)*floor.resolution
    rows, cols = np.where(clearance >= .75)
    points = [tuple(round(float(x), 5) for x in floor.cell_to_world(c, r)) for r, c in zip(rows, cols)]
    pools = [[p for p in points if -6.5 <= p[0] <= 1 and -3.5 <= p[1] <= 9.5
              and 2.05 <= math.dist(p, boxes[name]) <= 3.95 and math.dist(p, start[:2]) >= 1.5
              and min(math.dist(p, pos) for pos in boxes.values()) >= 1.5] for name in BOXES]
    rng = random.Random(seed)
    yield from PRESETS.items()
    previous = []
    for i in range(count):
        for _ in range(10000):
            a, b = (rng.choice(pool) for pool in pools)
            if math.dist(a, b) < 1.6 or any(math.dist(a, u) < .6 and math.dist(b, v) < .6
                                          for u, v in previous):
                continue
            previous.append((a, b))
            yield f'random{i+1:02d}', (*a, *b)
            break
        else:
            raise ValueError('No valid pairs left for this seed')


def check(coords, directory=None, *, start=None):
    """Validate setup or compare the actual recorded world against the requested one."""
    spec = scene_layout(BASE, coords[:2], coords[2:], start=start)
    grid, start, poses, markers = compose_layout(spec)
    RecordedWorld(grid, start)
    if directory is not None:
        world = directory/'world'
        metadata = json.loads((directory/'simulation.json').read_text())
        if tuple(metadata['start']) != start or yaml.safe_load((world/'layout.yaml').read_text()) != spec:
            raise ValueError(f'{directory}: unexpected object or start change')
        actual = load_map_yaml(world/'map.yaml')
        if (actual.width, actual.height) != (grid.width, grid.height) or not np.array_equal(actual.data, grid.data):
            raise ValueError(f'{directory}: world occupancy changed')
        for attr in ('origin_x', 'origin_y', 'origin_yaw', 'resolution'):
            if not math.isclose(getattr(actual, attr), getattr(grid, attr), abs_tol=1e-7):
                raise ValueError(f'{directory}: map geometry changed')
        recorded = json.loads((world/'markers.json').read_text())
        if len(recorded) != len(markers) or any(a['id'] != b['id'] or
                any(not math.isclose(a[k], b[k], abs_tol=1e-7) for k in a)
                for a, b in zip(markers, recorded)):
            raise ValueError(f'{directory}: marker mismatch')
    return [poses[b][:2] for b in BOXES]


def cases():
    with CASES.open() as source:
        rows = csv.DictReader(source)
        return {r['name']: tuple(float(r[k]) for k in ('x1', 'y1', 'x2', 'y2')) for r in rows}


def run(directory, coords, planner='marker', box_evidence=False, wall_fallback=False, *, start=None, compact_survey=False,
        wall_faces=False, duration=680):
    """Run a fresh mission with box coordinates and an optional simulator start pose."""
    directory.mkdir(parents=True, exist_ok=False)
    subprocess.run(['./start.sh', 'simulate', '--fast', '--box-planner', planner, '--duration', str(duration),
                    *(['--wall-faces'] if wall_faces else []),
                    *(['--compact-survey'] if compact_survey else []),
                    *(['--box-evidence'] if box_evidence else []),
                    *(['--box-wall-fallback'] if wall_fallback else []),
                    *(['--start', *map(str, start)] if start is not None else []),
                    '--box1', *map(str, coords[:2]), '--box2', *map(str, coords[2:]),
                    '--output-root', str(directory)], cwd=ROOT, check=True)
    trial, = directory.glob('20*')
    check(coords, trial, start=start)
    subprocess.run(['./start.sh', 'analyze', str(trial), '--no-replay'], cwd=ROOT, check=True)
    subprocess.run(['./start.sh', 'score', str(trial), '--native',
                    '--output', str(directory/'native.json')], cwd=ROOT, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='092909 고정 배치에서 상자 두 개만 옮기는 실험')
    parser.add_argument('names', nargs='*', help='실험 이름 목록. 생략하면 모든 배치 선택')
    parser.add_argument('--start', nargs=3, type=float, metavar=('X', 'Y', 'YAW'),
                        help='가상 환경의 출발 자세 (m, m, rad)')
    parser.add_argument('--run', type=Path, metavar='DIR', help='새 결과 폴더에 주행 및 분석. 생략하면 배치만 검사')
    parser.add_argument('--box-evidence', action='store_true', help='인접한 두 변과 라이다 반복 관측 검증')
    parser.add_argument('--box-wall-fallback', action='store_true', help='벽 주행 표본이 빠지면 SLAM 벽 거리 사용')
    parser.add_argument('--box-planner', choices=('marker', 'marker-look', 'slam-tour'), default='marker')
    args = parser.parse_args()
    if args.box_wall_fallback and not args.box_evidence:
        parser.error('--box-wall-fallback requires --box-evidence')
    options = cases()
    for name in args.names or options:
        if name not in options:
            parser.error(f'Unknown trial {name}')
        coords = options[name]
        a, b = check(coords, start=args.start)
        print(f'{name:10}  box-1 {a[0]:6.2f} {a[1]:6.2f}   box-2 {b[0]:6.2f} {b[1]:6.2f}', flush=True)
        if args.run:
            run(args.run.expanduser().resolve()/name, coords, args.box_planner, args.box_evidence,
                args.box_wall_fallback, start=args.start)
