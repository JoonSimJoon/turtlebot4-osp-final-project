"""Plan without markers, then rescore oracle and SLAM traces on each identical world."""
import argparse
import csv
import gzip
import json
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from plan import (HERE, SITES, CAL, LIMITS, RecordedWorld, box_model, design, load_geometry,
                  trajectory)
from score_exposure import load_run, score
from box_only import cases, check


PREVIOUS = HERE.parent/'box-evidence'
MODES = 'A','B','C'


def measures(track):
    d = np.diff(track, axis=0)
    return round(np.linalg.norm(d[:,1:3], axis=1).sum(), 2), round(np.rad2deg(abs(np.unwrap(track[:,3])[1:]-
                           np.unwrap(track[:,3])[:-1]).sum()), 1)


def verify_motion(grid, trace, path, lap):
    assert np.allclose(trace[0], 0.)
    dt = np.diff(trace[:,0])
    assert np.allclose(dt,.1)
    v = np.linalg.norm(np.diff(trace[:,1:3],axis=0),axis=1)/dt
    w = np.diff(np.unwrap(trace[:,3]))/dt
    for i, speeds in [(0,v),(2,abs(w))]:
        dv = np.diff(np.r_[0.,speeds,0.])/.1
        assert speeds.max() <= LIMITS['max_velocity'][i]+1e-6
        assert dv.max() <= LIMITS['max_accel'][i]+1e-6
        assert dv.min() >= LIMITS['max_decel'][i]-1e-6
    assert not ((v>1.e-5) & (abs(w)>1.e-5)).any()
    world = RecordedWorld(grid, (0.,0.,0.))
    # Sample the swept disk along every straight segment at <= 1.15 cm.
    points = trace[:,1:3]
    for p in np.vstack([points, .5*(points[:-1]+points[1:])]):
        if not world.clear(*p):
            raise ValueError(f'Collision at {p}')
    if lap:
        gates = [v for v in path if v.kind in ('lap','north','south')]
        assert [v.kind for v in gates] == ['lap','north','south','lap']
        assert gates[0] == gates[-1]
        assert np.allclose(trace[round(lap*10),1:3], gates[0].xy)
        assert np.allclose(np.cos(trace[round(lap*10),3]-gates[0].yaw),1.)
    for i in (1,2):
        assert np.bitwise_or.reduce([v.mask for v in path if v.kind=='box'+str(i)]) == 15


def held_faces(grid, trace, box):
    """Common geometric replay on known fitted faces. Independent of logged controller credit."""
    run = box_model(grid,box)
    t, x, y, a = trace.T
    xy = np.column_stack((x+.08*np.cos(a),y+.08*np.sin(a)))
    near = np.linalg.norm(xy-box.vertices.mean(0),axis=1)<2.22
    # Seven 10 Hz samples span 0.6 s. Keep a tight position and heading tolerance.
    still = (np.linalg.norm(xy[6:]-xy[:-6],axis=1)<.018) & (np.cos(a[6:]-a[:-6])>math.cos(math.radians(3)))
    credit = [0]*4
    for i in np.flatnonzero(near[:-6] & still):
        if (t[i+6]-t[i]>.61 or np.max(np.linalg.norm(xy[i:i+7]-xy[i],axis=1))>.018
                or min(np.cos(a[i:i+7]-a[i])) < math.cos(math.radians(3))):
            continue
        for j in range(4):
            for k in range(3):
                if credit[j] & (1<<k):
                    continue
                if all(run._visible(grid,xy[p],a[p],j,k) for p in (i,i+3,i+6)):
                    credit[j] |= 1<<k
        if min(credit)==7:
            break
    return credit.count(7)


def measure(name, directory, route, trace, grid, tags, boxes, elapsed, lap, events, actual):
    stats = score(grid,trace,tags,SITES,native=True)
    distance, rotation = measures(trace)
    row = dict(name=name, mode=route, end_sec=round(elapsed,1), metres=distance, turn_deg=rotation,
               status=actual['reason'] if route=='C' else 'estimated',
               lap_sec=None if lap is None else round(lap,1),
               post_lap_sec=None if lap is None else round(elapsed-lap,1),
               west=stats['west']['at_3'], east=stats['east']['at_3'])
    row['walls_pct'] = round(100*(row['west']+row['east'])/len(SITES),1)
    for tag,v in stats['markers'].items():
        row['samples_'+tag] = v['samples']
    row['box_tags'] = sum(row['samples_'+tag]>=3 for tag in ('42','43'))
    for i,box in enumerate(boxes,1):
        credit = held_faces(grid,trace,box)
        row[f'geometry_faces{i}'] = credit
        row[f'faces{i}'] = ((actual['boxes'][f'box-{i}'] or {}).get('viewed_faces',0) if route=='C' else credit)
    if route != 'C':
        assert row['geometry_faces1']==row['geometry_faces2']==4, row
    row['missed'] = sum(v is None for v in actual['boxes'].values()) if route=='C' else None
    row['extra'] = len(actual['unmatched_estimates_world_xy']) if route=='C' else None
    row['box_order'] = ','.join(dict.fromkeys(v.kind[-1] for _,v in events if v.mask)) if route!='C' else None
    row['waypoints'] = len(events) if route!='C' else None
    counts = {(side,i,j):c for side in ('west','east') for i,j,c in stats[side]['sites']}
    hits = [counts[s[:3]] for s in SITES]
    details = dict(row=row, counts=hits, events=[dict(index=i, kind=v.kind, mask=v.mask) for i,v in events])
    if route!='C':
        text = 'sec,x,y,yaw\n'+''.join('%.1f,%.7f,%.7f,%.8f\n'%tuple(p) for p in trace)
        (directory/f'{route}.csv.gz').write_bytes(gzip.compress(text.encode(),mtime=0))
    return details


def evaluate(name):
    directory = HERE/'traces'/name
    directory.mkdir(parents=True,exist_ok=True)
    source = PREVIOUS/name
    grid,boxes = load_geometry(source)
    road, a, b, lap = design(grid, boxes)
    proposals = []
    for path, boundary in ((a,lap),(b,None)):
        trace,events = trajectory(road,path)
        verify_motion(grid,trace,path,boundary)
        assert abs(trace[-1,0]-road.time(path)) < 1e-5
        proposals.append((trace,trace[-1,0],boundary,events))
    # Only now load the attached IDs, simulator trajectory and mission results.
    check(cases()[name],source)
    _,measured,tags = load_run(source,native=True)
    actual = json.loads((source/'sim-evaluation.json').read_text())
    proposals.append((measured,actual['mission_sec'],actual['wall_lap_sec'],[]))
    data = [measure(name,directory,route,track,grid,tags,boxes,end,boundary,visits,actual)
            for route,(track,end,boundary,visits) in zip(MODES,proposals)]
    (directory/'summary.json').write_text(json.dumps(data,indent=1)+'\n')
    rows = [d['row'] for d in data]
    print(name, [(r['end_sec'],r['metres'],r['walls_pct'],r['geometry_faces1'],r['geometry_faces2'],r['box_tags']) for r in rows],flush=True)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('names',nargs='*')
    args = p.parse_args()
    names = args.names or list(cases())
    if not set(names) <= set(cases()):
        p.error('unknown layout')
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = [r for group in pool.map(evaluate,names) for r in group]
    if not args.names:
        with (HERE/'comparison.csv').open('w') as f:
            writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
