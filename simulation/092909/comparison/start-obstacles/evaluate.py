"""Offline-only scoring of departures and completed right-wall laps."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
from trials import HERE, LAYOUT, COORDS, positions, check
sys.path[:0] = [str(HERE.parent/'box-only'), str(HERE.parent/'oracle')]
from report import analyse, archive, load_run, score, write_viewer
from measure import SITES, measures
from sim_clock import event_clock
from sim_world import RecordedWorld


def geometry(grid, start):
    """Distance from footprint to the nearest square cell, and free forward travel."""
    w = RecordedWorld(grid, start)
    rows, cols = np.nonzero(w.cells != 0)
    xy = np.column_stack(grid.cell_to_world(cols,rows))
    gap = np.linalg.norm(np.maximum(abs(xy-start[:2])-w.resolution/2,0.),axis=1).min()-w.radius
    # Sweep the whole disc on the initial heading, stopping at the first blocked step.
    x, y, yaw = start
    for cm in range(1, 2001):
        if not w.clear(x+cm*.01*math.cos(yaw),y+cm*.01*math.sin(yaw)):
            return round(float(gap),3), (cm-1)/100
    raise ValueError('Unbounded start in the recorded room')


def first_metre_sec(trace):
    """First time the measured centre is at least 1 m from its start."""
    distance = np.linalg.norm(trace[:,1:3]-trace[0,1:3],axis=1)
    indices = np.flatnonzero(distance>=1.)
    return round(float(trace[indices[0],0]),2) if len(indices) else None


def perimeter(track):
    """Independent coarse spatial check, applied only to the pre-inspection trace."""
    _,x,y,_ = track.T
    bands = [x >= .75, y >= 10.5, x <= -7.5, y <= -2.5]
    # Require visits in counterclockwise order, allowing any starting side.
    for shift in range(4):
        index = 0
        for band in bands[shift:]+bands[:shift]:
            later = np.flatnonzero(band[index:])
            if not len(later):
                break
            index += int(later[0])+1
        else:
            return True
    return False


def save_events(folder, path):
    """Convert ROS console events to elapsed seconds using the recorded simulation clock."""
    clock = event_clock(folder)
    origin = None
    events = []
    for line in (folder/'console.log').read_text(errors='replace').splitlines():
        match = re.search(r'\[([0-9.]+)\] \[explorer\]: (.*)',line)
        if not match:
            continue
        stamp, message = match.groups()
        if message.startswith('Mission started'):
            origin = clock(stamp)
        elif origin is not None and message.startswith('Right-wall lap reference:'):
            events.append([round(clock(stamp)-origin,3),'lap_reference'])
        elif origin is not None and message.startswith('Right-wall scan control:'):
            state = message.split(' -> ')[-1].rstrip('.')
            events.append([round(clock(stamp)-origin,3),state])
    (path/'transitions.json').write_text(json.dumps(events,indent=1)+'\n')


def measure(name, start, label, source=None, *, output=HERE, expected_duration=680):
    path = output/name/LAYOUT
    if source:
        raw = source/name/LAYOUT
        folder, = raw.glob('20*')
        check(COORDS, folder, start=start)
        archive(folder,path)
        save_events(folder,path)
    data = analyse(path,LAYOUT,COORDS,SITES,box_evidence=True,wall_fallback=True,
                   slam_tour=True,start=start,expected_duration=expected_duration)
    row, trace, after, extra, exposures = data
    grid, _, tags = load_run(path,native=True)
    if (not np.allclose(trace[0,1:3],start[:2],atol=.001,rtol=0.) or
            abs(math.remainder(trace[0,3]-start[2],math.tau)) > .001):
        raise ValueError(f'{name}: start mismatch')
    scores = score(grid,trace,tags,SITES,native=True)
    if source:
        saved, = json.loads((raw/'native.json').read_text()).values()
        assert all(row[s] == saved[s]['at_3'] for s in ('west','east'))
        assert all(row[t+'_samples'] == v['samples'] for t,v in saved['markers'].items())
    counts = {(side,i,j):hits for side in ('west','east') for i,j,hits in scores[side]['sites']}
    events = json.loads((path/'transitions.json').read_text())
    entry = next((t for t,state in events if state=='following'),None)
    row.update(name=f'{name}/{LAYOUT}',case=name,start_label=label,start_x=start[0],
               start_y=start[1],yaw_deg=round(math.degrees(start[2]),2),first_follow_sec=entry)
    if output != HERE or any(state=='lap_reference' for _,state in events):
        entry = next((t for t,state in events if state=='lap_reference'),None)
        row['reference_sec'] = entry
        if entry is None and row['lap']:
            raise ValueError(f'{name}: missing perimeter reference event')
    row['gap_m'],row['forward_m'] = geometry(grid,start)
    row['one_m_sec'] = first_metre_sec(trace)
    row['searches_30s'] = sum(s=='searching_clear_route' and t<=30 for t,s in events)
    row['metres'],row['turn_deg'] = measures(trace)
    before = trace[:len(trace)-len(after)]
    row['entry_x'] = row['entry_y'] = row['nearest_after_150_m'] = None
    if entry is not None and len(before):
        ref = before[np.argmin(abs(before[:,0]-entry)),1:3]
        row['entry_x'],row['entry_y'] = map(float,ref.round(3))
        later = before[before[:,0]>=entry+150.,1:3]
        if len(later):
            row['nearest_after_150_m'] = round(float(np.linalg.norm(later-ref,axis=1).min()),3)
    row['four_bands'] = perimeter(before)
    row['reported_lap'] = row['lap']
    row['false_lap'] = bool(row['lap'] and not row['four_bands'])
    if row['false_lap']:
        row.update(lap=False,completed=False,on_time=False)
    row['eight_faces'] = row['faces1']==row['faces2']==4
    row['tags'] = sum(row[t+'_samples']>=3 for t in ('817','42','43'))
    row['success'] = row['on_time'] and row['eight_faces'] and not row['extra'] and row['tags']==3
    row['mission_wall_sec'] = json.loads((path/'timing.json').read_text())['mission_wall_sec']
    row['recoveries'] = json.loads((path/'summary.json').read_text())['sensor_recovery_count']
    return data, np.array([counts[s[:3]] for s in SITES])


def main(source, output=HERE):
    from charts import export
    results = [measure(n,p,label,source,output=output) for n,(p,label) in positions().items()]
    trials = [t for t,_ in results]
    rows = [t[0] for t in trials]
    with (output/'comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    write_viewer(trials,output/'viewer.html',root=output,title='출발 장애물 실험')
    export(results, output)
    return trials


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path)
    parser.add_argument('--output',type=Path,default=HERE)
    args = parser.parse_args()
    main(args.source, args.output.resolve())
