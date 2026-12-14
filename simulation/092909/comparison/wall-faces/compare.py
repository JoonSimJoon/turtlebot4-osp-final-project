"""Rescore 092909 wall and box trials from their native 10 Hz traces, without ROS."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/'perimeter-entry'
sys.path.insert(0, str(HERE.parent/'start-obstacles'))
from evaluate import measure
from trials import LAYOUT, positions
from report import load_run, write_viewer
from measure import SITES, load_geometry
from score_exposure import Exposure, camera_calibration, BUNDLED, turn_log


def assess(case, folder, source=None, *, revisit=False):
    from axis_trials import CASES
    pose, label = CASES[case] if folder==HERE/'axis' else positions()[case]
    dense = folder != PRIOR
    trial, short_counts = measure(case, pose, label, source, output=folder,
                                    expected_duration=1800 if revisit else (1200 if dense else 680))
    row, trace, after, extra, _ = trial
    path = folder/row['name']
    params = json.loads((path/'simulation.json').read_text())['parameters']
    if ((params.get('wall_faces') == 'true') != dense or params.get('compact_survey') == 'true'):
        raise ValueError(f'{case}: survey setting mismatch')
    grid, _, markers = load_run(path, native=True)
    cam = Exposure(grid, trace, camera_calibration(BUNDLED,640))
    row['mode'] = 'wall-faces' if dense else 'perimeter-entry'
    if folder==HERE/'axis':
        row['mode']='long-axis'
    row['sweeps'] = len(turn_log(path)[1])
    row['walls_600_pct'] = row['walls_pct']
    row['tags_600'] = row['tags']
    if revisit:
        log = (path/'console.log').read_text().splitlines()
        choices = [json.loads(line.split('Wall revisit: ',1)[1]) for line in log if 'Wall revisit: {' in line]
        if row['completed'] and not choices:
            raise ValueError(f'{case}: missing wall revisit start')
        row.update(mode='wall-revisit', before_sec=choices[0]['elapsed'] if choices else row['end_sec'],
                   attempts=sum(c['goal'] is not None for c in choices),
                   sweeps_done=sum('Wall revisit: sweep complete.' in line for line in log),
                   skipped=sum('Wall revisit: skipped' in line for line in log))
    counts, sites = [], []
    for index,(side,i,j,x,y,normal) in enumerate(SITES):
        checks = {}
        times = cam.times(x,y,0. if normal == 1 else math.pi,.22,counts=checks)
        if np.count_nonzero(times<=600) != short_counts[index]:
            raise ValueError(f'{case}: mismatched wall samples')
        if len(times)>=3:
            status = 'seen'
        elif checks['near']<3:
            status = 'distance'
        elif checks['angle']<3:
            status = 'incidence'
        elif checks['fov']<3:
            status = 'framing'
        else:
            status = 'occluded'
        sites.append(dict(case=case,mode=row['mode'],side=side,i=i,j=j,x=x,y=y,
                          samples_600=int(short_counts[index]),samples=len(times),status=status))
        if revisit:
            sites[-1]['before_samples'] = int(np.count_nonzero(times<=row['before_sec']))
            sites[-1]['third_sec'] = round(float(times[2]), 2) if len(times)>=3 else None
        counts.append(len(times))
    for side in ('west','east'):
        on_side = [v for v in sites if v['side']==side]
        row[side+'_600'] = row[side]
        row[side] = sum(v['status']=='seen' for v in on_side)
        assert row[side] >= row[side+'_600']
    row['walls_pct'] = round(100*(row['west']+row['east'])/len(SITES),1)
    exposures = {}
    for tag in markers:
        key = str(tag['id'])
        times = cam.times(tag['x'],tag['y'],tag['normal_rad'],tag['size'],tag['height'])
        assert np.count_nonzero(times<=600)==row[key+'_samples']
        if revisit:
            row[key+'_before'] = int(np.count_nonzero(times<=row['before_sec']))
        row[key+'_600'] = row[key+'_samples']
        row[key+'_samples'] = len(times)
        row[key+'_third_sec'] = float(times[2]) if len(times)>=3 else None
        exposures[key] = np.searchsorted(trace[:,0],times).tolist()
    row['tags'] = sum(len(v)>=3 for v in exposures.values())
    row['all_faces'] = bool(row['lap'] and not row['missed'] and not row['extra'] and row['eight_faces'])
    row['complete_views'] = row['all_faces'] and row['tags']==3
    return (row,trace,after,extra,exposures), np.array(counts), sites


def write_table(name, rows, columns=None):
    with (HERE/name).open('w') as f:
        writer = csv.DictWriter(f, fieldnames=columns or list(rows[0]), extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def axis_report(source, grid, boxes, pairs):
    from plots import maps, plt
    from axis_trials import CASES
    results=[assess(k,HERE/'axis',source/'axis' if source else None) for k in CASES]
    with (HERE/'comparison.csv').open() as f:
        columns=next(csv.reader(f))
    write_table('axis/comparison.csv',[v[0][0] for v in results],columns)
    write_table('axis/wall-sites.csv',[s for _,_,items in results for s in items])
    initial = next(p for p in pairs if p[0][0][0]['case']=='aisle')
    fig=maps([*initial,*results],grid,boxes,axis=True)
    fig.savefig(HERE/'axis.png',dpi=135)
    plt.close(fig)


def main(source, axis=False):
    from plots import export
    pairs = []
    for case in positions():
        before = assess(case, PRIOR)
        after = assess(case, HERE, source)
        pairs.append((before,after))
    rows = [trial[0] for group in pairs for trial,_,_ in group]
    write_table('comparison.csv', rows, [
        'case','start_label','mode','lap','four_bands','lap_sec','end_sec','reason','completed','iou','metres',
        'sweeps','west','east','walls_pct','west_600','east_600','walls_600_pct','faces1','faces2','missed',
        'extra','error1_m','error2_m','all_faces','817_samples','42_samples','43_samples','tags',
        '817_600','42_600','43_600','tags_600','complete_views','blocked','stopped','decoded','recoveries'])
    write_table('wall-sites.csv',[v for pair in pairs for _,_,sites in pair for v in sites])
    dest = HERE/'viewer.html'
    write_viewer([new[0] for _,new in pairs],dest,root=HERE,prior=[old[0] for old,_ in pairs],
                 prior_root=PRIOR,title='벽과 상자 네 면 관측',version='관측 우선')
    dest.write_text(dest.read_text().replace('600초까지','각 주행 종료까지'))
    grid, boxes = load_geometry(PRIOR/'origin'/LAYOUT)
    export(pairs,grid,boxes)
    if axis:
        axis_report(source,grid,boxes,pairs)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--axis',action='store_true')
    args=parser.parse_args()
    main(args.source, args.axis)
