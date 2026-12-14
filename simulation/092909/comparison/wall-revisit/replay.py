"""Paired 10 Hz exposure scoring at the start and end of wall revisits."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent/'wall-faces'
sys.path.insert(0, str(PREVIOUS))
from compare import assess, positions, SITES, load_geometry, LAYOUT


def measure_case(name, source=None):
    result = assess(name, HERE, source, revisit=True)
    (row, trace, _, _, _), counts, sites = result
    before = np.array([v['before_samples'] for v in sites])
    assert np.all(before <= counts)
    for side in ('west', 'east'):
        row[side+'_before'] = sum(v['before_samples'] >= 3 for v in sites if v['side']==side)
    n = row['west_before']+row['east_before']
    row['before_pct'] = round(100*n/len(SITES), 1)
    row['added'] = row['west']+row['east']-n
    row['added_sec'] = round(row['end_sec']-row['before_sec'], 1)
    row['tags_before'] = sum(row[t+'_before'] >= 3 for t in ['817','42','43'])
    row['added_m'] = round(float(np.linalg.norm(np.diff(trace[trace[:,0] >= row['before_sec'],1:3],
                                                        axis=0),axis=1).sum()), 2)
    with (PREVIOUS/'comparison.csv').open() as f:
        prior = next(r for r in csv.DictReader(f) if r['mode']=='wall-faces' and r['case']==name)
    row['prior_pct'] = float(prior['walls_pct'])
    row['prior_sec'] = float(prior['end_sec'])
    return result


def save(path, rows, columns):
    with path.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def viewer(results, path):
    from report import write_viewer
    trials = []
    for (row, *trace), _, sites in results:
        marks = [[x-.16*n,y,v['third_sec']] for (_,_,_,x,y,n),v in zip(SITES,sites,strict=True)]
        trials.append((dict(row,wallSites=marks),*trace))
    write_viewer(trials,path,root=HERE,title='벽 재방문')
    path.write_text(path.read_text().replace('600초까지','각 주행 종료까지').replace(
        '벽과 다리 92묶음은 모든 배치에서 같습니다.', '벽은 세 번째 유효 노출 시점에 색이 바뀝니다.'))


def main(source):
    from figures import export
    results = [measure_case(case, source) for case in positions()]
    rows = [r[0][0] for r in results]
    cols = ('case start_label prior_pct before_pct walls_pct added west_before west east_before east '
            'attempts sweeps_done skipped lap four_bands iou lap_sec prior_sec before_sec end_sec added_sec '
            'metres added_m tags_before tags 817_before 817_samples 42_before 42_samples 43_before 43_samples '
            'faces1 faces2 missed extra error1_m error2_m blocked stopped completed reason decoded recoveries '
            'walls_600_pct tags_600 mission_wall_sec').split()
    save(HERE/'comparison.csv',rows,cols)
    sites = [v for _, _, items in results for v in items]
    save(HERE/'wall-sites.csv',sites,list(sites[0]))
    grid, boxes = load_geometry(HERE/'origin'/LAYOUT)
    from diagnostics import view_counts
    diagnostic = list(view_counts(grid,SITES,positions()['origin'][0]))
    for index, d in enumerate(diagnostic):
        d['seen_before'] = sum(r[2][index]['before_samples']>=3 for r in results)
        d['seen_after'] = sum(r[2][index]['samples']>=3 for r in results)
    save(HERE/'sites.csv',diagnostic,list(diagnostic[0]))
    viewer(results,HERE/'viewer.html')
    export(results,grid,boxes,diagnostic)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path)
    main(parser.parse_args().source)
