"""Audit the fixed 14 layouts after driving and compare matched completions only."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
BEFORE = HERE.parent/'box-evidence'
sys.path[:0] = [str(HERE.parent/'box-only'), str(HERE.parent/'oracle'),
                str(HERE.parents[3]/'src/tb4_mission')]
from report import analyse, archive, cases, check, write_viewer
from measure import SITES, measures
from render import load


def save(name, rows):
    with (HERE/name).open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def trial(name, coords, source=None, *, check_run=''):
    folder = HERE/check_run/name
    if source:
        source = source/check_run
        run, = (source/name).glob('20*')
        check(coords, run)
        archive(run, folder)
    data = analyse(folder, name, coords, SITES, box_evidence=True, wall_fallback=True, slam_tour=True,
                   realtime=check_run=='realtime')
    row, trace, after, _, _ = data
    if source:
        saved, = json.loads((source/name/'native.json').read_text()).values()
        assert all(row[k] == saved[k]['at_3'] for k in ('west', 'east'))
        assert all(row[t+'_samples'] == v['samples'] for t,v in saved['markers'].items())
    timing = json.loads((folder/'timing.json').read_text())
    log = (folder/'console.log').read_text()
    plans = [json.loads(line.split('Box route: ')[1]) for line in log.splitlines()
             if '"event": "diagonal_tour"' in line]
    row['metres'], row['turn_deg'] = measures(trace)
    row['post_turn_deg'] = measures(after)[1] if len(after) else None
    row['blocked_dispatches'] = log.count('"event": "retry_before_dispatch"')
    row['planned_boxes'] = sum(len(p.get('order', [])) for p in plans if p.get('model') == 'slam_tour')
    row['mission_wall_sec'] = timing.get('mission_wall_sec')
    row['speed'] = timing.get('real_time_factor')
    return data


def full(r):
    return r['completed'] and r['faces1'] == r['faces2'] == 4 and not (r['missed'] or r['extra'])


def tags(r):
    return all(r[t+'_samples'] >= 3 for t in ('817', '42', '43'))


def summary(rows):
    return dict(laps=sum(r['lap'] for r in rows), finished=sum(r['completed'] for r in rows),
                within600=sum(r['on_time'] for r in rows), within550=sum(r['completed'] and r['end_sec']<=550 for r in rows),
                full=sum(map(full,rows)), successful=sum(r['on_time'] and full(r) and tags(r) for r in rows),
                both_tags=sum(map(tags,rows)), full_boxes=sum(r[f'faces{i}']==4 for r in rows for i in (1,2)),
                **{t:sum(r[t+'_samples']>=3 for r in rows) for t in ('817','42','43')},
                **{k:sum(r[k] for r in rows) for k in ('missed','extra','blocked','decoded','stopped')},
                **{k:round(mean(r[k] for r in rows if r[k] is not None),5) for k in ('iou','return_m','west','east','walls_pct','lap_sec')},
                centre_cm=round(100*mean(r[f'error{i}_m'] for r in rows for i in (1,2)
                                         if r[f'error{i}_m'] is not None),2))


def main(source):
    previous, current, matched, reference = [], [], [], []
    for name,coords in cases().items():
        old = analyse(BEFORE/name, name, coords, SITES, route_look=True, box_evidence=True)
        new = trial(name, coords, source)
        a, _, c = load(name)[2]
        assert old[0]['end_sec'] == c['row']['end_sec']
        previous.append(old)
        current.append(new)
        if not full(new[0]):
            continue
        rows = []
        for mode, params, trace in [('A',a['row'],a['poses']), ('C',c['row'],c['poses']), ('D',new[0],new[1])]:
            post = trace[trace[:,0] >= params['lap_sec']]
            length, angle = measures(post)
            rows.append(dict(name=name, mode=mode, **{k:params[k] for k in
                       ('end_sec','lap_sec','post_lap_sec','metres','turn_deg','faces1','faces2','walls_pct')},
                       post_lap_m=length, post_turn_deg=angle))
        if full(old[0]) and full(new[0]):
            matched.append(rows)
        reference.append(rows)
    save('comparison.csv',[x[0] for x in current])
    save('summary.csv',[dict(mode=m,**summary([x[0] for x in items]))
                        for m,items in [('C',previous),('D',current)]])
    save('matched.csv',[r for group in matched for r in group])
    averages = []
    for key,pairs,indices in [('C+D',matched,(0,1,2)), ('D',reference,(0,2))]:
        for i in indices:
            items = [r[i] for r in pairs]
            averages.append(dict(full_set=key, mode=items[0]['mode'], n=len(items),
                                 **{k:round(mean(r[k] for r in items),3) for k in
                                    ('end_sec','lap_sec','post_lap_sec','metres','post_lap_m','turn_deg','post_turn_deg')}))
    save('averages.csv',averages)
    write_viewer(current, HERE/'viewer.html', root=HERE, prior=previous, prior_root=BEFORE,
                 title='C와 D 상자 조사 비교', version='D SLAM 경로 최적화')
    checks = []
    for group,name in [('realtime','shift'), ('repeat','far')]:
        if (source or HERE).joinpath(group,name).is_dir():
            r = trial(name,cases()[name],source,check_run=group)[0]
            checks.append(dict(group=group,**r))
    if checks:
        save('checks.csv', checks)
    print((HERE/'summary.csv').read_text(), (HERE/'averages.csv').read_text())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,help='archive a fresh set of full ROS logs')
    main(parser.parse_args().source)
