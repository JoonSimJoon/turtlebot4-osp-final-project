"""Regression checks for the archived 092909 paired measurements."""
import csv
from pathlib import Path


HERE = Path(__file__).resolve().parent


def table(name):
    with (HERE/name).open() as stream:
        return list(csv.DictReader(stream))


def test_cutoff_and_counts_use_one_trace_per_start():
    sites = table('wall-sites.csv')
    trials = table('comparison.csv')
    assert len({r['case'] for r in trials}) == len(trials) == 8
    for trial in trials:
        cut = float(trial['before_sec'])
        assert float(trial['lap_sec']) <= cut <= float(trial['end_sec'])
        assert int(trial['attempts']) == int(trial['sweeps_done'])+int(trial['skipped']) <= 10
        points = [s for s in sites if s['case']==trial['case']]
        assert len(points)==len({(s['side'],s['i'],s['j']) for s in points})==161
        for p in points:
            third = float(p['third_sec']) if p['third_sec'] else float('inf')
            assert (int(p['before_samples']) >= 3) == (third <= cut)
            assert (int(p['samples']) >= 3) == (third <= float(trial['end_sec']))
            assert int(p['before_samples']) <= int(p['samples'])
        assert int(trial['added']) == sum(int(p['before_samples']) < 3 <= int(p['samples']) for p in points)
        for side in ('west','east'):
            assert int(trial[side]) == sum(p['side']==side and p['status']=='seen' for p in points)


def test_all_wall_points_remain_in_denominator():
    rows = table('sites.csv')
    assert len(rows) == 161
    assert any(int(s['feasible_centres'])==0 for s in rows)
    for row in table('comparison.csv'):
        expected = 100*(int(row['west'])+int(row['east']))/len(rows)
        assert round(expected,1) == float(row['walls_pct'])
