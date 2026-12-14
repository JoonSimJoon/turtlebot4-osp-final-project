import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import sim_campaign
from campaign_layout import LayoutGenerator
from sim_scene import compose_layout
from sim_world import RecordedWorld


def test_layouts_can_be_replayed_and_have_requested_supports():
    generator = LayoutGenerator()
    for walls in (1, 2):
        layout = generator.generate(17, walls)
        assert layout == generator.generate(17, walls)
        grid, start, poses, tags = compose_layout(layout)
        assert RecordedWorld(grid, start).clear(*start[:2])
        assert len([name for name in poses if name.startswith('box-')]) == 4
        assert {t['id'] for t in tags} == {817, 42, 43}
        assert [t['id'] for t in layout['markers'] if 'object' not in t] == [817, 42][:walls]
        attached = [t['object'] for t in layout['markers'] if 'object' in t]
        assert len(set(attached)) == len(attached) == 3-walls


@pytest.mark.parametrize('summary_delay,limit_status,expected', [
    (9, 'failed_timeout', 'mission_complete'),
    (11, 'failed_timeout', 'failed_timeout'),
    (11, 'campaign_cutoff', 'campaign_cutoff'),
])
def test_deadline_is_based_on_summary_not_renderer_or_launcher_exit(
        tmp_path, summary_delay, limit_status, expected):
    run = tmp_path/'trial-0001'/'run'
    run.mkdir(parents=True)
    (run/'simulation.json').write_text('{}')
    summary = run/'summary.json'
    summary.write_text(json.dumps(dict(state='finished', reason='right_wall_loop_complete')))
    start = time.time()-20
    os.utime(summary, (start+summary_delay, start+summary_delay))
    trial = sim_campaign.Trial(1, 10, 2, run.parent, SimpleNamespace(returncode=0),
                               start, time.monotonic()-10, start+10, limit_status)
    with (tmp_path/'results.csv').open('w') as stream:
        sim_campaign.record(trial, tmp_path, csv.DictWriter(stream, sim_campaign.COLUMNS))
    assert json.loads((run.parent/'result.json').read_text())['status'] == expected


def test_refills_one_free_slot_before_other_trials_finish(tmp_path, monkeypatch):
    # Keep two workers busy across the first completion; record real process lifetimes.
    scripts = tmp_path/'scripts'
    scripts.mkdir()
    (scripts/'simulate.py').write_text('''
import json, sys, time
from pathlib import Path
args = sys.argv
path = Path(args[args.index('--output-root')+1])
number = int(path.name.split('-')[-1])
deadline = float(args[args.index('--stop-at-monotonic')+1])
run = path/'run'
run.mkdir()
(run/'simulation.json').write_text('{}')
(path/'begin').write_text(str(time.monotonic()))
if number != 1:
    time.sleep(max(0, deadline-time.monotonic())+.02)
(run/'summary.json').write_text(json.dumps(dict(state='finished', reason='right_wall_loop_complete')))
(path/'end').write_text(str(time.monotonic()))
''')
    monkeypatch.setattr(sim_campaign, 'ROOT', tmp_path)
    monkeypatch.setattr(sim_campaign, 'LayoutGenerator', lambda: SimpleNamespace(
        generate=lambda seed, walls: {'seed': seed}))
    monkeypatch.setattr(sim_campaign, 'placement_keys', lambda layout: {layout['seed']})
    args = SimpleNamespace(seed=1, output_root=tmp_path/'output', hours=1.8/3600, trial_minutes=1/60)
    assert sim_campaign.campaign(args) == 0
    root, = args.output_root.iterdir()
    cases = sorted(root.glob('trial-*'))
    def stamp(case, name):
        return float((case/name).read_text())
    assert stamp(cases[3], 'begin') < min(stamp(c, 'end') for c in cases[1:3])
    events = sorted((stamp(c, name), delta) for c in cases for name, delta in [('begin', 1), ('end', -1)])
    active = 0
    for _, delta in events:
        active += delta
        assert 0 <= active <= 3
    with (root/'results.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert {r['status'] for r in rows} == {'mission_complete', 'failed_timeout', 'campaign_cutoff'}
    assert len({r['seed'] for r in rows}) == len(cases)
