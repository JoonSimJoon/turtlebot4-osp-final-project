"""Run three independent, headless 092909 experiments on a rolling schedule."""
import argparse
from collections import deque
import csv
from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time

import yaml

from campaign_layout import LayoutGenerator, UnavailableLayout, placement_keys
from session import ROOT, shutdown_group, source_revision
from tb4_mission.map_io import write_json

PARALLEL = 3
COLUMNS = ('trial', 'seed', 'wall_markers', 'box_markers', 'status', 'mission_reason',
           'seconds_to_summary', 'confirmed_ids', 'run_directory', 'exit_code')


@dataclass
class Trial:
    number: int
    seed: int
    walls: int
    path: Path
    process: subprocess.Popen
    start_wall: float
    deadline: float
    wall_deadline: float
    limit_status: str


def launch_trial(generator, used, root, number, seed, campaign_end, limit):
    walls = 2 if number % 2 else 1
    while time.monotonic() < campaign_end:
        try:
            layout = generator.generate(seed, walls)
        except UnavailableLayout:
            seed += 1
            continue
        keys = placement_keys(layout)
        if used.isdisjoint(keys):
            break
        seed += 1
    else:
        return None
    encoded = yaml.safe_dump(layout, sort_keys=False)
    if time.monotonic() >= campaign_end:
        return None
    used.update(keys)
    path = root/f'trial-{number:04d}'
    path.mkdir()
    layout_file = path/'layout.yaml'
    layout_file.write_text(encoded)
    started = time.monotonic()
    wall = time.time()
    deadline = min(started + limit, campaign_end)
    status = 'failed_timeout' if started + limit <= campaign_end else 'campaign_cutoff'
    command = [sys.executable, str(ROOT/'scripts/simulate.py'), '--no-rviz', '--defer-render',
               '--layout', str(layout_file), '--output-root', str(path),
               '--stop-at-monotonic', str(deadline)]
    with (path/'launch.log').open('w') as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    print(f'#{number} 시작 · 벽 {walls} / 상자 {3-walls} 마커 · {path.name}', flush=True)
    return Trial(number, seed, walls, path, process, wall, deadline, wall + (deadline-started), status)


def record(trial, root, writer, interrupted=False):
    run = next(trial.path.glob('*/simulation.json'), None)
    run = run.parent if run else None
    summary = {}
    stamp = None
    if run and (run/'summary.json').is_file():
        file = run/'summary.json'
        stamp = file.stat().st_mtime
        summary = json.loads(file.read_text())
    code = trial.process.returncode
    reason = summary.get('reason', '')
    if interrupted:
        status = 'interrupted'
    elif (stamp is not None and stamp > trial.wall_deadline) or (stamp is None and time.monotonic() >= trial.deadline):
        status = trial.limit_status
    elif code == 0 and summary.get('state') == 'finished' and reason == 'right_wall_loop_complete':
        status = 'mission_complete'
    else:
        status = 'failed'
    row = dict(trial=trial.number, seed=trial.seed, wall_markers=trial.walls, box_markers=3-trial.walls,
               status=status, mission_reason=reason, seconds_to_summary=round(stamp-trial.start_wall, 2)
               if stamp is not None else None, confirmed_ids=summary.get('target_ids', []),
               run_directory=str(run.relative_to(root)) if run else None, exit_code=code)
    write_json(trial.path/'result.json', row)
    writer.writerow(row)
    print(f'#{trial.number} {status} ({reason or "요약 없음"})', flush=True)
    return run


def positive(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError('양의 유한한 숫자를 입력하세요.')
    return value


def campaign(args, stop_requested=lambda: False):
    generator = LayoutGenerator()
    root = args.output_root.expanduser().resolve()/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    root.mkdir(parents=True)
    seed = args.seed if args.seed is not None else secrets.randbits(60)
    write_json(root/'campaign.json', dict(seed=seed, hours=args.hours, trial_minutes=args.trial_minutes,
                                          parallel=PARALLEL, **source_revision()))
    print(f'결과 {root}', flush=True)
    used = set()
    active = []
    pending = deque()
    analyzer = None
    analyzing = None
    number = 0
    analysis_errors = 0
    end = time.monotonic() + args.hours*3600
    with (root/'results.csv').open('w', newline='', buffering=1) as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        try:
            while time.monotonic() < end or active or pending or analyzer:
                if stop_requested():
                    raise KeyboardInterrupt
                for trial in active.copy():
                    # sim_world requests map export at the deadline. Bound ROS cleanup too.
                    if trial.process.poll() is None and time.monotonic() < trial.deadline + 30:
                        continue
                    shutdown_group(trial.process)
                    trial.process.wait()
                    directory = record(trial, root, writer)
                    active.remove(trial)
                    if directory and (directory/'map.yaml').is_file():
                        pending.append(directory)
                while len(active) < PARALLEL and time.monotonic() < end:
                    trial = launch_trial(generator, used, root, number+1, seed, end, args.trial_minutes*60)
                    if trial is None:
                        break
                    seed = trial.seed + 1
                    number += 1
                    active.append(trial)
                if analyzer and analyzer.poll() is not None:
                    if analyzer.returncode:
                        analysis_errors += 1
                        print(f'분석 실패 · {analyzing}/analysis.log', flush=True)
                    analyzer = None
                if pending and analyzer is None:
                    analyzing = pending.popleft()
                    with (analyzing/'analysis.log').open('w') as log:
                        analyzer = subprocess.Popen(['nice', '-n', '10', './start.sh', 'analyze', str(analyzing)],
                                                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                                    start_new_session=True)
                time.sleep(.2)
        finally:
            for trial in active:
                shutdown_group(trial.process)
                trial.process.wait()
                record(trial, root, writer, interrupted=True)
            if analyzer is not None:
                shutdown_group(analyzer)
                analyzer.wait()
    print(f'{number}개 실험 기록 · {root}/results.csv · 분석 오류 {analysis_errors}개', flush=True)
    return int(bool(analysis_errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hours', type=positive, default=3., help='전체 주행 시간 (기본 3시간)')
    parser.add_argument('--trial-minutes', type=positive, default=20., help='개별 시간 제한 (기본 20분)')
    parser.add_argument('--seed', type=int, help='재현할 첫 배치의 난수 시드')
    parser.add_argument('--output-root', type=Path, default=Path.home()/'tb4-campaigns')
    args = parser.parse_args()
    if args.seed is not None and args.seed < 0:
        parser.error('--seed must be nonnegative')
    # Defer cancellation until every newly spawned process is registered for cleanup.
    stopping = False
    def interrupt(signum, frame):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    try:
        return campaign(args, lambda: stopping)
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    sys.exit(main())
