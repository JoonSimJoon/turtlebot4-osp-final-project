#!/usr/bin/env python3
"""Launch a private, local ROS mission against a recorded occupancy map."""
import argparse
import csv
from datetime import datetime
import filecmp
import fcntl
import json
import math
import os
import shutil
from pathlib import Path
import sys
import time

from sim_world import RecordedWorld
from sim_scene import BUNDLED, compose, layers, preview
from session import source_revision
from tb4_mission.map_io import save_map


def select_world(source, root):
    if source:
        path = Path(source).expanduser().resolve()
        return path/'map.yaml' if path.is_dir() else path
    for directory in sorted(root.glob('20*'), reverse=True):
        try:
            summary = json.loads((directory/'summary.json').read_text())
            wall = summary.get('right_wall') or {}
        except (OSError, ValueError):
            continue
        completed = wall.get('loop_completed', summary.get('reason') == 'right_wall_loop_complete')
        if completed and wall.get('route_m', 0) >= 3 and (directory/'map.yaml').is_file():
            return directory/'map.yaml'
    raise ValueError('완주한 우수법 지도가 없습니다. 실행 폴더 또는 map.yaml을 지정하세요.')


def first_pose(directory):
    path = directory/'sensor_tf.csv'
    if path.is_file():
        with path.open() as stream:
            for row in csv.DictReader(stream):
                if (row['kind'], row['frame'], row['source_frame'], row['status']) != ('tf','map','base_link','ok'):
                    continue
                if row['age_sec'] and -.2 <= float(row['age_sec']) <= .8:
                    return tuple(float(row[k]) for k in ('x','y','yaw_rad'))
    # Maps saved without a TF trace need an explicit pose.
    raise ValueError('출발 자세가 없습니다. --start X Y YAW를 지정하세요 (m, m, rad).')


def recorded_markers(world):
    local = world.parent/'markers.json'
    if local.is_file():
        return local
    reference = BUNDLED.parent/'recorded'/world.parent.name
    # The same run can be launched from the repository or the original log
    # folder. Never place its estimated prints on an edited or unrelated map.
    if world.name == 'map.yaml' and (reference/'markers.json').is_file() and all(
            (world.parent/name).is_file() and (reference/name).is_file()
            and filecmp.cmp(world.parent/name, reference/name, shallow=False) for name in ('map.yaml', 'map.pgm')):
        return reference/'markers.json'
    return None


def main():
    parser = argparse.ArgumentParser(description='저장 지도를 가상 라이다 환경으로 사용해 처음부터 SLAM·우수법·상자 조사를 실행합니다.')
    parser.add_argument('world', nargs='?', help='기본 092909, 또는 다른 실행 폴더/map.yaml')
    parser.add_argument('--layout', type=Path, help='092909 장애물·마커 배치 YAML')
    parser.add_argument('--preview', type=Path, metavar='PNG', help='배치 지도를 저장하고 종료')
    parser.add_argument('--edit', type=Path, metavar='YAML', help='지도에서 장애물을 선택·이동·회전하고 배치 저장')
    parser.add_argument('--latest', action='store_true', help='로컬에 기록된 최근 완주 지도 사용')
    parser.add_argument('--start', nargs=3, type=float, metavar=('X','Y','YAW'), help='원본 지도 좌표 기준 출발 자세')
    parser.add_argument('--no-rviz', action='store_true', help='그래픽 창 없이 실행')
    parser.add_argument('--match-robot', action='store_true', help='실측 구동·센서와 실물 기본 우수법 사용 (실물 주행 폴더는 기본 적용)')
    parser.add_argument('--duration', type=float, help='지정한 초 뒤에 실험 종료 (시작 준비 시간 포함)')
    parser.add_argument('--stop-at-monotonic', type=float, help=argparse.SUPPRESS)
    parser.add_argument('--defer-render', action='store_true', help='종료 후 지도·경로 그림은 analyze에서 생성')
    parser.add_argument('--output-root', type=Path, default=Path.home()/'tb4-sim-runs')
    args = parser.parse_args()
    if args.duration is not None and not (math.isfinite(args.duration) and args.duration > 0):
        parser.error('--duration must be positive and finite')
    if args.stop_at_monotonic is not None and (args.duration is not None or not math.isfinite(args.stop_at_monotonic)):
        parser.error('Specify one finite time limit')
    bundled = args.world in ('092909', None) and not args.latest
    match_robot = args.match_robot or not bundled
    if (args.latest and args.world) or (not bundled and (args.layout or args.preview or args.edit)):
        parser.error('--layout/--preview/--edit use the bundled 092909 world; --latest takes no world argument')
    try:
        if args.edit:
            if args.layout or args.preview or args.start:
                parser.error('--edit opens its own layout. Use --layout or --preview separately.')
            from sim_editor import edit
            edit(args.edit.expanduser())
            return 0
        if bundled:
            layout = args.layout or BUNDLED/'layout.yaml'
            grid, default_start, objects, markers = compose(layout)
            start = tuple(args.start) if args.start is not None else default_start
            RecordedWorld(grid, start)
            if args.preview:
                preview(args.preview, grid, start, objects, markers)
                print(args.preview)
                return 0
        else:
            world = select_world(args.world, Path(os.getenv('RESULTS_DIR', '~/tb4-runs')).expanduser())
            start = tuple(args.start) if args.start is not None else first_pose(world.parent)
            RecordedWorld(world, start)
    except (ValueError, OSError, TypeError, KeyError) as exc:
        parser.error(str(exc))

    # A separate discovery domain per concurrent simulation. Force localhost
    # discovery even when this terminal previously sourced robot.env.
    locks = Path(os.getenv('XDG_RUNTIME_DIR', '/tmp')) / f'tb4-sim-{os.getuid()}'
    locks.mkdir(mode=0o700, exist_ok=True)
    # Keep simulator domains separate from the workspace's ROS integration tests.
    for domain in range(61, 71):
        if str(domain) == os.getenv('ROS_DOMAIN_ID'):
            continue
        lock = (locks/f'domain-{domain}').open('a')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            lock.close()
    else:
        parser.error('No free local simulation domain')
    for key in ('ROS_DISCOVERY_SERVER', 'ROS_SUPER_CLIENT', 'ROS_STATIC_PEERS', 'ROS_LOCALHOST_ONLY', 'ROBOT_IP',
                'FASTRTPS_DEFAULT_PROFILES_FILE', 'FASTDDS_DEFAULT_PROFILES_FILE', 'ROS2_EASY_MODE',
                'RMW_FASTRTPS_USE_QOS_FROM_XML'):
        os.environ.pop(key, None)
    os.environ.update(ROS_DOMAIN_ID=str(domain), ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST',
                      SKIP_DEFAULT_XML='1', RMW_IMPLEMENTATION='rmw_fastrtps_cpp')
    out = args.output_root.expanduser().resolve()/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out.mkdir(parents=True)
    if bundled:
        ground_truth = out/'world'
        _, world = save_map(grid, ground_truth)
        save_map(layers()[2], ground_truth, 'fixed')
        shutil.copyfile(layout, ground_truth/'layout.yaml')
        for name in ('camera.json', 'reference-path.csv'):
            shutil.copyfile(BUNDLED/name, ground_truth/name)
        (ground_truth/'markers.json').write_text(json.dumps(markers, indent=2)+'\n')
    os.environ['ROS_LOG_DIR'] = str(out/'ros_logs')

    from ament_index_python.packages import get_package_share_directory
    from launch import LaunchDescription, LaunchService
    from launch.actions import (EmitEvent, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction,
                                RegisterEventHandler, TimerAction)
    from launch.event_handlers import OnProcessExit, OnProcessIO
    from launch.events import Shutdown
    from launch.launch_description_sources import PythonLaunchDescriptionSource

    rviz = not args.no_rviz and bool(os.getenv('DISPLAY') or os.getenv('WAYLAND_DISPLAY'))
    profile = dict(mode='explore', autostart='true', right_wall='true', straight_wall='true',
                   simulated_base='true', match_robot=str(match_robot).lower(), rviz=str(rviz).lower(), output_dir=str(out),
                   image_topic='sim_camera/image/compressed' if match_robot else 'sim_camera/image',
                   camera_info_topic='sim_camera/info',
                   robot_radius=str(RecordedWorld.radius), max_linear_speed='0.23')
    installed = Path(get_package_share_directory('tb4_mission'))/'launch/mission.launch.py'
    if 'match_robot' not in installed.read_text():
        parser.error('시뮬레이션 런치 파일을 설치하려면 ./start.sh build 를 실행하세요.')
    tags = recorded_markers(world)
    simulation = dict(world=str(world.relative_to(out) if bundled else world), start=start, domain=domain, clock='wall', duration=args.duration,
                      camera='rectified synthetic ArUco image' if tags else 'blank calibrated image',
                      parameters=profile, **source_revision())
    (out/'simulation.json').write_text(json.dumps(simulation, indent=2)+'\n')
    started = time.monotonic()
    deadline = started + args.duration if args.duration else args.stop_at_monotonic
    stop_args = ['--stop-at', str(deadline)] if deadline is not None else []
    if match_robot:
        stop_args.append('--match-robot')
    if tags:
        stop_args.extend(['--markers', str(tags)])
    simulator = ExecuteProcess(cmd=[sys.executable, str(Path(__file__).with_name('sim_world.py')), *stop_args, '--',
                                    str(world), str(out), *map(str,start)], output='screen')
    mission = IncludeLaunchDescription(PythonLaunchDescriptionSource(str(installed)), launch_arguments=profile.items())
    failure = []
    def stop(reason):
        return [EmitEvent(event=Shutdown(reason=reason))]
    def check(context):
        if context.is_shutdown:
            return []
        if (out/'summary.json').is_file():
            return stop('Simulation mission finished')
        if deadline is not None and time.monotonic() >= deadline+15:
            failure.append('Mission failed to export after the simulation time limit')
            return stop(failure[-1])
        return [TimerAction(period=.5, actions=[OpaqueFunction(function=check)])]
    def exited(event, context):
        if not context.is_shutdown:
            failure.append(f'{event.process_name} exited ({event.returncode})')
            return stop(failure[-1])
        return []
    print(f'가상 환경 {world}\n출발 {start}\n결과 {out}\n로컬 ROS 도메인 {domain}', flush=True)
    with (out/'console.log').open('ab', buffering=0) as console:
        def record(event):
            console.write(event.text)
        launch = LaunchService(argv=[])
        launch.include_launch_description(LaunchDescription([
            RegisterEventHandler(OnProcessIO(on_stdout=record, on_stderr=record)),
            RegisterEventHandler(OnProcessExit(on_exit=exited)), simulator, mission,
            TimerAction(period=.5, actions=[OpaqueFunction(function=check)])]))
        code = launch.run()
    if failure:
        print(failure[-1], file=sys.stderr)
    summary_path = out/'summary.json'
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text())
        print(f"결과 {summary['state']} ({summary['reason']}) · {out}", flush=True)
        if not args.defer_render and (out/'map.yaml').is_file():
            from analyze_run import render_simulation
            print(render_simulation(out))
        if summary['state'] == 'error':
            return 1
    return code or int(bool(failure))


if __name__ == '__main__':
    sys.exit(main())
