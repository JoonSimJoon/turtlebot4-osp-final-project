#!/usr/bin/env python3
"""Launch a private, local ROS mission against a recorded occupancy map."""
import argparse
import csv
from datetime import datetime
import fcntl
import json
import math
import os
import shutil
from pathlib import Path
import sys
import time

import yaml

from sim_world import RecordedWorld
from sim_scene import BUNDLED, compose_layout, layers, preview
from tb4_mission.map_io import save_map


DEFAULT_PATH_SWEEP_DEG = 85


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


def scene_layout(path, box1=None, box2=None, *, start=None):
    """Apply optional world-frame anchor coordinates to a private scene copy."""
    layout = yaml.safe_load(path.read_text())
    if start is not None:
        layout['start'] = list(start)
    objects = {obj['name']: obj for obj in layout['objects']}
    for name, xy in [('box-1', box1), ('box-2', box2)]:
        if xy is not None:
            objects[name].update(x=xy[0], y=xy[1])
    return layout


def main():
    parser = argparse.ArgumentParser(description='저장 지도를 가상 라이다 환경으로 사용해 처음부터 SLAM·우수법·상자 조사를 실행합니다.')
    parser.add_argument('world', nargs='?', help='기본 092909, 또는 다른 실행 폴더/map.yaml')
    parser.add_argument('--layout', type=Path, help='092909 장애물·마커 배치 YAML')
    for number in (1, 2):
        parser.add_argument(f'--box{number}', nargs=2, type=float, metavar=('X', 'Y'),
                            help=f'092909의 box-{number} 기준점 좌표 (m)')
    parser.add_argument('--preview', type=Path, metavar='PNG', help='배치 지도를 저장하고 종료')
    parser.add_argument('--edit', type=Path, metavar='YAML', help='지도에서 장애물을 선택·이동·회전하고 배치 저장')
    parser.add_argument('--latest', action='store_true', help='로컬에 기록된 최근 완주 지도 사용')
    parser.add_argument('--start', nargs=3, type=float, metavar=('X','Y','YAW'), help='원본 지도 좌표 기준 출발 자세')
    parser.add_argument('--no-rviz', action='store_true', help='그래픽 창 없이 실행')
    parser.add_argument('--path-only', action='store_true', help='영상 렌더링·판독 없이 카메라 보정과 TF로 관측 추정')
    parser.add_argument('--box-evidence', action='store_true', help='SLAM 두 변의 점유 길이와 라이다 모서리 반복 관측 검증')
    parser.add_argument('--box-wall-fallback', action='store_true', help='벽 주행 표본이 빠진 다중 모서리 후보의 SLAM 벽 거리 사용')
    parser.add_argument('--box-planner', choices=('greedy', 'diagonal', 'marker', 'marker-paired', 'marker-look', 'slam-tour'), help='경로 전용 상자 방문 순서')
    parser.add_argument('--wall-faces', action='store_true', help='양쪽 벽과 상자 네 면 관측 우선 (경로 전용 SLAM 투어)')
    parser.add_argument('--compact-survey', action='store_true', help='SLAM 투어에서 벽 관측 회전 시간을 절약하는 실험')
    parser.add_argument('--survey-min-deg', type=int, choices=(45, 65, 85, 105),
                        help=f'경로 전용 실험의 최소 측면 회전각 (기본 {DEFAULT_PATH_SWEEP_DEG}도)')
    pace = parser.add_mutually_exclusive_group()
    pace.add_argument('--speed', type=float, default=1., help='목표 시간 배율. 1은 기존 실시간 주행')
    pace.add_argument('--fast', action='store_true', help='우수법 최대 8배, 상자 조사 최대 4배 (092909 영상·화면 생략)')
    parser.add_argument('--duration', type=float, help='지정한 초 뒤에 실험 종료 (시작 준비 시간 포함)')
    parser.add_argument('--output-root', type=Path, default=Path.home()/'tb4-sim-runs')
    args = parser.parse_args()
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error('--speed must be positive and finite')
    virtual = args.fast or args.speed != 1.
    if args.survey_min_deg is not None and not args.path_only:
        parser.error('--survey-min-deg requires --path-only')
    if args.duration is not None and not (math.isfinite(args.duration) and args.duration > 0):
        parser.error('--duration must be positive and finite')
    bundled = args.world in ('092909', None) and not args.latest
    if args.fast and bundled:
        args.path_only = True
    if args.wall_faces and (args.box_planner != 'slam-tour' or args.compact_survey):
        parser.error('--wall-faces requires --box-planner slam-tour without --compact-survey')
    if args.compact_survey and args.box_planner != 'slam-tour':
        parser.error('--compact-survey requires --box-planner slam-tour')
    if args.box_evidence and not args.path_only:
        parser.error('--box-evidence requires --path-only or --fast')
    if args.box_wall_fallback and not args.box_evidence:
        parser.error('--box-wall-fallback requires --box-evidence')
    if args.box_planner and not args.path_only:
        parser.error('--box-planner requires --path-only or --fast')
    if args.path_only and not bundled:
        parser.error('--path-only requires the calibrated 092909 scene')
    relocated = args.box1 is not None or args.box2 is not None
    if relocated and (not bundled or args.edit):
        parser.error('--box1/--box2 require 092909 without --edit')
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
            scene = scene_layout(layout, args.box1, args.box2, start=args.start)
            grid, start, objects, markers = compose_layout(scene)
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
        if relocated or args.start is not None:
            (ground_truth/'layout.yaml').write_text(yaml.safe_dump(scene, sort_keys=False))
        else:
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

    rviz = not args.fast and not args.no_rviz and bool(os.getenv('DISPLAY') or os.getenv('WAYLAND_DISPLAY'))
    profile = dict(mode='explore', autostart='true', right_wall='true', straight_wall='true',
                   simulated_base='true', rviz=str(rviz).lower(), output_dir=str(out),
                   image_topic='sim_camera/image', camera_info_topic='sim_camera/info',
                   robot_radius=str(RecordedWorld.radius), max_linear_speed='0.23')
    if args.path_only:
        profile['path_only'] = 'true'
        if args.box_evidence:
            profile['box_evidence'] = 'true'
        if args.box_wall_fallback:
            profile['box_wall_fallback'] = 'true'
        profile['diagonal_tour'] = str(args.box_planner in ('diagonal', 'marker', 'marker-paired', 'marker-look', 'slam-tour')).lower()
        profile['marker_cost'] = str(args.box_planner in ('marker', 'marker-paired', 'marker-look', 'slam-tour')).lower()
        if args.box_planner == 'slam-tour':
            profile['slam_tour'] = 'true'
            if args.wall_faces:
                profile['wall_faces'] = 'true'
            if args.compact_survey:
                profile['compact_survey'] = 'true'
        if args.box_planner == 'marker-look':
            profile['route_look'] = 'true'
        profile['marker_keep_near'] = str(args.box_planner == 'marker-paired').lower()
        profile['survey_min_deg'] = str(args.survey_min_deg or DEFAULT_PATH_SWEEP_DEG)
    if virtual:
        profile['use_sim_time'] = 'true'
    installed = Path(get_package_share_directory('tb4_mission'))/'launch/mission.launch.py'
    launch_source = installed.read_text()
    if ('simulated_base' not in launch_source or (args.path_only and 'survey_min_deg' not in launch_source)
            or (args.path_only and 'diagonal_tour' not in launch_source)
            or (args.box_planner in ('marker', 'marker-paired', 'marker-look', 'slam-tour') and 'marker_keep_near' not in launch_source)
            or (args.box_planner == 'marker-look' and 'route_look' not in launch_source)
            or (args.box_planner == 'slam-tour' and 'slam_tour' not in launch_source)
            or (args.wall_faces and 'wall_faces' not in launch_source)
            or (args.compact_survey and 'compact_survey' not in launch_source)
            or (args.box_evidence and 'box_evidence' not in launch_source)
            or (args.box_wall_fallback and 'box_wall_fallback' not in launch_source)
            or (virtual and 'simulation_clock' not in launch_source)):
        parser.error('시뮬레이션 런치 파일을 설치하려면 ./start.sh build 를 실행하세요.')
    simulation = dict(world=str(world.relative_to(out) if bundled else world), start=start, domain=domain, clock='wall', duration=args.duration,
                      camera='rectified synthetic ArUco image' if bundled else 'blank calibrated image', parameters=profile)
    if args.path_only:
        simulation.update(camera='calibration and TF only', path_only=True)
    if virtual:
        simulation.update(clock='ros', speed='fast' if args.fast else args.speed)
    (out/'simulation.json').write_text(json.dumps(simulation, indent=2)+'\n')
    started = time.monotonic()
    if virtual:
        stop_args = ['--fast'] if args.fast else ['--speed', str(args.speed)]
        if args.duration:
            stop_args.extend(['--sim-duration', str(args.duration)])
    else:
        stop_args = ['--stop-at', str(started+args.duration)] if args.duration else []
    if args.path_only:
        stop_args.append('--path-only')
    simulator = ExecuteProcess(cmd=[sys.executable, str(Path(__file__).with_name('sim_world.py')), *stop_args, '--',
                                    str(world), str(out), *map(str,start)], output='screen')
    mission = IncludeLaunchDescription(PythonLaunchDescriptionSource(str(installed)), launch_arguments=profile.items())
    failure = []
    last_clock_progress = started
    clock_size = 0
    def stop(reason):
        return [EmitEvent(event=Shutdown(reason=reason))]
    def check(context):
        nonlocal last_clock_progress, clock_size
        if context.is_shutdown:
            return []
        if (out/'summary.json').is_file():
            return stop('Simulation mission finished')
        # A slow machine may miss the target factor. Only wall-clock failures
        # should terminate a progressing simulated mission.
        if virtual:
            timeline = out/'clock.csv'
            if timeline.is_file() and timeline.stat().st_size != clock_size:
                clock_size = timeline.stat().st_size
                last_clock_progress = time.monotonic()
            if time.monotonic()-last_clock_progress > max(20., .2/args.speed):
                failure.append('Simulator clock stopped advancing')
                return stop(failure[-1])
        if (virtual and (out/'stop-requested').exists() and time.time()-(out/'stop-requested').stat().st_mtime > 15
                or not virtual and args.duration and time.monotonic()-started >= args.duration+15):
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
        if (out/'map.yaml').is_file():
            from analyze_run import render_simulation
            print(render_simulation(out, replay=not (args.path_only or args.fast)))
        from sim_clock import performance
        stats = performance(out, summary)
        stats['launch_wall_sec'] = round(time.monotonic()-started, 3)
        (out/'timing.json').write_text(json.dumps(stats, indent=2)+'\n')
        if 'real_time_factor' in stats:
            print(f"임무 {stats['mission_sim_sec']:.1f}초 / 실제 {stats['mission_wall_sec']:.1f}초 "
                  f"({stats['real_time_factor']:.2f}배), 기동·종료 포함 {stats['launch_wall_sec']:.1f}초")
        if summary['state'] == 'error':
            return 1
    return code or int(bool(failure))


if __name__ == '__main__':
    sys.exit(main())
