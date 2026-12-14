import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('tb4_session', ROOT / 'scripts/session.py')
session = importlib.util.module_from_spec(spec)
spec.loader.exec_module(session)


def test_map_path_with_spaces_is_one_argument(tmp_path):
    map_file = tmp_path / 'my classroom map.yaml'
    map_file.write_text('image: map.pgm\n')
    args = session.arguments(['run', 'navigate', str(map_file)])
    command = session.launch_command(args, tmp_path / 'my run')
    assert f'map:={map_file}' in command
    assert f'output_dir:={tmp_path / "my run"}' in command
    assert 'autostart:=false' in command


def test_exploration_is_explicit_start():
    args = session.arguments(['run', 'explore', '--no-rviz'])
    command = session.launch_command(args, Path('/tmp/run'))
    assert 'autostart:=true' in command
    assert 'rviz:=false' in command
    assert 'camera_view:=false' in command


def test_camera_view_is_an_explicit_rviz_option():
    args = session.arguments(['run', 'explore', '--camera-view'])
    command = session.launch_command(args, Path('/tmp/run'))
    assert 'camera_view:=true' in command


def test_surface_navigation_is_opt_in():
    output = Path('/tmp/run')
    baseline = session.arguments(['run', 'explore'])
    surface = session.arguments(['run', 'explore', '--surface-view'])
    assert 'surface_view:=true' not in session.launch_command(baseline, output)
    assert 'surface_view:=true' in session.launch_command(surface, output)
    with pytest.raises(SystemExit):
        session.arguments(['run', 'explore', '--map-only', '--surface-view'])


def test_visual_coverage_entry_point_uses_standard_navigation(tmp_path):
    command = session.launch_command(session.arguments(['run', 'explore', '--visual-coverage']), tmp_path)
    assert 'visual_coverage:=true' in command
    assert 'surface_view:=true' not in command
    with pytest.raises(SystemExit):
        session.arguments(['run', 'explore', '--surface-view', '--visual-coverage'])
    with pytest.raises(SystemExit):
        session.arguments(['run', 'explore', '--map-only', '--visual-coverage'])


def test_visual_coverage_target_count_reaches_ros_launch(tmp_path):
    result = subprocess.run([str(ROOT/'start_visual_coverage.sh'), '--target-count', '32', '--dry-run'],
                            capture_output=True, text=True, cwd=tmp_path, env=dict(os.environ, ROS_DISTRO='jazzy'))
    assert result.returncode == 0, result.stderr
    assert 'target_count:=32' in result.stdout
    assert 'target_count:=' not in session.launch_command(session.arguments(['run', 'explore']), tmp_path)


@pytest.mark.parametrize('args', [
    ['run', 'slam', '--target-count', '32'],
    ['run', 'explore', '--map-only', '--target-count', '32'],
    ['run', 'explore', '--target-count', '0'],
    ['run', 'explore', '--target-count', '1025'],
])
def test_target_count_requires_a_marker_mission(args):
    with pytest.raises(SystemExit):
        session.arguments(args)


@pytest.mark.parametrize('args', [[], ['run'], ['run', 'navigate'], ['run', 'slam', 'bad-map'], ['run', 'bogus']])
def test_invalid_cli_stops_before_ros(args):
    with pytest.raises(SystemExit):
        session.arguments(args)


def test_dry_run_never_calls_ros(tmp_path):
    env = dict(os.environ, ROS_DISTRO='jazzy')
    result = subprocess.run(['bash', str(ROOT / 'start.sh'), 'explore', '--dry-run'],
                            capture_output=True, text=True, cwd=tmp_path, env=env)
    assert result.returncode == 0, result.stderr
    assert 'ros2 launch tb4_mission mission.launch.py' in result.stdout
    assert 'autostart:=true' in result.stdout


def test_existing_wrong_ros_distro_rejected():
    result = subprocess.run(['bash', str(ROOT / 'start.sh'), 'explore', '--dry-run'],
                            capture_output=True, text=True, env=dict(os.environ, ROS_DISTRO='humble'))
    assert result.returncode != 0
    assert 'ROS_DISTRO=humble' in result.stderr


@pytest.mark.parametrize(('options', 'prepare_camera', 'check_camera'), [
    (['explore', '--right-wall'], True, True),
    (['explore', '--map-only'], False, False),
    (['slam'], False, False),
])
def test_camera_profile_precedes_marker_preflight(monkeypatch, options, prepare_camera, check_camera):
    commands = []
    monkeypatch.setenv('OAKD_PREVIEW_SIZE', '1280x720')

    def checked(command, timeout):
        commands.append(command)
        return ''

    monkeypatch.setattr(session, 'checked', checked)
    session.preflight(session.arguments(['run', *options]))
    assert commands[0] == ['ros2', 'node', 'list']
    if prepare_camera:
        assert commands[1] == [sys.executable, str(ROOT / 'scripts/oakd_preview.py')]
    assert len(commands) == 2 + prepare_camera
    assert commands[-1][:4] == ['ros2', 'run', 'tb4_mission', 'doctor']
    assert ('--camera' in commands[-1]) == check_camera


def test_duplicate_mission_rejected_before_camera_preparation(monkeypatch):
    commands = []
    monkeypatch.setenv('OAKD_PREVIEW_SIZE', '1280x720')

    def checked(command, timeout):
        commands.append(command)
        return '/explorer\n'

    monkeypatch.setattr(session, 'checked', checked)
    with pytest.raises(RuntimeError, match='/explorer'):
        session.preflight(session.arguments(['run', 'explore']))
    assert commands == [['ros2', 'node', 'list']]


def test_cancel_waits_for_actual_terminal_confirmation(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(session.subprocess, 'run', lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, stdout='stop accepted\n'))
    (tmp_path / 'summary.json').write_text(json.dumps({'state': 'finished', 'stop_confirmed': True}))
    (tmp_path / 'targets_finalized.json').write_text(json.dumps({'finalized': True}))
    assert session.cancel_mission('explore', tmp_path)
    assert not (tmp_path / 'cancel_unconfirmed.json').exists()


def test_cancel_ack_without_terminal_stop_is_recorded_as_unconfirmed(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(session.subprocess, 'run', lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, stdout='stop accepted\n'))
    (tmp_path / 'summary.json').write_text(json.dumps({'state': 'error', 'stop_confirmed': False}))
    assert not session.cancel_mission('explore', tmp_path)
    assert (tmp_path / 'cancel_unconfirmed.json').is_file()


def test_stop_does_not_finish_before_target_export_ack(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(session.subprocess, 'run', lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, stdout='stop accepted\n'))
    (tmp_path / 'summary.json').write_text(json.dumps({'state': 'finished', 'stop_confirmed': True}))
    sleeps = []
    def finalize_after_wait(_duration):
        sleeps.append(True)
        (tmp_path / 'targets_finalized.json').write_text(json.dumps({'finalized': True}))
    monkeypatch.setattr(session.time, 'sleep', finalize_after_wait)
    assert session.cancel_mission('explore', tmp_path)
    assert sleeps, 'Robot stopped, but final marker export must also be acknowledged'


@pytest.mark.parametrize('returncode', [0, 1, None])
def test_stop_propagates_supervisor_result_after_process_exit(tmp_path, monkeypatch, returncode):
    import json
    state_path = tmp_path / 'session.json'
    output = tmp_path / 'mission-output'
    output.mkdir()
    state_path.write_text(json.dumps({
        'project': str(session.ROOT), 'supervisor_pid': 12345,
        'start_ticks': '123', 'output_dir': str(output),
    }))
    monkeypatch.setattr(session, 'STATE', state_path)
    alive = [True]
    monkeypatch.setattr(session, 'proc_start', lambda _pid: '123' if alive[0] else None)

    def terminate(_pid, _signal):
        alive[0] = False
        if returncode is not None:
            (output / 'shutdown.json').write_text(json.dumps({
                'supervisor_pid': 12345, 'start_ticks': '123', 'returncode': returncode,
            }))
        if returncode == 1:
            (output / 'cancel_unconfirmed.json').write_text('{"reason":"cancel unconfirmed"}')

    monkeypatch.setattr(session.os, 'kill', terminate)
    # Both a failed cleanup and a crash without a receipt must remain failures.
    assert session.stop() == (0 if returncode == 0 else 1)


@pytest.mark.parametrize('returncode', [0, 3])
def test_session_persists_exit_status_for_separate_stop_caller(tmp_path, monkeypatch, returncode):
    import io
    import json
    runtime = tmp_path / 'runtime'
    monkeypatch.setattr(session, 'RUNTIME', runtime)
    monkeypatch.setattr(session, 'STATE', runtime / 'session.json')
    monkeypatch.setenv('RESULTS_DIR', str(tmp_path / 'outputs'))
    monkeypatch.setattr(session, 'preflight', lambda _args: None)
    monkeypatch.setattr(session, 'proc_start', lambda _pid: '456')
    monkeypatch.setattr(session, 'shutdown_group', lambda _proc: None)
    monkeypatch.setattr(session, 'source_revision', lambda: {'git_commit': 'test-revision', 'git_dirty': False})

    class FinishedLaunch:
        pid = 23456
        stdout = io.BytesIO()

        def poll(self):
            return returncode

    monkeypatch.setattr(session.subprocess, 'Popen', lambda *_args, **_kwargs: FinishedLaunch())
    assert session.run(session.arguments(['run', 'slam', '--no-rviz'])) == returncode
    receipt_path, = (tmp_path / 'outputs').glob('*/shutdown.json')
    receipt = json.loads(receipt_path.read_text())
    assert receipt['returncode'] == returncode
    assert receipt['supervisor_pid'] == os.getpid()
    assert receipt['start_ticks'] == '456'
    assert not (runtime / 'session.json').exists()


@pytest.mark.parametrize('configured', [None, ''])
def test_default_run_data_survives_checkout_replacement(tmp_path, monkeypatch, capsys, configured):
    if configured is None:
        monkeypatch.delenv('RESULTS_DIR', raising=False)
    else:
        monkeypatch.setenv('RESULTS_DIR', configured)
    monkeypatch.setenv('HOME', str(tmp_path / 'robot-home'))
    assert session.run(session.arguments(['run', 'explore', '--dry-run'])) == 0
    output = capsys.readouterr().out
    assert str(tmp_path / 'robot-home' / 'tb4-runs') in output
    assert str(session.ROOT / 'results') not in output


def test_deployed_source_revision_from_archive_without_git(tmp_path, monkeypatch):
    monkeypatch.setattr(session, 'ROOT', tmp_path)
    assert session.source_revision() == {'git_commit': None, 'git_dirty': None}


def test_path_replanning_interval_forwarded_to_launch(monkeypatch):
    monkeypatch.setenv('PATH_REPLAN_INTERVAL_SEC', '1.0')
    args = session.arguments(['run', 'explore'])
    assert 'path_replan_interval_sec:=1.0' in session.launch_command(args, Path('/tmp/run'))


def test_wall_faces_only_for_a_fresh_robot_lap(tmp_path):
    ordinary = session.launch_command(session.arguments(['run', 'explore', '--right-wall-1m']), tmp_path)
    assert 'wall_faces:=true' not in ordinary
    for options in (['slam'], ['explore', '--map-only'], ['explore', '--right-wall'],
                    ['explore', '--target-count', '1'], ['explore', '--resume-boxes', str(tmp_path)]):
        with pytest.raises(SystemExit):
            session.arguments(['run', *options, '--wall-faces'])
