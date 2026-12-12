import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import tarfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('collect_logs', ROOT / 'scripts/collect_logs.py')
logs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(logs)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    root, home = tmp_path / 'checkout', tmp_path / 'home'
    root.mkdir()
    home.mkdir()
    monkeypatch.setattr(logs, 'ROOT', root)
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.delenv('RESULTS_DIR', raising=False)
    return root, home


def make_run(path, text='Collision Ahead - Exiting Spin\n'):
    path.mkdir(parents=True)
    (path / 'console.log').write_text(text)
    return path


def read_archive(path):
    with tarfile.open(path) as archive:
        names = archive.getnames()
        manifest = json.load(archive.extractfile('collection.json'))
        contents = {name: archive.extractfile(name).read() for name in names}
    return names, manifest, contents


def test_archive_contains_run_evidence_without_credentials_or_external_files(workspace):
    root, home = workspace
    run = make_run(home / 'tb4-runs' / '20261127-123000-000000')
    for name in ('state.json', 'summary.json', 'session.json', 'shutdown.json',
                 'targets_finalized.json', 'cancel_unconfirmed.json', 'failure.json'):
        (run / name).write_text('{}')
    (run / 'targets.csv').write_text('id,x,y\n')
    (run / 'velocity.csv').write_text('topic,linear_m_s\ncmd_vel,0.1\n')
    (run / 'paths.csv').write_text('end_x,end_y\n1,2\n')
    (run / 'marker_events.csv').write_text('id,status\n817,confirmed\n')
    (run / 'marker_quality.csv').write_text('opencv_ids,accepted_ids\n[],[]\n')
    (run / 'sensor_tf.csv').write_text('kind,z\ntf,-0.11\n')
    (run / 'robot_safety.csv').write_text('kind,source\nrosout,motion_control\n')
    (run / 'sensor_arrivals.csv').write_text('sensor,header_stamp_sec\nscan,123\n')
    (run / 'robot_link.csv').write_text('ping_status,rtt_ms\nreply,4.1\n')
    snapshots = run / 'marker_snapshots'
    snapshots.mkdir()
    for name in ('0001-raw.png', '0001-annotated.png', '0001.json'):
        (snapshots / name).write_bytes(b'marker image evidence')
    (snapshots / 'private.png').write_bytes(b'secret')
    verifications = run / 'marker_verifications'
    verifications.mkdir()
    (verifications / '0001-raw.png').write_bytes(b'frontal verification')
    (run / 'map.yaml').write_text('image: /external/private.pgm\n')
    (run / 'map.pgm').write_bytes(b'P5\n1 1\n255\n\x00')
    config = run / 'config'
    config.mkdir()
    (config / 'nav2.yaml').write_text('controller_server: {}\n')
    (config / 'slam.yaml').write_text('slam_toolbox: {}\n')
    (config / 'robot.env').write_text('PASSWORD=secret\n')
    (config / 'credential.key').write_text('secret')
    (run / 'assignment.pdf').write_text('private assignment')
    (run / 'robot.env').write_text('PASSWORD=secret')
    ros = run / 'ros_logs' / 'launch one'
    ros.mkdir(parents=True)
    (ros / 'launch.log').write_text('spin result 703')
    (ros / 'launch.log.1').write_text('older')
    (ros / 'launch.log.key').write_text('secret')
    (ros / 'robot.env').write_text('SECRET=secret')
    output, _ = logs.collect(run, home / 'my logs' / 'run.tar.gz')
    names, manifest, contents = read_archive(output)
    assert 'run/config/nav2.yaml' in names
    assert 'run/config/slam.yaml' in names
    assert 'run/state.json' in names
    assert 'run/targets.csv' in names
    assert 'run/velocity.csv' in names and 'run/paths.csv' in names
    assert 'run/marker_events.csv' in names
    assert 'run/marker_quality.csv' in names
    assert {'run/sensor_tf.csv', 'run/sensor_arrivals.csv', 'run/robot_link.csv'} <= set(names)
    assert 'run/robot_safety.csv' in names
    assert 'run/marker_snapshots/0001-raw.png' in names
    assert 'run/marker_snapshots/0001-annotated.png' in names
    assert 'run/marker_snapshots/0001.json' in names
    assert 'run/marker_verifications/0001-raw.png' in names
    assert 'run/map.pgm' in names
    assert 'run/ros_logs/launch one/launch.log.1' in names
    assert manifest['incomplete'] is False
    assert all(b'secret' not in content for content in contents.values())
    assert all('private.pgm' not in name and '.pdf' not in name for name in names)
    assert stat.S_IMODE(output.stat().st_mode) == 0o600


def test_active_run_precedes_newer_saved_run_and_is_labelled_incomplete(workspace, monkeypatch):
    root, home = workspace
    active = make_run(home / 'tb4-runs' / '20261126-123000-000000')
    make_run(home / 'tb4-runs' / '20261127-123000-000000')
    state = {'project': str(root), 'output_dir': str(active),
             'supervisor_pid': 123, 'start_ticks': '123456'}
    monkeypatch.setattr(logs, 'process_start', lambda pid: '123456' if pid == 123 else None)
    (active / 'session.json').write_text(json.dumps(state))
    (root / '.runtime').mkdir()
    (root / '.runtime' / 'session.json').write_text(json.dumps(state))
    selected, warnings = logs.select_run()
    assert selected == active
    output, _ = logs.collect(selected, home / 'snapshot.tar.gz', warnings)
    _, manifest, contents = read_archive(output)
    assert manifest['incomplete'] is True
    assert '부분 스냅샷' in manifest['snapshot_note']
    assert b'Collision Ahead' in contents['run/console.log']


@pytest.mark.parametrize('recorded,observed', [
    ('123456', None),  # Dead process or /proc unavailable on macOS.
    ('123456', '999999'),  # PID reused by a different process.
    (None, None),  # Legacy session without process identity is unprovable.
])
def test_stale_or_unprovable_active_record_falls_back_to_latest(
        workspace, monkeypatch, recorded, observed):
    root, home = workspace
    old = make_run(home / 'tb4-runs' / '20261126-123000-000000')
    newest = make_run(home / 'tb4-runs' / '20261127-123000-000000')
    state = {'project': str(root), 'output_dir': str(old),
             'supervisor_pid': 123, 'start_ticks': recorded}
    (old / 'session.json').write_text(json.dumps(state))
    (root / '.runtime').mkdir()
    (root / '.runtime' / 'session.json').write_text(json.dumps(state))
    monkeypatch.setattr(logs, 'process_start', lambda _pid: observed)
    selected, warnings = logs.select_run()
    assert selected == newest
    assert warnings and '프로세스' in warnings[0]


def test_process_start_reads_linux_identity_and_rejects_dead_processes(tmp_path, monkeypatch):
    monkeypatch.setattr(logs, 'PROC_ROOT', tmp_path)
    process = tmp_path / '123'
    process.mkdir()
    status = process / 'stat'
    # The process name can contain spaces and ')' characters.
    status.write_text('123 (python worker) name) S ' + '0 ' * 18 + '123456 0')
    assert logs.process_start(123) == '123456'
    status.write_text('123 (zombie) Z ' + '0 ' * 18 + '123456 0')
    assert logs.process_start(123) is None
    assert logs.process_start(124) is None
    assert logs.process_start('../123') is None
    assert logs.process_start(True) is None


def test_latest_discovery_supports_custom_and_legacy_roots(workspace, monkeypatch):
    root, home = workspace
    old = make_run(root / 'results' / '20261125-120000')
    make_run(home / 'tb4-runs' / '20261126-120000')
    custom = home / 'my configured runs'
    newest = make_run(custom / '20261127-120000-000001')
    monkeypatch.setenv('RESULTS_DIR', str(custom))
    # Directory copying may change mtime; timestamped names retain their run order.
    os.utime(old, (2000000000, 2000000000))
    assert logs.select_run()[0] == newest
    assert logs.select_run(str(old))[0] == old


def test_unnamed_legacy_run_uses_directory_mtime(workspace):
    root, _ = workspace
    first = make_run(root / 'results' / 'first')
    second = make_run(root / 'results' / 'second')
    os.utime(first, (100, 100))
    os.utime(second, (200, 200))
    assert logs.select_run()[0] == second


def test_newer_manual_map_export_cannot_mask_run_diagnostics(workspace):
    _, home = workspace
    run = make_run(home / 'tb4-runs' / '20261127-120000')
    exported = home / 'tb4-runs' / 'map-20261127-130000'
    exported.mkdir()
    (exported / 'map.yaml').write_text('image: map.pgm\n')
    (exported / 'map.pgm').write_bytes(b'P5\n1 1\n255\n\x00')
    os.utime(exported, (2000000000, 2000000000))
    assert logs.select_run()[0] == run
    # An explicit request can still collect the map-only export.
    assert logs.select_run(str(exported))[0] == exported
    archive, _ = logs.collect(exported, home / 'map-export.tar.gz')
    assert set(read_archive(archive)[0]) == {'run/map.yaml', 'run/map.pgm', 'collection.json'}


def test_marker_results_are_run_evidence_without_console_log(workspace):
    _, home = workspace
    markers = home / 'tb4-runs' / 'marker-test-20261127-130000'
    markers.mkdir(parents=True)
    (markers / 'targets.csv').write_text('id,x,y\n')
    (markers / 'targets_finalized.json').write_text('{"finalized": true}')
    assert logs.select_run()[0] == markers


def test_symlink_files_and_directories_never_escape_run(workspace):
    root, home = workspace
    run = make_run(root / 'results' / '20261127-120000')
    secret = home / 'secret'
    secret.mkdir()
    (secret / 'private.log').write_text('credential must not appear')
    (run / 'state.json').symlink_to(secret / 'private.log')
    (run / 'config').symlink_to(secret, target_is_directory=True)
    ros = run / 'ros_logs'
    ros.mkdir()
    (ros / 'outside').symlink_to(secret, target_is_directory=True)
    (ros / 'linked.log').symlink_to(secret / 'private.log')
    output, _ = logs.collect(run, home / 'safe.tar.gz')
    names, manifest, contents = read_archive(output)
    assert names == ['run/console.log', 'collection.json']
    assert len(manifest['warnings']) == 4
    assert all(b'credential must not appear' not in content for content in contents.values())
    linked_run = root / 'linked-run'
    linked_run.symlink_to(run, target_is_directory=True)
    with pytest.raises(ValueError, match='실행 로그가 없는'):
        logs.select_run(str(linked_run))


def test_missing_logs_error_explains_execution_computer(workspace, capsys):
    assert logs.main([]) == 1
    assert '실행했던 컴퓨터' in capsys.readouterr().err


@pytest.mark.parametrize('link_directory', [False, True])
def test_snapshot_symlinks_are_excluded(workspace, link_directory):
    root, home = workspace
    run = make_run(root / 'results' / 'run')
    secret = home / 'secret'
    secret.mkdir()
    (secret / '0001-raw.png').write_bytes(b'private content')
    snapshots = run / 'marker_snapshots'
    if link_directory:
        snapshots.symlink_to(secret, target_is_directory=True)
    else:
        snapshots.mkdir()
        (snapshots / '0001-raw.png').symlink_to(secret / '0001-raw.png')
    output, _ = logs.collect(run, home / 'safe.tar.gz')
    names, manifest, _ = read_archive(output)
    assert names == ['run/console.log', 'collection.json']
    assert len(manifest['warnings']) == 1


def test_existing_archive_is_not_overwritten(workspace):
    root, home = workspace
    run = make_run(root / 'results' / 'run')
    output = home / 'existing.tar.gz'
    output.write_bytes(b'keep previous archive')
    with pytest.raises(FileExistsError):
        logs.collect(run, output)
    assert output.read_bytes() == b'keep previous archive'


def test_limit_error_removes_incomplete_archive(workspace, monkeypatch):
    root, home = workspace
    run = make_run(root / 'results' / 'run')
    monkeypatch.setattr(logs, 'MAX_BYTES', 1)
    output = home / 'partial.tar.gz'
    with pytest.raises(ValueError, match='100 MiB'):
        logs.collect(run, output)
    assert not output.exists()


def test_cli_reads_local_config_without_ros_or_discovery(tmp_path):
    import shutil
    # Do not let real mission runs in the developer checkout outrank fixtures.
    checkout = tmp_path / 'isolated checkout'
    (checkout / 'scripts').mkdir(parents=True)
    shutil.copy2(ROOT / 'start.sh', checkout / 'start.sh')
    shutil.copy2(ROOT / 'scripts/collect_logs.py', checkout / 'scripts/collect_logs.py')
    run = make_run(tmp_path / 'runs with spaces' / '20261127-120000')
    config = tmp_path / 'local robot.env'
    config.write_text(f'RESULTS_DIR="{run.parent}"\nROS_DISTRO=uninstalled\n'
                      'TB4_DISCOVERY_SETUP=/nonexistent/discovery/setup.bash\n')
    output = tmp_path / 'archive with spaces.tar.gz'
    result = subprocess.run(
        ['bash', str(checkout / 'start.sh'), 'logs', '--output', str(output)],
        env=dict(os.environ, TB4_CONFIG=str(config), HOME=str(tmp_path)),
        cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert output.is_file()
    assert read_archive(output)[1]['run_directory'] == str(run)


def test_default_archive_stays_outside_checkout(workspace):
    root, home = workspace
    make_run(root / 'results' / '20261127-120000')
    assert logs.main([]) == 0
    assert len(list((home / 'tb4-logs').glob('*.tar.gz'))) == 1
    assert not list(root.rglob('*.tar.gz'))
