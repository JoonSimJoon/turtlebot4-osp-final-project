#!/usr/bin/env python3
"""Bundle a local run's diagnostics without ROS, robot commands, or uploads."""
import argparse
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
PROC_ROOT = Path('/proc')
MAX_BYTES = 100 * 1024 * 1024
RUN_FILES = {
    'console.log', 'session.json', 'state.json', 'summary.json', 'shutdown.json',
    'failure.json', 'cancel_unconfirmed.json', 'targets.csv', 'targets_finalized.json',
    'map.yaml', 'map.pgm', 'map.png', 'velocity.csv', 'paths.csv', 'box_routes.jsonl', 'marker_events.csv',
    'sensor_tf.csv', 'sensor_arrivals.csv', 'robot_link.csv',
    'robot_safety.csv',
    'marker_quality.csv',
    'visual_coverage.json', 'wall-coverage.png',
}
CONFIG_FILES = {'nav2.yaml', 'slam.yaml', 'localization.yaml', 'mission.rviz', 'surface_nav.yaml',
                'navigation.xml', 'navigation-original.xml'}
MAP_FILES = {'map.yaml', 'map.pgm', 'map.png'}


def read_json(path):
    if path.is_symlink():
        raise ValueError(f'심볼릭 링크인 세션 정보는 읽지 않습니다: {path}')
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f'JSON 객체가 아닌 세션 정보입니다: {path}')
    return value


def is_run(path, *, allow_map_only=False):
    # save-map writes map-* directories beside mission runs. They are valid
    # explicit exports but cannot replace a mission's diagnostics automatically.
    evidence = RUN_FILES if allow_map_only else RUN_FILES - MAP_FILES
    return (not path.is_symlink() and path.is_dir() and
            any((path / name).is_file() and not (path / name).is_symlink()
                for name in evidence))


def run_time(path):
    for pattern in ('%Y%m%d-%H%M%S-%f', '%Y%m%d-%H%M%S'):
        try:
            return datetime.strptime(path.name, pattern).timestamp()
        except ValueError:
            pass
    return path.stat().st_mtime


def process_start(pid):
    """Linux start ticks identify a live supervisor without signalling it."""
    if type(pid) is not int or pid <= 0:
        return None
    try:
        fields = (PROC_ROOT / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
        return fields[19] if fields[0] not in ('Z', 'X') else None
    except (OSError, IndexError):
        # /proc is unavailable on macOS and saved checkouts can contain stale PIDs.
        return None


def select_run(explicit=None):
    if explicit:
        candidate = Path(explicit).expanduser()
        if not is_run(candidate, allow_map_only=True):
            raise ValueError(f'실행 로그가 없는 디렉터리입니다: {candidate}. '
                             'console.log 또는 state.json 등이 있는 실행 디렉터리를 지정하세요.')
        return candidate.resolve(), []
    warnings = []
    active_path = ROOT / '.runtime' / 'session.json'
    if active_path.exists() or active_path.is_symlink():
        try:
            active = read_json(active_path)
            candidate = Path(active['output_dir']).expanduser()
            if active.get('project') != str(ROOT):
                raise ValueError('다른 프로젝트의 활성 세션입니다')
            pid, ticks = active.get('supervisor_pid'), active.get('start_ticks')
            if (not isinstance(ticks, str) or not ticks.isdigit() or
                    process_start(pid) != ticks):
                raise ValueError('기록된 실행 프로세스가 현재 실행 중인지 확인할 수 없습니다')
            if is_run(candidate) and not (candidate / 'shutdown.json').exists():
                saved = read_json(candidate / 'session.json')
                if (saved.get('project') == str(ROOT) and
                        saved.get('output_dir') == str(candidate) and
                        saved.get('supervisor_pid') == pid and
                        saved.get('start_ticks') == ticks):
                    return candidate.resolve(), warnings
        except (OSError, KeyError, TypeError, ValueError) as error:
            warnings.append(f'활성 세션 정보를 사용할 수 없어 저장된 실행을 찾았습니다: {error}')
    roots = [Path.home() / 'tb4-runs', ROOT / 'results']
    if os.getenv('RESULTS_DIR'):
        roots.insert(0, Path(os.environ['RESULTS_DIR']).expanduser())
    runs = set()
    for directory in roots:
        if directory.is_symlink():
            warnings.append(f'심볼릭 링크 결과 디렉터리를 건너뛰었습니다: {directory}')
        elif directory.is_dir():
            runs.update(path.resolve() for path in directory.iterdir() if is_run(path))
    if not runs:
        searched = ', '.join(str(path) for path in roots)
        raise ValueError(f'저장된 실행 로그가 없습니다. 검색 경로: {searched}. '
                         '실행했던 컴퓨터에서 ./start.sh logs 실행_디렉터리 를 실행하세요.')
    return max(runs, key=lambda path: (run_time(path), str(path))), warnings


def diagnostic_files(run, warnings):
    files = []

    def add(path):
        mode = path.lstat().st_mode
        if stat.S_ISREG(mode):
            files.append(path)
        else:
            warnings.append(f'일반 파일이 아니어서 제외했습니다: {path.relative_to(run)}')

    for name in sorted(RUN_FILES):
        path = run / name
        if path.exists() or path.is_symlink():
            add(path)
    config = run / 'config'
    if config.is_symlink():
        warnings.append('심볼릭 링크 디렉터리를 제외했습니다: config')
    elif config.is_dir():
        for name in sorted(CONFIG_FILES):
            path = config / name
            if path.exists() or path.is_symlink():
                add(path)
    for name in ('marker_snapshots', 'marker_verifications'):
        snapshots = run / name
        if snapshots.is_symlink():
            warnings.append(f'심볼릭 링크 디렉터리를 제외했습니다: {name}')
        elif snapshots.is_dir():
            for path in sorted(snapshots.iterdir()):
                if re.fullmatch(r'\d{4}(?:-(?:raw|annotated)\.png|\.json)', path.name):
                    add(path)
    logs = run / 'ros_logs'
    if logs.is_symlink():
        warnings.append('심볼릭 링크 디렉터리를 제외했습니다: ros_logs')
    elif logs.is_dir():
        def walk_error(error):
            raise error
        for directory, subdirs, names in os.walk(logs, followlinks=False, onerror=walk_error):
            parent = Path(directory)
            for name in list(subdirs):
                path = parent / name
                if path.is_symlink():
                    subdirs.remove(name)
                    warnings.append(f'심볼릭 링크 디렉터리를 제외했습니다: {path.relative_to(run)}')
            for name in sorted(names):
                # ROS logs only; never bundle configuration, keys, PDFs, or arbitrary files.
                if name.endswith('.log') or name.rpartition('.log.')[2].isdigit():
                    add(parent / name)
    return sorted(files)


def checkout_info():
    info = {'git_commit': None, 'package_version': None}
    try:
        info['git_commit'] = subprocess.check_output(
            ['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
            text=True, stderr=subprocess.DEVNULL, timeout=3).strip()
    except (OSError, subprocess.SubprocessError):
        pass
    package = ROOT / 'src/tb4_mission/package.xml'
    if package.is_file():
        info['package_version'] = ET.parse(package).getroot().findtext('version')
    return info


def collect(run, output, warnings=None):
    warnings = list(warnings or [])
    files = diagnostic_files(run, warnings)
    if not files:
        raise ValueError(f'수집 가능한 실행 로그가 없습니다: {run}')
    # A finished mission can still have an active launch. Only the supervisor receipt
    # confirms that console/ROS writers have stopped; no receipt means a live/partial copy.
    incomplete = not any(path.name == 'shutdown.json' for path in files)
    manifest = {
        'format_version': 1,
        'collected_at': datetime.now(timezone.utc).isoformat(),
        'run_directory': str(run),
        'incomplete': incomplete,
        'snapshot_note': ('실행 중이거나 정상 종료 확인 전의 부분 스냅샷입니다. '
                          '수집 후 기록되는 로그는 포함되지 않습니다.' if incomplete
                          else '종료 확인 파일을 포함한 실행 로그 스냅샷입니다.'),
        'checkout_at_collection': checkout_info(),
        'collector_environment': {key: os.getenv(key) for key in (
            'ROS_DISTRO', 'ROS_DOMAIN_ID', 'RMW_IMPLEMENTATION', 'ROS_LOCALHOST_ONLY')},
        'files': [],
        'warnings': warnings,
    }
    output = Path(output).expanduser().absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    # O_EXCL also refuses existing symlinks; diagnostics may contain private room data.
    fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, 'wb') as archive_file, tarfile.open(
                fileobj=archive_file, mode='w:gz') as archive:
            total = 0
            for path in files:
                for parent in path.parents:
                    if parent == run:
                        break
                    if parent.is_symlink():
                        raise ValueError(f'수집 도중 경로가 심볼릭 링크로 바뀌었습니다: {path}')
                descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
                with os.fdopen(descriptor, 'rb') as source:
                    attributes = os.fstat(source.fileno())
                    if not stat.S_ISREG(attributes.st_mode):
                        raise ValueError(f'일반 파일이 아닙니다: {path}')
                    if total + attributes.st_size > MAX_BYTES:
                        raise ValueError('수집할 파일이 100 MiB를 초과합니다. '
                                         '큰 ROS 로그는 별도로 보관한 뒤 다시 수집하세요.')
                    data = source.read(attributes.st_size)
                total += len(data)
                relative = path.relative_to(run).as_posix()
                member = tarfile.TarInfo('run/' + relative)
                member.size, member.mode, member.mtime = len(data), 0o600, attributes.st_mtime
                archive.addfile(member, io.BytesIO(data))
                manifest['files'].append({'path': relative, 'bytes': len(data)})
            encoded = json.dumps(manifest, ensure_ascii=False, indent=2).encode()
            member = tarfile.TarInfo('collection.json')
            member.size, member.mode = len(encoded), 0o600
            archive.addfile(member, io.BytesIO(encoded))
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    return output, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory', nargs='?', help='실행 결과 디렉터리; 생략하면 활성/최신 실행')
    parser.add_argument('--output', help='새 .tar.gz 파일 경로; 기존 파일은 덮어쓰지 않음')
    args = parser.parse_args(argv)
    try:
        run, warnings = select_run(args.run_directory)
        output = args.output or Path.home() / 'tb4-logs' / (
            'tb4-logs-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f') + '.tar.gz')
        archive, manifest = collect(run, output, warnings)
        print(f'로그 압축 파일: {archive}')
        print(f'대상 실행: {run}')
        print(manifest['snapshot_note'])
        for warning in manifest['warnings']:
            print(f'주의: {warning}', file=sys.stderr)
        return 0
    except (OSError, ValueError, ET.ParseError) as error:
        print(f'로그 수집 실패: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
