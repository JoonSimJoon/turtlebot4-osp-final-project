"""Run the Mac checkout in a private build directory on an existing Lima VM."""
import argparse
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
VM = os.environ.get('TB4_LIMA_INSTANCE', 'tb4-jazzy')

# The Mac checkout is mounted read-only. Keep generated ROS files on Linux.
# Positional arguments stay separate, including paths containing spaces.
GUEST = r'''
set -euo pipefail
invoked_from=$PWD
source_root=$1
workspace=$2
action=$3
shift 3
test -r "$source_root/start.sh" || {
    echo "Lima에서 Mac 프로젝트를 읽을 수 없습니다. 홈 공유 설정을 확인하세요." >&2
    exit 1
}
cd "$source_root"
mkdir -p "$workspace/config" "$workspace/simulation/092909" "$workspace/output"
rsync -a --exclude=__pycache__ start.sh scripts src "$workspace/"
cp config/robot.env.example "$workspace/config/"
rsync -a --exclude=comparison --exclude=baseline simulation/092909/ "$workspace/simulation/092909/"
cd "$workspace"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ ! -f /opt/ros/jazzy/setup.bash ]]; then
    if [[ $action == setup ]]; then exec ./start.sh setup; fi
    echo "Lima 게스트에 Jazzy가 없습니다. ./start.sh setup 을 실행하세요." >&2
    exit 1
fi
./start.sh build
if [[ $action == simulate ]]; then
    cd "$invoked_from"
    exec "$workspace/start.sh" simulate --no-rviz --output-root "$workspace/output" "$@"
fi
'''


def run(action, args):
    if not shutil.which('limactl'):
        raise RuntimeError('Mac 시뮬레이션에는 limactl과 Ubuntu 24.04 Lima VM이 필요합니다. docs/HOME_SIMULATION.md 참고')
    options = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    options.add_argument('--output-root', type=Path, default=Path.home()/'tb4-sim-runs')
    options.add_argument('--preview', type=Path)
    parsed, forwarded = options.parse_known_args(args)
    if action != 'simulate' and args:
        options.error(f'{action} 명령에는 추가 인자를 지정할 수 없습니다.')
    listing = subprocess.check_output(['limactl', 'list', '--format', '{{.Name}} {{.Status}}'], text=True)
    status = dict(line.split() for line in listing.splitlines() if line).get(VM)
    if status not in ('Running', 'Stopped'):
        raise RuntimeError(f'Ubuntu 24.04 VM {VM}을 찾거나 시작할 수 없습니다. limactl list와 docs/HOME_SIMULATION.md를 확인하세요.')
    print(f'Mac → Lima {VM} ({status}) · Ubuntu ROS 2 Jazzy', flush=True)
    shell = ['limactl', '--log-level=warn', 'shell', '--start', '--workdir', str(Path.cwd()), VM]
    workspace = subprocess.check_output(shell + ['mktemp', '-d', '/tmp/tb4-sim.XXXXXXXXXX'],
                                        text=True).strip()
    if not re.fullmatch(r'/tmp/tb4-sim\.[a-zA-Z0-9]{10}', workspace):
        raise RuntimeError(f'예상하지 못한 VM 임시 경로 {workspace!r}')
    if parsed.preview:
        forwarded.extend(['--preview', workspace+'/preview.png'])
    result = subprocess.run(shell + ['bash', '-c', GUEST, 'tb4', str(ROOT), workspace, action, *forwarded])
    if result.returncode:
        print(f'실행 실패 · VM 진단 폴더 {VM}:{workspace}', file=sys.stderr)
        return result.returncode
    if action == 'simulate' and not any(a in ('-h', '--help') for a in forwarded):
        destination = parsed.preview.parent if parsed.preview else parsed.output_root
        destination = destination.expanduser().resolve()
        destination.mkdir(parents=True, exist_ok=True)
        source = 'preview.png' if parsed.preview else 'output'
        with TemporaryDirectory(dir=destination, prefix='.tb4-') as staging:
            subprocess.run(['limactl', 'copy', '--backend=scp', '-r',
                            f'{VM}:{workspace}/{source}', staging], check=True)
            if parsed.preview:
                target = parsed.preview.expanduser().resolve()
                (Path(staging)/source).replace(target)
            else:
                runs = list((Path(staging)/source).glob('*/simulation.json'))
                if len(runs) != 1:
                    raise RuntimeError(f'결과 폴더를 확인하세요. {VM}:{workspace}/output')
                target = destination/runs[0].parent.name
                if target.exists():
                    raise RuntimeError(f'이미 존재하는 결과 폴더입니다. {target}')
                runs[0].parent.rename(target)
            print(f'Mac 저장 위치 {target}', flush=True)
            if not parsed.preview and (target/'sim-result.png').exists():
                print(f'경로 그림 {target}/sim-result.png')
    subprocess.run(shell + ['rm', '-rf', '--', workspace], check=True)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(run(sys.argv[1], sys.argv[2:]))
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f'Mac 시뮬레이션 오류 · {error}')
