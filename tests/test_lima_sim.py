"""Exercise the Mac launcher with a stand-in for Lima, including on Linux CI."""
import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def mac(tmp_path):
    def executable(name, code):
        file = tmp_path/name
        file.write_text('#!/usr/bin/env bash\nset -eu\n'+code)
        file.chmod(0o755)

    executable('uname', 'echo Darwin')
    executable('limactl', r'''
case " $* " in
  *" list "*) echo "guest Stopped";;
  *" mktemp "*) echo /tmp/tb4-sim.X123456789;;
  *" bash -c "*) printf '%s\n' "$@" > "$TRACE"; exit "${GUEST_STATUS:-0}";;
  *" copy "*)
    if [[ "$4" == */preview.png ]]; then
      echo preview > "$5/preview.png"
    else
      mkdir -p "$5/output/20261213-120000-000000"
      echo '{}' > "$5/output/20261213-120000-000000/simulation.json"
    fi;;
  *" rm "*) touch "$TRACE.done";;
  *) exit 8;;
esac
''')
    def invoke(*args, status=0):
        env = dict(os.environ, PATH=str(tmp_path)+os.pathsep+os.environ['PATH'],
                   TB4_LIMA_INSTANCE='guest', TRACE=str(tmp_path/'trace'), GUEST_STATUS=str(status))
        return subprocess.run(['bash', str(ROOT/'start.sh'), *args], cwd=tmp_path,
                              text=True, capture_output=True, env=env)
    return invoke


def test_mac_simulation_preserves_options_and_returns_only_finished_copy(mac, tmp_path):
    dest = tmp_path/'my runs'
    result = mac('simulate', '--fast', '--box-planner', 'diagonal', '--layout', 'my layout.yaml',
                 '--output-root', str(dest))
    assert result.returncode == 0, result.stderr
    assert (dest/'20261213-120000-000000/simulation.json').is_file()
    args = (tmp_path/'trace').read_text().splitlines()
    assert '--start' in args and 'guest' in args
    assert args[-5:] == ['--fast', '--box-planner', 'diagonal', '--layout', 'my layout.yaml']
    assert (tmp_path/'trace.done').is_file()


def test_failed_guest_does_not_publish_a_run_or_remove_diagnostics(mac, tmp_path):
    result = mac('simulate', '--fast', '--output-root', 'runs', status=7)
    assert result.returncode == 7
    assert not (tmp_path/'runs').exists() and not (tmp_path/'trace.done').exists()


def test_mac_preview_and_setup(mac, tmp_path):
    assert mac('setup').returncode == 0
    result = mac('simulate', '--preview', 'my layout.png')
    assert result.returncode == 0, result.stderr
    assert (tmp_path/'my layout.png').read_text() == 'preview\n'
