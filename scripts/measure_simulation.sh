#!/usr/bin/env bash
# Launch one headless run under the user manager so all ROS children are counted.
# Example: scripts/measure_simulation.sh --path-only --duration 45
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -f /sys/fs/cgroup/cgroup.controllers ]] || ! command -v systemd-run >/dev/null; then
    echo 'Ubuntu 게스트에서 systemd 사용자 세션과 cgroup v2로 실행하세요.' >&2
    exit 1
fi
exec systemd-run --user --pipe --wait --working-directory="$root" \
    -p CPUAccounting=yes -p MemoryAccounting=yes \
    -E OPENBLAS_NUM_THREADS=1 -E OMP_NUM_THREADS=1 bash -c '
    set -u
    group=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
    if [[ ! -r "$group/memory.peak" || ! -r "$group/cpu.stat" ]]; then
        echo "사용자 단위의 CPU 및 메모리 통계를 읽을 수 없습니다." >&2
        exit 1
    fi
    ./start.sh simulate --no-rviz "$@"
    result=$?
    # Read the service cgroup before it disappears on exit.
    printf "simulation_memory_peak_bytes=%s\n" "$(cat "$group/memory.peak")"
    awk "\$1 == \"usage_usec\" {print \"simulation_cpu_usec=\" \$2}" "$group/cpu.stat"
    exit "$result"
' measure-simulation "$@"
