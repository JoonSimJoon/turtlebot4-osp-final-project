#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
require_linux
load_config
source_ros
cd -- "$TB4_ROOT"
/usr/bin/colcon build --packages-select tb4_mission
printf '\n빌드 완료. 집에서 092909 시뮬레이션을 시작하려면 ./start.sh simulate 를 실행하세요.\n'
printf '실물 주행은 로봇 LAN 연결과 config/robot.env 설정 후 ./start.sh doctor 로 점검하세요.\n'
