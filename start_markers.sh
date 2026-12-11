#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$task_root/scripts/common.sh"
load_config
source_workspace
if [[ -n "${OAKD_PREVIEW_SIZE:-}" ]]; then
  /usr/bin/python3 "$task_root/scripts/oakd_preview.py"
fi
task_calibration_scale=1.0
if [[ "${OAKD_SENSOR_PROFILE:-}" == wide ]]; then
  task_calibration_scale="${OAKD_WIDE_CALIBRATION_SCALE:-1.0}"
fi
task_output="${RESULTS_DIR:-$HOME/tb4-runs}/marker-test-$(date +%Y%m%d-%H%M%S-%N)"
printf '마커 테스트 결과 폴더: %s\n' "$task_output"
exec ros2 launch tb4_mission mission.launch.py \
  mode:=slam marker_detection:=true autostart:=false rviz:=true camera_view:=true \
  output_dir:="$task_output" \
  image_topic:="$IMAGE_TOPIC" camera_info_topic:="$CAMERA_INFO_TOPIC" \
  camera_calibration_scale:="$task_calibration_scale" \
  scan_topic:="$SCAN_TOPIC" map_frame:="$MAP_FRAME" \
  odom_frame:="$ODOM_FRAME" base_frame:="$BASE_FRAME" \
  slam_odom_frame:="$SLAM_ODOM_FRAME"

