#!/usr/bin/env bash
set -euo pipefail
TB4_ENTRY_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
usage() {
  cat <<'HELP'
TurtleBot4 OSP 프로젝트 (Ubuntu 24.04 / ROS 2 Jazzy)
  macOS 시뮬레이션은 로컬 Lima VM tb4-jazzy 사용 (TB4_LIMA_INSTANCE로 변경)
  ./start.sh setup                    최초 의존성 설치 + 빌드
  ./start.sh build                    변경 코드 빌드
  ./start.sh doctor [--camera] [--navigation] [--timeout 20]
  ./start.sh explore [--no-rviz]       SLAM + Nav2 + 자율 탐사 + 마커 (시작 명령)
  ./start.sh explore --camera-view     RViz에 ArUco 영상 추가 (기본은 영상 표시 안 함)
  ./start.sh explore --surface-view    카메라로 볼 수 있는 면을 고려해 탐사 목표 선택
  ./start.sh explore --right-wall     우수법 주행 + 별도 ArUco 영상 창 + 직각 코너 기록
  ./start.sh explore --right-wall-1m  긴 벽에서 약 95 cm 직진 + 돌출부 끝 C 확인
  ./start.sh simulate [092909|실행폴더]  기본 제공 지도로 새 SLAM → 우수법 → 상자 4면 조사
  ./start.sh simulate --path-only --no-rviz  영상 없이 카메라 보정과 TF로 경로 시험
  ./start.sh simulate --fast --box-planner diagonal  상자 대각선 관측 순서 최적화
  ./start.sh simulate --fast --box-planner marker  마커 관측 가능성을 포함한 경로 최적화
  ./start.sh simulate --fast --box-planner marker-look  대각선 경로에서 상자 쪽을 추가 관측하는 실험
  ./start.sh simulate --fast --box-evidence  SLAM의 두 변과 라이다 모서리로 상자 후보 검증
  ./start.sh simulate --fast --box-evidence --box-wall-fallback  벽 주행 표본 누락 시 SLAM 벽 거리 사용
  ./start.sh simulate --box1 X Y --box2 X Y --preview 배치.png  두 상자 위치 미리보기
  ./start.sh simulate --fast  092909 영상 없이 우수법 최대 8배·상자 조사 최대 4배
  ./start.sh simulate --path-only --no-rviz --speed 5  고정 목표 배율로 실험
  ./start.sh score --history [실행폴더 ...]  14회 기록과 새 경로의 마커 노출 추정
  ./start.sh analyze 실행폴더 --no-replay  GIF 생성을 생략하고 지도·지표 분석
  ./start.sh simulate --edit ~/tb4-layout.yaml  지도 위에서 장애물 이동·회전
  ./start.sh simulate --layout 배치.yaml --preview 배치.png
  ./start.sh analyze --sim-latest      최근 시뮬레이션의 지도·벽 관측·마커·상자 평가
  ./start_visual_coverage.sh          카메라 벽면 관측을 반영한 프런티어 탐사
  ./start_visual_coverage.sh --target-count 32
  ./start.sh explore --resume-boxes <실행폴더>  저장 지도와 마지막 자세로 상자 조사만 재개
  ./start.sh explore --restart-boxes <실행폴더> 저장 지도에서 완료된 상자까지 처음부터 다시 조사
                                         출발 자세 지정은 --initial-pose X Y YAW (m, m, rad)
                                         로봇을 옮겼으면 --manual-pose 추가 후 RViz에서 자세 지정
  ./start.sh explore --map-only        SLAM + Nav2 지도 전체 탐색 (카메라 대기 없음)
  ./start.sh slam [--no-rviz]          SLAM + RViz (자율 이동 없음)
  ./start.sh navigate /abs/map.yaml   저장 지도 + Nav2 + RViz (초기 위치 지정 필요)
  ./start.sh save-map [output_dir]    실행 중인 SLAM 지도를 파일로 저장
  ./start.sh analyze [run_directory]   동선·카메라 예상 화각·벽면 관측·확정 마커 분석
  ./start.sh logs [run_directory] [--output archive.tar.gz]  활성/최신 실행 로그 수집
  ./start.sh stop                     이 프로젝트가 실행한 세션만 종료
  ./start.sh explore --dry-run        실제 실행 없이 명령/설정 확인 (macOS 가능)
HELP
}
if [[ $# -eq 0 ]]; then
  if [[ ! -t 0 ]]; then usage; exit 2; fi
  printf '\n1) 자율 탐사 시작  2) SLAM  3) 저장 지도 주행  4) 연결 진단\n5) 최초 설치       6) 빌드  7) 종료  8) 로그 수집\n'
  read -r -p '선택: ' task_choice
  case "$task_choice" in
    1) set -- explore;; 2) set -- slam;;
    3) read -r -p '지도 YAML 절대 경로: ' task_map; set -- navigate "$task_map";;
    4) set -- doctor --camera;; 5) set -- setup;; 6) set -- build;; 7) set -- stop;; 8) set -- logs;;
    *) usage; exit 2;;
  esac
fi
if [[ "$(uname -s)" == Darwin ]]; then
  case "$1" in
    setup|build|simulate) exec python3 "$TB4_ENTRY_ROOT/scripts/lima_sim.py" "$@";;
    analyze|score)
      if [[ -x "$TB4_ENTRY_ROOT/.venv/bin/python3" ]]; then
        export PATH="$TB4_ENTRY_ROOT/.venv/bin:$PATH"
      fi
      ;;
  esac
fi
case "$1" in
  -h|--help|help) usage;;
  setup|build|stop) task_action="$1"; shift; [[ $# -eq 0 ]] || { usage; exit 2; }; exec "$TB4_ENTRY_ROOT/scripts/$task_action.sh";;
  explore|slam|navigate) exec "$TB4_ENTRY_ROOT/scripts/run.sh" "$@";;
  score)
    shift
    exec python3 "$TB4_ENTRY_ROOT/scripts/score_exposure.py" "$@"
    ;;
  simulate)
    shift
    source "$TB4_ENTRY_ROOT/scripts/common.sh"
    source_workspace
    exec /usr/bin/python3 "$TB4_ENTRY_ROOT/scripts/simulate.py" "$@"
    ;;
  save-map) shift; exec "$TB4_ENTRY_ROOT/scripts/save_map.sh" "$@";;
  logs|analyze)
    task_action="$1"
    shift
    # Read only local settings: collecting saved files does not need ROS or discovery.
    task_config="${TB4_CONFIG:-$TB4_ENTRY_ROOT/config/robot.env}"
    if [[ ! -f "$task_config" && -z "${TB4_CONFIG:-}" ]]; then
      task_config="$TB4_ENTRY_ROOT/config/robot.env.example"
    fi
    if [[ ! -f "$task_config" ]]; then
      printf '설정 파일이 없습니다: %s\n' "$task_config" >&2
      exit 1
    fi
    set -a
    source "$task_config"
    set +a
    if [[ "$task_action" == analyze ]]; then
      exec python3 "$TB4_ENTRY_ROOT/scripts/analyze_run.py" "$@"
    fi
    exec python3 "$TB4_ENTRY_ROOT/scripts/collect_logs.py" "$@"
    ;;
  doctor)
    shift
    source "$TB4_ENTRY_ROOT/scripts/common.sh"
    require_linux
    load_config
    source_workspace
    exec ros2 run tb4_mission doctor "$@"
    ;;
  *) usage >&2; exit 2;;
esac
