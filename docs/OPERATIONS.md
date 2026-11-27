# 로봇 연결과 시연 운영

## 장비를 처음 받았을 때

TurtleBot4 모델과 Raspberry Pi의 ROS 배포판부터 확인합니다. 로봇에 이미 설치된 환경을 기준으로 노트북을 맞추세요. 이 프로젝트의 지원 구성은 Ubuntu 24.04 + Jazzy, namespace 없는 단일 로봇입니다. 로봇의 OS·펌웨어·네트워크를 자동 변경하지 않습니다.

로봇의 기존 설정으로 SSH 접속이 된다면 다음 읽기 전용 명령으로 배포판과 서비스를 확인할 수 있습니다.

```bash
ls /opt/ros
systemctl --type=service | grep -E 'turtlebot|create|oak'
```

`/opt/ros/humble`만 있다면 이 프로젝트의 Jazzy 설정으로 실행하지 않습니다. 과제 담당자와 배포판을 확인한 후 노트북/프로젝트를 맞춰야 합니다. 수업 로봇을 임의로 재설치하지 마세요.

## LAN 연결과 DDS

공식 기본 유선 설정은 로봇 `192.168.185.3`, 노트북은 예시 `192.168.185.2/24`입니다. 같은 주소를 양쪽에 넣으면 안 됩니다. 로봇과 같은 네트워크에 있는 것과 ROS 데이터가 발견되는 것은 별개입니다.

| 설정 | 확인할 내용 |
|---|---|
| `ROS_DOMAIN_ID` | 로봇과 노트북이 같아야 함. 여러 팀이 기본값 0을 공유하면 다른 로봇이 보일 수 있음 |
| `RMW_IMPLEMENTATION` | 학교 로봇의 설정과 일치. 예제는 `rmw_fastrtps_cpp` |
| `ROS_DISCOVERY_SERVER` | 서버를 사용하는 로봇에서만 해당 서버와 ID 슬롯을 맞춰 설정 |
| `ROS_SUPER_CLIENT` | Fast DDS Discovery Server에서 CLI로 전체 그래프를 검사하는 PC라면 공식 설정에 따라 사용 |
| `TB4_DISCOVERY_SETUP` | 기존 공식 user-PC discovery setup 파일이 있다면 그 경로 지정 |
| `ROS_LOCALHOST_ONLY` | 실물 연결에서는 1로 남아 있으면 안 됨. 로컬 검증에서만 1 사용 |
| 양쪽 시계 | 영상/스캔/TF 시각이 맞아야 함. NTP/chrony 등 기존 시간 동기화 상태 확인 |

설정은 `config/robot.env`에서 관리합니다. DDS 환경을 바꾼 터미널에서 기존 ROS daemon이 예전 설정을 유지한다면 `ros2 daemon stop` 후 다시 진단합니다. 프로젝트가 다른 ROS 작업의 daemon을 임의로 종료하지는 않습니다.

```bash
./start.sh doctor --camera --timeout 20
```

운영 체제 방화벽이나 DDS discovery mode 때문에 그래프가 보이지 않으면 공식 [네트워킹 문서](https://turtlebot.github.io/turtlebot4-user-manual/setup/networking.html)의 학교 설정과 비교합니다. IP가 통한다고 센서 수신을 생략하지 않습니다.

## 센서 토픽이 다를 때

공식 기본값은 아래와 같습니다. 실제 토픽은 로봇 이미지/카메라 설정에 따라 달라질 수 있습니다.

```bash
source /opt/ros/jazzy/setup.bash
ros2 topic list -t
ros2 topic info /scan -v
ros2 topic info /oakd/rgb/preview/image_raw -v
ros2 topic info /oakd/rgb/preview/camera_info -v
ros2 run tf2_ros tf2_echo odom base_link
```

환경 파일을 적용하려면 프로젝트 터미널에서 `source scripts/common.sh; load_config; source_workspace`를 먼저 사용할 수 있습니다. 소스할 파일은 직접 편집한 신뢰하는 로컬 파일이어야 합니다.

RGB 원본과 대응하는 CameraInfo를 한 쌍으로 설정합니다. 압축 이미지 토픽은 이 노드의 입력 타입 `sensor_msgs/Image`와 다릅니다. 카메라 광학 프레임과 LiDAR 프레임 사이의 TF는 기존 로봇 bringup이 제공해야 합니다. 이름만 비슷한 임의의 static TF를 추가하면 위치가 틀어집니다.

기본 OAK preview는 해상도가 작아 멀리 있는 작은 마커를 못 읽을 수 있습니다. 실험에서 인식이 부족하면 로봇에 이미 제공되는 더 높은 해상도의 RGB Image와 정확히 대응하는 CameraInfo 토픽을 선택합니다. depth 토픽이 있다고 가정하지 않습니다. 도킹 상태의 카메라 절전도 먼저 확인합니다.

## 실행 순서

1. 배터리·로봇 bringup·LAN 연결을 확인합니다.
2. 노트북을 고정하고 로봇을 지정된 시작 위치와 방향에 둡니다.
3. `./start.sh doctor --camera`가 통과하는지 확인합니다.
4. 이전 SLAM·AMCL·Nav2 세션이 남아 있으면 종료합니다. 실행 도구는 중복 세션을 거부합니다.
5. 시작 신호에 `./start.sh explore`를 실행합니다. 준비 완료 뒤 자동으로 움직입니다.
6. RViz의 지도와 ID 표시를 관찰합니다. 3개 확인 또는 600초에서 이동을 취소합니다.
7. 종료 로그와 결과 폴더의 `summary.json`을 확인하고 RViz 화면을 제출용으로 캡처합니다. RViz는 결과 검토를 위해 계속 열려 있을 수 있습니다.
8. `./start.sh stop`으로 실행 세션을 정리합니다.

경기 운영에서는 연결·준비 시간도 실제 제한시간에 포함될 수 있습니다. 소프트웨어의 `elapsed_sec`는 센서 준비 후 임무 시작 시점 기준이므로, 심판의 시작 신호와 프로그램 실행 시간을 별도로 측정하세요. **제출 영상의 실제 소요 시간을 소프트웨어 타이머보다 우선**합니다.

## SLAM 연습과 지도 재사용

```bash
./start.sh slam
# 별도 터미널: 현재 지도를 저장
./start.sh save-map /절대/경로/practice-map
# 지도 작성 세션 종료 후
./start.sh stop
./start.sh navigate /절대/경로/practice-map/map.yaml
```

SLAM 모드 자체는 이동 명령을 보내지 않습니다. 연습 중 움직임은 공식 텔레옵 등을 별도 사용합니다. 저장 지도 내비게이션은 RViz에서 2D Pose Estimate를 지정해야 AMCL이 현재 위치를 찾을 수 있습니다. 이후 Nav2 Goal 도구로 목적지를 보냅니다. 과제 본 시연의 자동 탐색은 항상 새 지도에서 `explore`로 시작합니다.

## 주요 튜닝

`config/robot.env`의 값은 실행 시 적용됩니다. 알고리즘 기본값은 `src/tb4_mission/config/mission.yaml`에 있으며, 수정 후 `./start.sh build`를 실행합니다. 매 실행의 최종 SLAM/Nav2 설정은 결과 폴더 `config/`에 남습니다.

| 항목 | 기본/권장 출발점 | 영향 |
|---|---|---|
| `MAX_LINEAR_SPEED` | 0.20 m/s | 이동 속도. 최초 현장 검증 전 급격히 올리지 않음 |
| `MAX_ANGULAR_SPEED` | 0.60 rad/s | 회전 속도. 영상 흔들림/마커 관측 수에도 영향 |
| `ROBOT_RADIUS` | 0.22 m | 로봇과 적재물의 평면 외곽에 맞춤 |
| `INFLATION_RADIUS` | 0.45 m | Nav2가 장애물에서 여유를 두는 영역 |
| `time_limit_sec` | 600 s | 임무 종료 시간 |
| `target_count` | 3 | 확인해야 하는 서로 다른 ID 개수 |
| `confirmations` | 3회 | 서로 다른 시각의 일치 관측 필요 |
| `max_confirmation_distance_m` | 1.8 m | 로봇 중심과 표적 추정 위치가 가까워야 확인. 과제의 2 m 접근 평가를 고려한 여유 |
| `sync_tolerance_sec` | 0.15 s | 영상과 스캔의 최대 시각 차이 |
| `initial_spin` | false | 첫 이동 전 제자리 회전 생략. 목표에 도착한 뒤 관측 회전 수행 |
| `spin_retry_distance` | 0.5 m | 회전에 실패한 위치 주변에서 같은 회전 반복 방지 |
| `no_goal_timeout_sec` | 20 s | 안전한 목표가 없을 때 지도 갱신을 기다리는 시간. 실패 목표 제외 기간이 남으면 그 만료까지 연장 |
| `no_goal_min_map_updates` | 3회 | 목표 없음 판정 전 필요한 새 지도 수신 횟수 |

LiDAR 높이에서 작은 물체가 마커 앞을 가리면 마커의 실제 벽이 아닌 앞 물체에 위치가 잡힐 수 있습니다. 반복 관측과 표면 검사로 일부를 걸러도 구조적으로 모호한 경우는 남습니다. 반드시 벽·박스·가림 상황에서 알려진 실제 거리와 비교하세요.

## 문제가 생겼을 때

| 증상 | 우선 확인 |
|---|---|
| Mac에서 실행 거부 | 실물 실행 도구는 Ubuntu 전용. Mac은 `--dry-run`/테스트용 |
| scan/odom 모두 없음 | 도메인, DDS 설정, IP 대역, 로봇 bringup, 방화벽 |
| 카메라만 없음 | 도킹 절전, OAK 파이프라인, 토픽 이름 |
| `calibration` 또는 해상도 오류 | Image와 CameraInfo가 같은 스트림인지 확인 |
| `timestamp`/TF extrapolation | 로봇과 PC 시간 차이, TF 지연/프레임 이름 |
| `nav2_lifecycle_not_active` | SLAM map/TF가 준비됐는지, Nav2 콘솔 오류 |
| 지도는 나오는데 탐색 시작 안 됨 | `mission/state` readiness와 카메라 heartbeat 확인 |
| Spin `error_code=703`, `Collision Ahead` | 회전 중 footprint 충돌 검사 실패. 아래 설명과 로그 수집 절차 확인 |
| `start_position_blocked:*` | 시작 셀 점유·주변 여유거리·로봇 아래 미관측 범위를 지도에서 확인 |

일반 탐사의 `obstacle_surface_clearance_at_start_cell_m`는 시작 셀 중심에서
가장 가까운 장애물 셀의 사각형 경계까지 거리입니다. 로봇 반경과 비교하며,
실제 센서 실측 거리나 로봇 중심의 정확한 거리와는 다릅니다. 장애물 셀을
둘러싼 원으로 근사할 때 생기던 불필요한 시작 차단을 줄이되, 점유 셀과
실제 로봇 위치의 footprint 교차 검사는 유지합니다. 지도 전용 모드는
별도 거리 변환 기반의 보수적인 여유거리 검사를 사용합니다.

시작이 막히면 먼저 임무를 중지하고 평평한 열린 바닥으로 옮긴 뒤 새로
실행합니다. 초기 확인은 로봇 외곽에서 주변 물체까지 약 0.5 m 이상을
확보하고, LiDAR 높이에서 노트북·가방·케이블이 센서 시야를 막지 않는지
확인합니다. 로봇을 옮긴 뒤 기존 SLAM 세션을 계속 사용하지 않습니다.
물체가 없는데 지도에 장애물이 보이면 센서 장착·TF·자체 반사를 확인하며,
움직이게 하려고 로봇 반경을 임의로 줄이거나 충돌 감시를 끄지 않습니다.
| `no_safe_exploration_goal*` | 현재 지도에서 도달 가능한 목표 없음. 전체 탐색 완료가 아님 |
| `exploration_map_not_updating` | 대기 중 새 지도 수신 부족. SLAM 상태와 map 토픽 확인 |
| 같은 지점을 반복 실패 | 로봇 외곽/여유거리, 지도 장애물, 실물 통로 폭 비교 |
| `cancel_unconfirmed` | 종료 확인 실패. 실제 정지 여부와 통신을 확인하고 물리 정지 장치 사용 |
| 지도 파일 없음 | map 수신 전 종료 또는 저장 권한/디스크 오류. summary/log 확인 |

임무 상태 확인:

```bash
source scripts/common.sh
load_config
source_workspace
ros2 topic echo /mission/state
ros2 topic echo /mission/targets
```

Nav2 Jazzy의 Spin `703`은 `COLLISION_AHEAD`입니다. 회전 중 로봇 외곽이 안전하다고 판정되지 않았다는 뜻이며, 이 코드만으로 실제 장애물인지 costmap/footprint 정보 문제인지 구분할 수는 없습니다. 센서 수신과 Nav2 ACTIVE 상태가 정상이어도 이 검사는 실패할 수 있습니다. [공식 Spin 구현](https://github.com/ros-navigation/navigation2/blob/jazzy/nav2_behaviors/plugins/spin.cpp)과 [오류 코드 정의](https://github.com/ros-navigation/navigation2/blob/jazzy/nav2_msgs/action/Spin.action)를 기준으로 합니다.

기본 탐색은 시작 위치에서 360도 회전을 요구하지 않고 안전한 이동 목표부터 찾습니다. 도착 후 관측 회전이 실패하면 액션 종료를 확인한 뒤 다른 이동 목표를 찾고, 실패한 위치 주변에서는 회전을 반복하지 않습니다. 로봇 아래 LiDAR가 보지 못한 작은 미지 셀은 현재 로봇 반경 안에 셀 전체가 들어가고 알려진 장애물이 없을 때만 임시 탐색 계산에 반영합니다. 원본 SLAM 지도와 Nav2의 충돌 검사는 유지합니다. 로봇 외곽을 줄이거나 충돌 검사를 끄는 방식으로 `703`을 없애지 마세요.

안전한 목표가 없으면 새 지도를 기다린 뒤 구체적 사유를 남깁니다. 실제 이동·관측 없이 `coverage_complete`로 처리하지 않습니다. `state.json`과 `summary.json`의 `exploration_metrics`에는 시작 셀 값, 도달 가능한 셀 수, 경계 수, 목표 후보 수가 저장됩니다. `last_action_error`에는 이후 취소 결과와 별도로 마지막 오류 코드와 메시지가 남습니다.

## 코드 업데이트와 로그 보존

로그는 **`./start.sh explore`를 실행한 장치**에 저장됩니다. 로봇에 SSH 접속해 실행했다면 로봇의 홈 디렉터리, 노트북에서 실행했다면 노트북의 홈 디렉터리입니다. 기본 저장 경로는 `~/tb4-runs/<실행시각>/`입니다. `config/robot.env`에 기존 `RESULTS_DIR` 설정이 있으면 그 경로가 우선하므로, 프로젝트 안을 가리킨다면 `RESULTS_DIR="$HOME/tb4-runs"`로 변경하세요. 기존 `results/`는 지우지 않아도 로그 수집 명령이 검색합니다.

1. 실행 장치에서 이전 세션을 종료하고 코드를 갱신·빌드합니다. 개인 연결 설정은 Git 추적 대상이 아니므로 그대로 유지됩니다. 로컬 소스 수정 때문에 pull이 거부되면 해당 변경을 먼저 보관·합치세요.

```bash
cd /프로젝트/경로
./start.sh stop
git pull --ff-only
./start.sh build
./start.sh explore
```

로봇에 SSH 접속해 화면 없이 실행한다면 마지막 명령을 `./start.sh explore --no-rviz`로 바꿉니다. RViz는 그래픽 화면이 있는 장치에서 사용합니다.

2. 오류가 발생하면 종료 후 로그를 수집합니다. 강제 종료되어 `summary.json`이 없어도 콘솔과 최근 `state.json`을 수집합니다. 실행 중 별도 터미널에서 수집하면 부분 스냅샷으로 표시됩니다.

```bash
./start.sh logs
# 경로를 명시할 수도 있습니다.
./start.sh logs ~/tb4-runs/실행시각 --output ~/tb4-logs/field-test.tar.gz
```

수집 명령은 ROS 없이 Linux/macOS에서 동작하고 로봇을 움직이지 않습니다. 기존 압축 파일을 덮어쓰지 않습니다. 설정 파일은 실행에 사용된 생성 설정만 포함하며 `robot.env`, SSH 키, 원본 과제 PDF는 포함하지 않습니다. 파일 합계가 100 MiB를 초과하면 일부를 조용히 누락하지 않고 실패를 알립니다. 큰 ROS 로그는 별도로 보관하세요.

3. 로봇에서 실행했다면 **개발 컴퓨터 터미널**에서 가져옵니다. 아래 사용자명·주소는 실제 SSH 접속 정보로 바꿉니다.

```bash
mkdir -p robot-logs
scp 'ubuntu@192.168.185.3:~/tb4-logs/*.tar.gz' ./robot-logs/
```

압축 파일에는 `console.log`, `ros_logs/`, `state.json`, 종료 요약, 지도와 표적 CSV, 적용 설정, 실행 당시 코드 커밋이 들어갑니다. 아직 생성되지 않은 파일은 포함되지 않습니다. `collection.json`에서 포함 파일 목록과 부분 수집 여부를 확인할 수 있습니다. 로그에 모든 원시 센서 메시지를 기록하는 rosbag은 포함되지 않습니다.

## 실물 검증 기록 양식

- 로봇 모델 / ROS 버전 / 펌웨어 / 날짜:
- 노트북 OS / DDS / 도메인:
- 영상·CameraInfo·scan 토픽 / 프레임:
- 시작 원점과 축 방향 확인:
- 주행·장애물 회피·정지 성공 여부:
- 마커 ID별 실제 위치 / 추정 위치 / 오차:
- 3개 발견 시간 / 600초 종료 확인:
- 결과 폴더와 영상 경로:

이 기록을 채워야 실제 시연 성능을 설명할 수 있습니다.

### 짧은 목표와 관측 회전

일반 `explore`는 `preferred_goal_distance`(기본 1.0 m) 이상 떨어진 안전한
경계 목표를 먼저 찾습니다. 없을 때는 `min_goal_distance`(0.35 m)까지
허용해 좁은 공간에서도 탐색을 이어갑니다. 거리 기준은 직선거리이며
Nav2 경로 길이와는 다릅니다. 가까운 목표 사용 여부는 로그에 기록합니다.
경계 목표 도착 후에는 시작점 또는 마지막 성공한 관측 회전 위치에서
`observation_move_distance`(0.8 m) 이상 떨어졌을 때 360도 관측합니다.
여러 짧은 이동도 누적 위치 변화로 판단하며, 카메라 관측 전용 목표에서는
이 거리 조건 없이 도착 후 회전합니다. 지도 전용 모드에는 적용하지 않습니다.

일반 탐색의 긴 경계는 약 1 m 격자 구간으로 나누어 여러 관측 후보를
계산합니다. 경계 중앙 근처에만 후보를 제한하지 않습니다. 카메라 관측용
목표에도 같은 거리 우선 기준과 근거리 대체 선택을 적용합니다.
SLAM은 비동기 모드의 최신 스캔 큐 크기 1을 명시하고 TF 조회 대기를
0.5초로 설정합니다. 이는 시간 동기화나 잘못된 TF를 고치는 설정은
아니며, 메시지 누락이 지속되면 통신·시계·센서 TF를 점검해야 합니다.

### 경로 재계획 간격

`PATH_REPLAN_INTERVAL_SEC`의 기본값은 3.0초입니다. `config/robot.env`에
`PATH_REPLAN_INTERVAL_SEC=1.0`을 넣으면 설치된 Nav2 기본 주기로
되돌릴 수 있습니다(허용 범위 0.5~5초). 세션을 종료하고 다시 실행해야
적용됩니다. 이 값은 같은 목적지까지의 전역 경로 재계획에만 적용되며
20 Hz 주행 제어, 탐색 목표 선택, 충돌 감시 주기를 바꾸지 않습니다.
첫 경로는 바로 계산하고, 실패 복구로 트리가 재시작되면 설정 간격보다
빠르게 재계획할 수 있습니다. 갱신 주기를 늘려도 덜컥거림의 원인이
해결된다고 보장할 수 없으며, 새로운 우회 경로를 찾는 반응은 느려질 수 있습니다.
실행 폴더의 `config/navigation-original.xml`, `navigation.xml`, `nav2.yaml`에
원본 트리, 적용 트리와 실제 경로가 보관됩니다. 설치된 Nav2 원본은 수정하지 않습니다.

### 가속도 조정과 속도 기록

최고 속도는 유지하고 출력 속도 보정기의 직선 가속도를 0.25 m/s²,
각가속도를 0.6 rad/s²로 제한합니다. MPPI 내부 예측 모델의 가감속은
설치된 TurtleBot4 기본값(현재 3.0/-3.0 m/s², 3.5 rad/s²)을 유지합니다.
낮은 출력 램프 한도를 MPPI 예측 모델에도 적용하면 후보 속도가 과하게
제한되어 빈 지도에서도 전진 최적화가 정체되는 현상을 재현했습니다. 속도 보정기는 50 Hz로 보간하며
가속도 제한 시 직진·회전 성분을 함께 비례 조정합니다. 직선 감속
0.5 m/s²와 회전 감속 1.0 rad/s² 한도 및 최종 충돌 감시는 유지합니다.
이는 토크/PWM 설정이 아니며, 구동부의 토크를 직접 바꾸지 않습니다.
`explore`와 `navigate` 실행 폴더에 `velocity.csv`가 자동 생성됩니다.
`cmd_vel_nav`, `cmd_vel_smoothed`, `cmd_vel`, `odom`을 기록하며, 수신 시각과
메시지 시각, 전진 속도(m/s), 회전 속도(rad/s)를 포함합니다. 수신 monotonic
시각은 컴퓨터 시계 보정과 독립적으로 단계 간 비교할 때 사용합니다.
센서·충돌 안전 정지는 보정기 뒤에서 적용되므로 급정지가 남을 수 있습니다.

### 제자리 정체와 반복 도착 방지

MPPI의 GoalCritic·PathFollowCritic 전환 거리를 예측 구간
`time_steps × model_dt × 최대 전진 속도`에 맞춥니다(기본 0.56 m).
NavFn 경로 끝점 허용오차는 0.10 m, 일반 주행 도착 허용오차는 0.15 m로
설정합니다. 지도 전용 모드는 도착 허용오차 0.20 m를 유지합니다.
`translation_stall_timeout_sec`(10초) 동안 odom 위치가
`translation_progress_m`(0.08 m) 이상 변하지 않으면 목표를 취소하고
잠시 제외합니다. 이 검사는 관측용 Spin에는 적용하지 않으며,
유효한 odom TF가 없으면 정체로 단정하지 않습니다.
Nav2가 성공을 반환해도 odom 이동량 0.08 m 미만이고 알려진 지도 면적이
0.05 m² 넘게 증가하지 않았으면 해당 목표를 잠시 제외하고 성공 횟수에
포함하지 않습니다. `paths.csv`에 전역 경로 길이·시작점·끝점도 기록하므로
요청 목표(콘솔 로그)와 실제 경로 끝점을 비교할 수 있습니다.
실제 장애물이나 잘못된 지도·TF로 생기는 정체를 우회하는 기능은 아닙니다.

### 방향 전환과 반복 정체 처리

일반 탐사는 경계 크기 대비 예상 이동·회전 시간을 평가하고 최근 실패
지역에 감점을 줍니다. 회전 비용은 후보 방향으로 추정하며, 실제 주행과
안전 검사는 Nav2가 수행합니다. 진행 중인 목표는 더 좋은 후보가 생겼다는
이유만으로 취소하지 않습니다. 관측 전용 목표에도 같은 비용을 적용합니다.
실패 목표는 기본 180초간 제외하고, 같은 반경 0.65 m 지역에서 실패가
3회 누적되면 해당 세션에서 제외합니다. 지도 변경에 따른 자동 해제는
구현하지 않았으므로 지속 제외 지역을 재검토하려면 새 세션이 필요합니다.

새 NavigateToPose 액션의 초기 방향 전환에는 최대 15초의 여유를 줍니다.
현재 목표와 맞는 새 /plan 경로의 앞쪽 약 0.3 m 방향과 로봇 방향의 차이가
0.6 rad 이하가 되면 방향 정렬을 끝내고 이동 감시를 시작합니다. 정렬 뒤
다시 회전하더라도 여유 시간을 재부여하지 않습니다. 유효한 경로가 없으면
방향 전환을 추정하지 않고 기존 이동 감시를 사용합니다. 일반 탐사의 Nav2
자체 이동 판정은 30초로 맞추며, 지도 전용 모드는 12초를 유지합니다.
이후 10초 동안 odom 위치가 8 cm 이상 변하지 않으면 목표를 취소합니다.
한 목표에서 순 위치 이동 30 cm 미만인 정체가 3회 연속되면
`repeated_navigation_stall`로 정지·저장하며 탐색 완료로 표시하지 않습니다.
정상 도착 또는 정체 목표에서도 30 cm 이상 위치 이동이 있으면 연속 정체
횟수를 초기화합니다. 관측용 Spin은 이 이동 감시 대상이 아닙니다.

### 센서 일시 손실 복구

이동 중 지도·scan·TF·카메라 처리·Nav2 준비 상태를 잃으면 `recovering`
상태로 전환하고 기존 액션 취소를 요청합니다. 실제 액션 종료가 확인되고,
모든 준비 조건이 `sensor_recovery_stable_sec`(2초) 연속 정상일 때만 새
목표를 계획합니다. `sensor_recovery_timeout_sec`(10초) 내에 복구되지
않으면 `sensor_recovery_timeout:*`로 부분 지도를 저장하고 종료합니다.
취소 확인이 오지 않으면 재출발하지 않고 정지 미확인 오류로 남깁니다.
복구 대기는 임무 제한 시간을 늘리지 않으며, 중지 요청·Ctrl+C가 우선합니다.
표적 저장소를 초기화하지 않으므로 기존 확정 표적은 유지합니다.

LiDAR의 odom 기준 높이가 미세한 음수가 되면 voxel 하한 0에 걸려 빈
공간 raytrace가 실패할 수 있습니다. voxel 하한과 LiDAR 최소 관측 높이에
-0.10 m의 여유를 주고, z_resolution을 조정해 원래 상단 높이를 유지합니다.
이는 센서 TF를 고치는 기능이 아니며, 큰 높이 오차나 실제 통신 장애는
별도로 점검해야 합니다. 장애물 표시·제거와 충돌 감시는 계속 사용합니다.
