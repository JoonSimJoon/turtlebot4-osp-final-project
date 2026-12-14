# TurtleBot4 파이널 프로젝트

[![Ubuntu 24.04 / ROS 2 Jazzy CI](https://github.com/JoonSimJoon/turtlebot4-osp-final-project/actions/workflows/ci.yml/badge.svg)](https://github.com/JoonSimJoon/turtlebot4-osp-final-project/actions/workflows/ci.yml)

Ubuntu 24.04 / ROS 2 Jazzy 노트북에서 실행하는 **SLAM + Nav2 + 자율 탐색 + ArUco 표적 기록** 프로젝트입니다. 최초 설치와 로봇 연결 설정을 마치면 `./start.sh explore`로 과제 탐색을 시작합니다.

**실제 로봇의 ROS 버전도 Jazzy여야 합니다.** 현재 Mac은 개발·테스트용이며, 실물 주행은 Ubuntu 노트북을 기준으로 합니다. 학교 로봇이 Humble이면 로봇을 임의로 업그레이드하지 말고 배포판에 맞춘 조정이 필요합니다. 실물 주행과 현장 마커 오차는 아직 검증하지 않았습니다.

## 집에서 실물 없이 실행하기

Ubuntu 24.04에서 저장소를 내려받고 최초 1회 `./start.sh setup`, 이후 `./start.sh simulate`를 실행합니다. 092909 지도와 출발 자세, 편집 가능한 장애물·ArUco 배치가 들어 있습니다. `./start.sh simulate --edit ~/tb4-layout.yaml`로 지도 위에서 장애물을 옮길 수 있습니다. 실행 후 `./start.sh analyze --sim-latest`로 지도 정확도, 카메라의 고정 벽 관측, 상자 위치와 4면 확인 결과를 비교합니다. [집 시뮬레이션 가이드와 Codex 프롬프트](docs/HOME_SIMULATION.md)

이 버전은 `sim/home-092909-handoff` 브랜치에 있습니다. 의자 다리 구간을 다시 주행하려면 `./start.sh simulate simulation/recorded/20261214-222018-970574`, 여러 상자 배치를 연속으로 시험하려면 `./start.sh simulate-batch`를 실행합니다.

## 처음 한 번 준비

1. Ubuntu 24.04 노트북에서 공개 저장소를 내려받습니다.

```bash
git clone --branch sim/home-092909-handoff https://github.com/JoonSimJoon/turtlebot4-osp-final-project.git
cd turtlebot4-osp-final-project
```

2. 설치·빌드를 실행합니다. 인터넷과 관리자 비밀번호가 필요합니다.

```bash
./start.sh setup
```

3. `config/robot.env.example`을 `config/robot.env`로 복사해 학교 로봇의 설정과 맞춥니다. 설치 도구가 이미 만들었다면 그 파일을 편집합니다.

```bash
cp -n config/robot.env.example config/robot.env
nano config/robot.env
```

핵심은 `ROS_DOMAIN_ID`, `RMW_IMPLEMENTATION`, 필요 시 `ROS_DISCOVERY_SERVER`입니다. 카메라 토픽이 다르면 `IMAGE_TOPIC`, `CAMERA_INFO_TOPIC`도 수정합니다. 여러 팀의 로봇이 있는 공간에서는 로봇과 같은 도메인인지 확인해야 합니다.

4. 노트북과 로봇 Raspberry Pi의 유선 LAN을 직접 연결합니다. 공식 기본 이미지에서는 로봇 주소가 `192.168.185.3`입니다. Ubuntu **설정 → 네트워크 → 유선 → IPv4 → 수동**에서 노트북 주소를 `192.168.185.2`, 넷마스크를 `255.255.255.0`으로 설정합니다. 직접 연결용 인터페이스의 게이트웨이와 DNS는 비워 두고, 인터넷은 Wi-Fi를 사용합니다. 학교에서 변경한 주소가 있다면 그 설정을 따릅니다.

```bash
ping -c 3 192.168.185.3
./start.sh doctor --camera
```

`ping` 성공만으로 ROS가 연결된 것은 아닙니다. doctor에서 scan, odom, 카메라 영상·보정값, TF 수신이 확인되어야 합니다. 로봇의 센서·드라이버는 기존 onboard bringup이 실행 중이어야 합니다. 도킹 중에는 OAK 카메라가 꺼질 수 있으므로, 시연 전에 로봇을 시작 위치에 놓습니다.

## 저장한 지도로 우수법 시뮬레이션

빌드한 노트북에서 아래 명령을 실행하면 RViz와 가상 TurtleBot이 시작됩니다.

```bash
./start.sh simulate
```

기본 환경은 저장소에 포함된 092909 실물 기록 지도입니다. 다른 실행 폴더나 Nav2 형식의 `map.yaml`도 지정할 수 있습니다. TF 기록이 없는 외부 지도는 `--start X Y YAW`로 출발 자세를 지정합니다(미터, 라디안).

```bash
./start.sh simulate --layout ~/tb4-layout.yaml --preview /tmp/tb4-layout.png
./start.sh simulate --layout ~/tb4-layout.yaml --no-rviz
./start.sh simulate /path/to/map.yaml --start 0 0 0 --no-rviz --duration 120
```

가상 라이다가 원본 지도의 첫 장애물까지 거리를 측정합니다. SLAM Toolbox는 새 지도를 만들고, 기존 우수법 노드는 주행 중에 모서리를 기록합니다. 한 바퀴를 마치면 상자 후보를 분류하고 Nav2가 접근 경로를 실행합니다. RViz에서 파란 선은 이동 궤적, 주황 점은 라이다로 찾은 볼록 모서리, 초록 윤곽은 조사 대상으로 선택한 상자입니다.

속도 명령은 로컬 ROS 도메인의 가상 베이스로 전달됩니다. 충돌 모델은 반경 22 cm의 원이고, 바퀴 미끄러짐이 없는 오도메트리를 사용합니다. 092909 환경은 카메라 보정값을 적용한 합성 ArUco 영상을 기존 검출기에 전달합니다. 기록 지도는 실측 구동 지연·라이다·카메라 설정을 적용합니다. 12월 14일 지도에는 추정한 마커 1·723·817이 들어 있고, 마커 배치 자료가 없는 지도에서는 단색 영상을 제공합니다. 실물 인식률은 현장에서 별도로 측정합니다.

실행 결과는 `~/tb4-sim-runs/<실행시각>/`에 저장됩니다. `sim-result.png`에 새 SLAM 지도, 주행 경로와 상자 추정 위치를 함께 표시합니다. 원본 주행에 TF 기록이 있으면 왼쪽에 원본 지도와 실물·가상 로봇의 동선을 겹쳐 표시합니다. 파란색은 가상 로봇의 우수법 구간, 자주색은 한 바퀴를 마친 이후의 이동입니다. `summary.json`에는 우수법 완주 여부와 상자 조사 결과가 들어 있습니다. `./start.sh analyze <시뮬레이션 결과 폴더>`로 예상 카메라 관측 범위도 확인할 수 있습니다.

실시간 지도 생성은 RViz에서 볼 수 있습니다. `lap-map.yaml`과 `lap-map.pgm`에는 우수법 한 바퀴가 끝났을 때의 SLAM 지도가 따로 저장됩니다. `sim-drive.gif`는 약 5초 간격으로 기록한 실제 SLAM 지도 갱신과 로봇의 위치·방향을 빠르게 재생합니다. 초록색 상자 윤곽은 우수법 한 바퀴가 끝난 시점부터 나타납니다. 지도 갱신 기록이 없는 과거 시뮬레이션은 최종 지도 위에서 동선만 재생합니다.

## 실물에서 우수법과 상자 네 면 조사 실행

기존 설치가 있는 Ubuntu 24.04 / ROS 2 Jazzy 노트북에서 이 브랜치를 받은 뒤 아래 순서로 점검합니다. 첫 설치라면 위의 설치와 로봇 연결 설정부터 진행합니다.

```bash
./start.sh build
./start.sh doctor --camera
./start.sh explore --wall-faces --dry-run
```

`--dry-run`은 실행 명령만 출력합니다. **아래 명령은 센서와 Nav2가 준비되면 로봇이 자동으로 움직입니다.** 실물 주행은 아직 검증하지 않았습니다.

```bash
./start.sh explore --wall-faces
```

- 새 지도로 우수법을 시작합니다. 긴 외벽을 관측하고 한 바퀴를 마치면 SLAM과 라이다로 추정한 상자의 네 면을 조사합니다. ArUco를 먼저 읽어도 나머지 면을 계속 확인합니다.
- 상자 조사를 마치면 카메라 프레임 시점의 자세와 현재 SLAM 지도를 바탕으로 관측이 부족한 벽을 최대 10곳까지 재방문합니다. 벽의 예상 관측과 검출기가 확정한 마커 ID는 별도로 기록됩니다.
- 카메라와 라이다의 동기화 상태를 확인하고 입력이 끊기면 정지 후 복구를 기다립니다. `--no-rviz`를 붙여도 마커 검출은 계속됩니다.
- 이 모드는 기존 직선 우수법처럼 시간이나 마커 개수로 종료하지 않습니다. 상자에 접근할 수 없으면 재시도할 수 있습니다. 종료하려면 별도 터미널에서 `./start.sh stop`을 실행합니다. 저장한 상자 조사를 재개하는 옵션과는 함께 사용할 수 없습니다.

## 시연: 한 번 실행

로봇을 지정된 시작 위치·방향에 놓고, 시작 신호에 실행합니다.

```bash
./start.sh explore
```

이 명령은 새 결과 폴더를 만들고 SLAM, Nav2, 표적 검출, 탐색 노드와 RViz를 띄웁니다. 센서·TF·카메라·Nav2 준비가 확인되면 자율 탐색을 시작합니다. 시작할 때 위치를 기준으로 좌표를 고정하므로 **실행 후 로봇을 들어 옮기면 안 됩니다.** 임무 시작 시 저장된 표적 관측은 초기화됩니다.

- 먼저 이동 가능한 목표를 찾아 출발하고, 미지 영역 경계와 아직 카메라로 살펴보지 않은 빈 공간을 방문합니다. 관측 지점에서는 주변을 둘러봅니다.
- Nav2가 경로를 계획하고 장애물을 회피합니다.
- 카메라에서 ArUco ID를 읽고 LiDAR 표면과 결합해 위치를 추정합니다.
- 기본 1.8 m 이내에서 여러 관측이 일치한 표적을 RViz에 ID와 함께 표시합니다.
- 3개 표적을 확인하거나 임무 시간 600초가 지나면 이동을 취소하고 결과를 저장합니다. 더 탐색할 곳이 없거나 필수 센서가 끊긴 경우에는 종료 사유를 기록합니다.

중간 정지가 필요하면 다른 터미널에서 실행하거나 원래 터미널에서 `Ctrl+C`를 누릅니다.

```bash
./start.sh stop
```

소프트웨어 정지는 통신을 이용합니다. 현장에서 즉시 멈춰야 할 때는 로봇의 물리 정지 장치를 사용합니다.

## 지도만 만들기 / 저장한 지도로 주행

지도 생성만 빠르게 연습하려면 다음 명령을 실행합니다. SLAM과 Nav2가 함께
실행되고, RViz에서 목표를 클릭하지 않아도 미탐색 공간을 자동으로 찾아갑니다.

```bash
./start_mapping.sh
# 화면 없이 실행: ./start_mapping.sh --no-rviz
# 명령만 확인: ./start_mapping.sh --dry-run
```

지도 전용 모드는 360도 LiDAR를 이용하므로 시작 및 목표 도착 때의 제자리
회전을 생략하고, 벽에 가리지 않은 미탐색 면적의 추정치를 예상 이동 시간으로
나누어 다음 관측 지점을 고릅니다. 장애물을 우회하는 격자 경로 길이와 현재
방향을 반영하며, 2.5 m 같은 근거리 제한 없이 연결된 빈 공간을 탐색합니다.
지도 전체 계산은 별도 스레드에서 실행해 센서 감시와 중지 처리를 유지합니다.
주행 중 목표 경계가 이미 관측되면 기존 Nav2 목표가 종료된 뒤 다시 계획합니다.

목표 실패는 12초 동안 피하고 반복 실패 지점은 해당 세션에서 제외합니다.
도달 가능한 경계가 소진되거나 안전한 관측 지점을 찾지 못하면 사유와 지도를
저장합니다. 후자는 전체 지도 완성을 의미하지 않습니다. 중지할 때도
`./start.sh stop`으로 목표 취소와 `~/tb4-runs/<실행시각>/map.pgm`, `map.yaml`
저장을 요청할 수 있습니다. 속도 상한과 충돌 감시는 기존 `config/robot.env`
설정을 사용합니다. 시간 동기화와 로봇 연결을 마친 뒤 실행하세요.

이 모드는 카메라와 마커 검출을 사용하지 않으며 600초 제한도 적용하지
않습니다. 과제 시연은 마커 검출과 시간 제한이 있는 `./start.sh explore`를
사용합니다. 지도 작성 시간은 현장 구조와 센서 상태에 따라 달라집니다.

수동 지도 작성과 저장 지도 주행은 다음 명령을 사용합니다.

```bash
./start.sh slam
./start.sh navigate /절대/경로/map.yaml
```

`slam`은 지도 작성용 실행이며 자동 탐색을 시작하지 않습니다. 연습 시 별도 공식 텔레옵을 사용할 수 있습니다. `navigate`는 저장 지도를 불러와 AMCL과 Nav2를 실행합니다. RViz에서 **2D Pose Estimate**로 현재 위치와 방향을 지정한 뒤 **Nav2 Goal**로 목적지를 선택합니다. 실시간 SLAM과 저장 지도 위치추정은 서로 다른 모드입니다.

과제 시연에는 수동 텔레옵 대신 `explore`를 사용합니다. `./start.sh`만 실행하면 메뉴가 표시됩니다.

## 결과물과 동작 원리

실행 결과는 **명령을 실행한 장치의 `~/tb4-runs/`** 아래 실행별 폴더에 모입니다. 코드 폴더 밖에 저장하므로 코드를 다시 내려받아도 기록이 남습니다. 기존 `config/robot.env`에 `RESULTS_DIR`을 지정했다면 그 경로를 사용합니다. 탐색 종료 후 `map.pgm`, `map.yaml`, `targets.csv`, `summary.json`을 확인합니다. 저장된 `targets.csv`의 x, y는 미터 단위 map 좌표입니다. 0개인 경우에도 열 이름이 있는 CSV를 만듭니다.

문제가 생기면 실행했던 장치에서 다음 명령으로 콘솔·ROS 로그, 적용 설정, 지도, 액션 오류, 코드 커밋 정보를 한 파일로 모읍니다. ROS를 다시 실행할 필요는 없습니다.

```bash
./start.sh logs
# 특정 실행을 수집하려면:
./start.sh logs ~/tb4-runs/실행시각
```

압축 파일은 `~/tb4-logs/`에 생성됩니다. 실행 중에도 수집할 수 있지만 그 시점까지의 부분 기록입니다. `robot.env`는 포함하지 않습니다. 지도와 로그는 실행 환경 정보를 담으므로 공개 Git에 올리지 말고 분석할 때만 전달하세요. 로봇에서 실행한 로그를 개발 컴퓨터로 가져오는 방법과 오류 `703` 대응은 [운영 가이드](docs/OPERATIONS.md#코드-업데이트와-로그-보존)에 있습니다.

```mermaid
flowchart LR
  L[LiDAR /scan] --> S[SLAM Toolbox]
  O[Odometry + TF] --> S
  S --> M[OccupancyGrid /map]
  M --> E[Frontier 탐색]
  E --> N[Nav2 NavigateToPose / Spin]
  N --> B[TurtleBot4 구동부]
  C[OAK RGB + CameraInfo] --> A[ArUco ID / 방향]
  L --> P[LiDAR 표면 + 카메라 방향 교차]
  A --> P
  O --> P
  P --> T[반복 관측 확인 + map 변환]
  T --> R[RViz ID / targets.csv]
  T --> E
  M --> F[map.pgm / map.yaml]
```

- **SLAM**: 레이저 스캔과 바퀴 위치 추정으로 이동하면서 지도를 만듭니다. 루프 폐쇄가 일어나면 지도상의 위치가 보정됩니다.
- **Navigation**: Nav2가 목적지까지의 경로와 순간 주행 명령을 계산합니다. 공식 TurtleBot4 Jazzy의 collision monitor와 stamped velocity 구성을 유지합니다.
- **Exploration**: 알려진 빈 공간과 미지 공간의 경계를 후보로 찾고, 로봇이 도달 가능한 안전한 지점에 목적지를 보냅니다. 실패한 목적지는 일정 시간 피합니다.
- **Marker**: `DICT_ARUCO_ORIGINAL` 전체 ID를 대상으로 검출합니다. 표적 크기를 가정하지 않고 보정된 영상의 광선과 LiDAR가 감지한 수직 지지면을 교차시킵니다. 시야 뒤쪽이나 가려진 표면은 잘못 연결할 수 있으므로 기하 검사와 반복 관측으로 걸러 냅니다.
- **좌표**: 관측을 odom 좌표에 보관한 뒤 최신 map 변환으로 다시 표시합니다. 이는 공통 map→odom 보정에 대응하며, 과거 전체 SLAM 포즈 그래프의 비선형 보정을 표적마다 다시 최적화하는 방식은 아닙니다.

상세 실행·튜닝·현장 점검은 [운영 가이드](docs/OPERATIONS.md), 코드별 설명은 [구현 설명](docs/IMPLEMENTATION.md), 실제 수행한 검증과 미검증 범위는 [검증 기록](docs/VERIFICATION.md), 자동 빌드·테스트 구성은 [CI 설명](docs/CI.md)에 있습니다.

## 공식 자료

- [TurtleBot4 Jazzy/Ubuntu 설정](https://turtlebot.github.io/turtlebot4-user-manual/setup/basic.html)
- [Ethernet 기본 주소와 카메라 절전](https://turtlebot.github.io/turtlebot4-user-manual/troubleshooting/faq.html)
- [Simple Discovery](https://turtlebot.github.io/turtlebot4-user-manual/setup/simple_discovery.html), [Discovery Server](https://turtlebot.github.io/turtlebot4-user-manual/setup/discovery_server.html)
- [TurtleBot4 SLAM 및 Navigation](https://turtlebot.github.io/turtlebot4-user-manual/tutorials/navigation.html)
- [Jazzy 공식 Nav2 설정](https://github.com/turtlebot/turtlebot4/blob/jazzy/turtlebot4_navigation/config/nav2.yaml)
- [OAK RGB 기본 설정](https://github.com/turtlebot/turtlebot4_robot/blob/jazzy/turtlebot4_bringup/config/oakd_pro.yaml)

공개 저장소에는 과제 원문 PDF, 개인 로봇 연결 설정, 실행 결과 및 로컬 개발 기록을 포함하지 않습니다. 보고서에는 알고리즘과 실제 시연 결과를 구분해서 작성하세요. 테스트 결과를 실물 시연 결과로 대체하지 않습니다.

코드는 [Apache License 2.0](LICENSE)로 공개합니다.
