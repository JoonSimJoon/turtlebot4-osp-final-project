# 092909 집 시뮬레이션

Ubuntu 24.04와 ROS 2 Jazzy를 기준으로 한다. 로봇 LAN, SSH, 카메라, 이전 노트북의 홈 디렉터리는 필요하지 않다. 시뮬레이터는 로컬 ROS 도메인에서 가상 라이다·오도메트리·카메라만 미션에 제공한다. SLAM은 매번 빈 지도에서 시작한다.

## Mac에서 Lima로 실행

이 프로젝트가 Mac의 홈 폴더에 있고 Lima에 Ubuntu 24.04 + ROS 2 Jazzy 환경인 `tb4-jazzy`가 준비돼 있다면 Mac 터미널에서 다음 명령을 실행한다.

```bash
./start.sh simulate --fast --box-planner diagonal
./start.sh analyze --sim-latest --no-replay
open ~/tb4-sim-runs
```

- `limactl list`로 VM 이름과 상태를 확인한다. VM이 정지 상태면 자동으로 기동한다. 다른 기존 VM은 `TB4_LIMA_INSTANCE=이름 ./start.sh simulate --fast`로 선택한다. 이 명령은 새 VM을 만들지 않는다.
- 기본 홈 공유로 프로젝트가 VM에서 읽혀야 한다. 게스트에 `rsync`가 필요하다. Jazzy가 없는 Ubuntu 24.04 VM에서는 `./start.sh setup`으로 게스트 설치를 진행한다. 이미 Jazzy가 설치된 VM에서 `setup`과 `build`는 임시 작업 공간에서 빌드를 확인한다.
- 매번 현재 소스로 별도 빌드하고, 시뮬레이션 종료 후 결과를 Mac의 `~/tb4-sim-runs/<실행시각>/`로 복사한다. 로그의 `/tmp/tb4-sim.*`은 복사 성공 후 정리되는 게스트 임시 경로다. `--output-root`로 Mac의 다른 저장 폴더를 선택하면 분석할 때 해당 실행 폴더를 직접 지정한다.
- Mac 실행은 화면 없이 진행한다. `--layout`과 `--preview`를 쓸 수 있고, RViz와 대화형 `--edit`는 그래픽 환경이 있는 Ubuntu에서 사용한다. 실물 주행 명령은 VM으로 전달하지 않는다.
- 종료 후에도 VM은 켜져 있다. 다른 작업이 없으면 `limactl stop tb4-jazzy`로 끌 수 있다.

Mac에서 `analyze`와 `score`는 프로젝트의 `.venv`가 있으면 그 Python을 사용한다. 새로 받은 저장소에서 로컬 분석 패키지가 필요하면 Python 3.11로 한 번 준비한다.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install numpy scipy matplotlib pyyaml pillow opencv-contrib-python-headless
```

## Ubuntu 설치와 실행

```bash
git clone https://github.com/JoonSimJoon/turtlebot4-osp-final-project.git
cd turtlebot4-osp-final-project
./start.sh setup
./start.sh simulate
```

기본값은 저장소의 092909 환경과 RViz이다. 화면 없이 전체 미션을 돌리려면 `./start.sh simulate --no-rviz`를 사용한다. `--duration 60`은 시작 준비를 포함해 60초 뒤 종료를 요청하는 짧은 점검용이다. 시뮬레이터를 실행한 터미널에서 Ctrl+C로 중단할 수 있다. 코드 변경 후에는 `./start.sh build`를 실행한다.

## 영상 없는 반복 실험

`./start.sh simulate --path-only --no-rviz`는 새로 빌드한 092909 시뮬레이션에서 카메라 보정과 TF를 사용한다. 이미지 생성과 ArUco 판독을 끄고 첫 벽과 평행한 두 구간에서 측면 회전을 우선한다. 최소 회전각은 85°이며 1차 실험은 `--survey-min-deg 45`를 추가해 재현한다. 점검용 그림은 `./start.sh analyze --sim-latest --no-replay`로 만들고, 실제 ID 확정은 별도 영상 모드에서 검증한다.

`./start.sh score --history`로 이전 14회 동선을 다시 채점한다. `./start.sh score 실행폴더`는 같은 방식으로 새 주행을 비교하고, `--native`를 붙이면 보간 대신 경로 전용 실행에서 기록한 센서 시각의 자세로 계산한다. [평가 목표 및 전후 결과](../simulation/092909/comparison/exposure/README.md)와 [검증 비용·측정 방법](../simulation/092909/comparison/exposure/VERIFICATION.md)을 함께 확인한다.

## ROS 배속 실행

```bash
./start.sh build
./start.sh simulate --fast
./start.sh simulate --fast --layout simulation/092909/layout-moved.yaml
./start.sh analyze --sim-latest --no-replay
```

092909의 `--fast`는 영상과 RViz를 끄고 우수법에서 최대 8배, 상자 조사에서 최대 4배를 목표로 한다. 기동은 실시간으로 진행한다. 고정 배율을 시험하려면 `./start.sh simulate --path-only --no-rviz --speed 5`, 최종 확인에는 `./start.sh simulate --path-only --no-rviz --speed 1`을 쓴다. 두 배속 옵션은 하나만 선택한다. `--speed 1`과 옵션 생략은 기존 실시간 실행을 유지한다.

`--duration 680`은 기동을 포함한 시뮬레이션 시간 제한이다. 제한 도달 시 `operator_stop`으로 중단되므로 완주 판정은 종료 사유와 `wall_lap_complete`를 함께 확인한다. 배속 실행은 제어 응답이 12초 동안 끊기거나 임무가 60초 안에 시작되지 않으면 실제 시간 기준으로 중단한다.

결과 폴더의 `timing.json`에는 임무 시계의 초(`mission_sim_sec`), 실제 임무 대기 시간(`mission_wall_sec`), 두 값의 비율(`real_time_factor`), 기동과 그림 생성을 포함한 시간(`launch_wall_sec`)을 기록한다. 배속 기록의 기존 `unix_sec` 열에는 ROS 시각이 들어간다. 콘솔 시각을 바꾸려면 `clock.csv`가 필요하므로 로그와 함께 보관한다.

[두 배치의 소요 시간·동선·정확도 비교](../simulation/092909/comparison/speed/README.md)에서 배속별 차이를 확인한다. 빠른 실험에서 바뀐 경로는 1배속으로 다시 검증한다.

## 상자 대각선 관측 순서 비교

`./start.sh simulate --fast --box-planner diagonal --duration 680`은 우수법 이후 상자별 대각선 쌍과 방문 순서를 함께 고른다. `--layout simulation/092909/layout-legs.yaml`을 추가하면 작은 장애물 네 개를 상자 가까이 둔다. 기본값은 `greedy`다. 두 방식은 경로 전용 모드에서 비교한다. [세 배치의 동선과 시간, 마커 노출 결과](../simulation/092909/comparison/diagonal/README.md)를 참고한다.

### 마커가 보이는 경로와 짧은 경로 비교

`--box-planner marker`는 추정한 각 면에 가상 마커를 놓고 관측 가능성을 이동·회전·정차 시간과 함께 비교한다. `--box-planner marker-paired`는 가까운 후보까지 남기는 두 번째 실험이다. 우수법과 상자 검출 조건은 유지한다. 영상은 사용하지 않는다. [네 배치의 ROS 주행 결과와 동일 지도 비교](../simulation/092909/comparison/marker-cost/README.md)를 참고한다.

```bash
./start.sh simulate --fast --box-planner marker --duration 680
./start.sh analyze --sim-latest --no-replay
```

## 벽과 다리를 고정하는 상자 위치 시험

[상자만 옮긴 14회 주행 결과와 재생 방법](../simulation/092909/comparison/box-only/README.md)에서 지정 배치 4개와 무작위 배치 10개를 비교한다. `layout-moved.yaml`은 다리도 바뀌는 예전 실험이므로 이 비교에서 제외한다. 아래 명령은 기존 다리를 유지하며 상자 두 개를 새 자리로 옮긴다.

```bash
.venv/bin/python scripts/box_only.py close far --run results/092909/box-only-repeat
```

`--box-planner marker-look`은 대각선 경로 중 한 지점에 멈춰 추정 상자 중심을 바라보는 실험이다. 추가 관측으로 필수 면 확인을 대체하지 않는다. [동일한 14개 배치의 전후 비교와 동선 재생 방법](../simulation/092909/comparison/marker-look/README.md)에서 예상 노출, 임무 시간과 중단 사례를 확인할 수 있다.

```bash
.venv/bin/python scripts/box_only.py posts close --box-planner marker-look --run results/092909/marker-look-repeat
```

### 출발 위치 변경

`--start X Y YAW`는 원본 지도 좌표계의 출발 자세를 m, m, rad 단위로 지정한다. 아래 예는 상자와 다리 배치를 유지하고 남쪽에서 동쪽을 향해 출발한다. [출발 위치별 비교 지도와 로그](../simulation/092909/comparison/start-position/README.md)에서 기존 원점과 세 출발 위치의 결과를 확인할 수 있다.

```bash
.venv/bin/python scripts/box_only.py shift random03 --start -1 -3 0 --box-planner slam-tour --box-evidence --box-wall-fallback --run results/092909/south-new
```

[출발 장애물 8조건 실험](../simulation/092909/comparison/start-obstacles/README.md)은 같은 배치에서 외벽·상자·책상 다리가 정면 약 30 cm에 있을 때와 방향을 바꾼 경우를 비교한다. 출발점 반경 1 m를 벗어나는 시간과 외곽 완주 여부를 따로 기록한다.

[외벽 진입 수정 전후 비교](../simulation/092909/comparison/perimeter-entry/README.md)에는 같은 8조건의 우수법·SLAM·상자 조사 결과와 전환 지점 재시험이 있다. 경로 전용 `--box-planner slam-tour`는 긴 라이다 실측선과 SLAM 외곽을 확인한 뒤 복귀점을 정한다. `--compact-survey`를 추가하면 벽 관측 시간을 줄인다. 세 가지 추가 실험에서 관측률이 낮아 기본값은 꺼져 있다.

### 긴 외벽과 상자 네 면 관측 우선

`--wall-faces`는 영상 없는 `slam-tour`에서 SLAM으로 긴 벽 방향을 판단하고 라이다로 잰 측면 거리와 돌출물에 맞춰 관측 간격과 회전각을 정한다. `--compact-survey`와 함께 사용할 수 없다. 한 번의 시뮬레이션은 아래와 같이 실행한다.

```bash
./start.sh simulate --fast --duration 1800 --box-planner slam-tour --box-evidence --box-wall-fallback --wall-faces
```

상자 조사가 완료되면 주행 중의 TF 자세와 현재 SLAM 지도에서 관측이 부족한 긴 벽 구간을 찾는다. 관측 가능한 구간 수와 충돌 여유를 둔 격자 경로 거리를 비교해 최대 10곳으로 이동을 시도한다. 관측 가능성이 있는 곳이 남지 않으면 일찍 종료한다. [재방문 전후 지도와 8조건 측정표](../simulation/092909/comparison/wall-revisit/README.md)와 [시점별 재생](../simulation/092909/comparison/wall-revisit/viewer.html)에서 상자 조사 종료 이후 새로 본 위치를 확인할 수 있다.

[재방문 도입 전 고정 배치 random03의 출발 조건별 경로와 재현 명령](../simulation/092909/comparison/wall-faces/README.md)에서 첫 600초, 종료 시점, 긴 벽 방향 재선택 실험을 구분해 비교한다. 마커 노출은 카메라 기하로 추정하고 네 면 확인은 상자별 주행 로그로 집계한다.

### 우수법 완료 후 SLAM 경로 비용으로 순서 선택

`--box-planner slam-tour`는 추정 상자마다 네 면을 덮는 후보를 만들고, 장애물을 피해 이동할 때의 방향 전환, 가감속, 정차, 마커가 화각을 벗어날 가능성을 비교한다. 선택한 관측 위치는 출발 직전에 현재 지도와 라이다로 다시 검사한다. 기본 주행 설정은 유지되며 이 모드는 영상 없는 092909 실험용이다.

```bash
./start.sh simulate --fast --duration 680 --box-planner slam-tour --box-evidence --box-wall-fallback
./start.sh analyze --sim-latest --no-replay
```

[14개 배치의 A·C·D 비교](../simulation/092909/comparison/slam-tour/README.md)에서 시뮬레이션 실행과 재채점 명령을 확인할 수 있다.

### 상자와 작은 장애물 구분

`--box-evidence`는 SLAM에서 인접한 두 변을 따라 점유점이 이어지는 길이와 라이다 모서리 관측 횟수를 검사한다. 서로 떨어진 두 모서리가 각각 반복 관측되면 가상 다리 경계와 겹쳐도 조사 후보로 유지한다. 실제 점유 셀과 충돌 검사는 유지한다. `--box-wall-fallback`은 이 강한 근거를 갖춘 후보가 우수법 주행 표본에 대응하지 않을 때 SLAM의 긴 벽까지 거리로 조사 여부를 다시 판단한다. 두 옵션은 092909 경로 전용 시뮬레이션에서 사용한다.

[14개 배치 비교와 별도 보완 실험](../simulation/092909/comparison/box-evidence/README.md)에서는 경로 계획기를 `marker-look`으로 고정했다. 아래 두 명령은 서로 다른 폴더에 저장한다.

```bash
.venv/bin/python scripts/box_only.py far random02 --box-planner marker-look --box-evidence --run results/092909/evidence-repeat
.venv/bin/python scripts/box_only.py random08 --box-planner marker-look --box-evidence --box-wall-fallback --run results/092909/fallback-repeat
```

## 장애물 배치 바꾸기

Mac에서도 `--box1 X Y`와 `--box2 X Y`로 기준점 좌표를 미터 단위로 설정할 수 있다. 두 옵션은 독립적이며 기본 배치나 `--layout`에 덮어쓴다. 지정한 상자와 부착 마커만 움직이고 다른 물체, 벽, 출발 자세는 유지한다. 원본 파일은 유지하며 적용한 배치는 실행 폴더의 `world/layout.yaml`에 저장한다. 다음 예는 [상자 교환 배치](../simulation/092909/layout-swap.yaml)와 같다.

```bash
./start.sh simulate --box1 -1.95161 6.93465 --box2 -4.80161 1.98465 --preview /tmp/swap.png
./start.sh simulate --fast --box-planner marker --box1 -1.95161 6.93465 --box2 -4.80161 1.98465 --duration 680
```


지도 창에서 바로 옮기려면 다음 두 명령을 사용한다. 첫 실행은 기본 배치를 열고, 다음부터는 저장한 YAML을 연다.

```bash
./start.sh simulate --edit ~/tb4-layout.yaml
./start.sh simulate --layout ~/tb4-layout.yaml
```

지도에서 물체를 클릭하고 목적 위치를 클릭한다. `[`와 `]`는 15° 회전, `Esc`는 선택 해제, `U`는 되돌리기, `S`는 YAML 저장이다. 벽과 겹치는 배치는 적용되지 않는다. 도구 모음의 확대/이동을 끄면 다시 물체를 선택할 수 있다. YAML 저장 시 편집기는 주석을 제외한 배치 데이터를 기록한다.

[기본 배치 지도](../simulation/092909/layout-preview.png)에서 번호를 찾는다. P01은 `post-01`이다. 원본 5cm 격자의 상자 2개와 다리·작은 점유 흔적 92묶음을 움직일 수 있다. 라이다만으로 각 반사점의 물체 종류는 확정할 수 없어 작은 묶음에는 위치 식별용 번호를 붙였다. 긴 구조물, 붙박이 돌출부, 방 경계와 외부 미지 공간은 고정층에 둔다.

```bash
cp simulation/092909/layout.yaml ~/tb4-layout.yaml
# ~/tb4-layout.yaml에서 box-1의 x, y, yaw_deg 등을 편집
./start.sh simulate --layout ~/tb4-layout.yaml --preview /tmp/tb4-layout.png
./start.sh simulate --layout ~/tb4-layout.yaml
```

- `objects`의 `x, y`는 세계 좌표(m), `yaw_deg`는 원래 모양에서 반시계 회전(도)이다. 예를 들어 `box-1`의 좌표를 `x: -3.0, y: 0.5, yaw_deg: 90`으로 바꿀 수 있다. 배치는 격자에 맞춰진다.
- `label`은 [물체 마스크](../simulation/092909/objects.png)의 원래 모양을 고른다. 새 이름으로 같은 label을 재사용해 복제할 수 있다. 제거하려면 해당 항목과 거기에 부착한 마커를 함께 지운다. 고정 벽·미지 공간·다른 물체와 겹치거나 출발 위치가 막히면 실행 전에 오류가 난다.
- `markers`에서 `object`를 지정하면 `x, y, normal_deg`가 물체의 로컬 좌표가 된다. 물체를 옮기거나 회전하면 종이도 따라간다. 고정 벽 마커는 세계 좌표를 쓴다. `normal_deg`은 인쇄면이 바라보는 방향, `height`는 중심 높이, `size`는 흰 여백을 제외한 정사각형 한 변(m)이다. 마커는 지지면의 통로 쪽 표면에 둔다.
- `start`와 실행 옵션 `--start X Y YAW`의 각도만 라디안이다. 예전 실행 폴더는 `./start.sh simulate /path/to/run`, 예전의 최근 완주 지도 자동 선택은 `./start.sh simulate --latest`로 실행한다.

## 결과 확인

```bash
./start.sh analyze --sim-latest
# 특정 실행을 다시 분석할 때
./start.sh analyze ~/tb4-sim-runs/실행번호
```

| 우선순위 | 확인할 결과 | 해석 |
|---|---|---|
| 1. 우수법과 지도 정확도 | `lap-map.yaml`, `sim-result.png`, `sim-evaluation.json`의 `lap-map`, `wall_lap_complete` | 원본에서 알려진 셀 중 SLAM도 분류한 비율과 점유 셀 IoU를 확인한다. 실제 출발 직후의 동시 자세 한 쌍으로 두 좌표계를 맞춰 이후 오차를 보존한다. |
| 2. 모든 고정 벽면의 카메라 관측 | `sim-fixed-wall-fov.png`, `fixed_wall_fov_patches`, `marker_events.csv`, `targets.csv` | 초록은 거리·입사각·화각 조건을 충족한 면, 주황은 일부만 충족한 면, 검정은 시야 광선이 닿지 않은 면이다. 실제로 영상에서 읽은 ID 및 확정 좌표와 함께 본다. |
| 3. 장애물 위치 추정 | `sim-evaluation.json`의 `boxes`, `unmatched_estimates_world_xy` | 두 상자 모양(label 1·2)의 현재 정답 배치와 추정 중심을 일대일 대응한다. 대응 한도는 0.75m이다. 누락은 null, 추가 후보는 별도로 기록한다. |
| 4. 추정한 상자 4면 확인 | `boxes.<이름>.faces`, `viewed_faces`, `summary.json`의 `right_wall.box_inspections` | 시뮬레이션에서는 마커를 일찍 읽더라도 네 면의 관측을 계속한다. 목표 지점 도착과 각 면이 실제 카메라 프레임에서 기하 조건을 충족한 결과를 구분한다. |

고정 벽 평가의 분모는 원본 고정층에서 로봇 반경 22cm로 출발점과 연결된 바닥에 인접한 25cm 벽 패치다. 가림은 해당 실행의 장애물 배치를 사용한다. 약 2Hz로 저장한 실제 시뮬레이터 자세 중 카메라 프레임 기록이 가까운 시점만 평가하므로 매우 짧은 관측은 빠질 수 있다. 결과는 전체 관측을 검증하는 기준이며, 우수법 한 바퀴만으로 100%가 보장되지는 않는다. `sim-drive.gif`는 주행하면서 SLAM 지도가 만들어진 순서를 보여준다. `world/`는 해당 실행에서 사용한 정답 지도·배치 사본이다.

### 기본 배치에서 측정한 기준값

코드 `0d8f5c1`로 실행한 `20261212-164924-008195`의 결과다. 로봇은 315.9초 동안 47.28m를 주행해 우수법 한 바퀴를 마쳤고, 상자 조사까지 571.8초에 완료했다. 비교할 때는 같은 배치에서 먼저 실행한 뒤 장애물을 옮긴다. [실물·시뮬 경로와 생성 지도](../simulation/092909/baseline/sim-result.png) · [고정 벽면의 예상 카메라 관측](../simulation/092909/baseline/sim-fixed-wall-fov.png) · [평가 원본 JSON](../simulation/092909/baseline/sim-evaluation.json)

| 항목 | 이번 실행에서 확인한 값 |
|---|---|
| 우수법 직후 SLAM | 원본의 알려진 셀 중 89.4%를 분류했다. 점유 셀끼리 정확히 겹치는 정도인 IoU는 0.241이었다. |
| 카메라 벽면 관측 | 535개 중 관측 조건 충족 70개(13.1%), 부분 관측 246개, 미관측 219개였다. 시험용 ID 817·42·43은 모두 영상에서 검출해 지도에 기록했다. |
| 상자 추정 | 배치한 2개에 대응하는 중심 오차는 3.9cm와 7.2cm였다. 세계 좌표 (-4.75m, 5.56m)에 추가 후보 1개가 생겼다. |
| 4면 확인 | 두 상자 각각 4/4면에서 관측 조건을 충족했다. 추가 후보에도 촬영 경로를 만들어 시간이 소요됐다. |

### 기본·변경 배치 비교

[미관측 벽과 두 배치의 개선 전후 실측 결과](../simulation/092909/comparison/README.md)에서 우수법 한 바퀴, 세 번째 ID 확정, 상자 조사 종료 시각을 확인한다. 같은 변경 배치는 `./start.sh simulate --no-rviz --layout simulation/092909/layout-moved.yaml`로 실행한다. `./start.sh analyze <실행_디렉터리>`는 고정 벽면의 상태와 촬영 방향을 겹친 `sim-wall-headings.png`, 미관측 벽의 세계 좌표·법선·제한 조건을 담은 `sim-unseen-wall-reasons.csv`도 기록한다.

## 데이터와 코드

- 092909의 원본은 2026-12-12 실물 주행 `20261212-092909-019668`에서 저장한 [map.yaml](../simulation/092909/map.yaml)과 [map.pgm](../simulation/092909/map.pgm)이다. 원본 PGM SHA-256은 `65a9ec12de5fa644202d0ff9fd0f2ad1f07983ec2904ad0ce729c8e9627b8a7f`다. 기본 배치에서 합성한 점유 셀은 원본과 일치한다.
- 실물 로그에서는 우수법으로 47.2m를 주행해 312.9초 만에 한 바퀴를 마쳤고 상자 후보 2개를 대기열에 넣었다. 이후 카메라·라이다 수신 복구 제한시간에 도달해 상자 촬영 전에 종료됐다. 당시 기록된 마커 5개의 추정 좌표, 상자 꼭짓점, 종료 사유는 [실물 주행 요약](../simulation/092909/reference-run.json)에서 확인한다.
- `reference-path.csv`는 실물 우수법 시작부터 한 바퀴 완료까지의 map→base 자세다. 실물 기준 경로는 바꾼 배치에서도 비교용으로만 표시한다. `camera.json`은 당시 유효한 보정 기록이다. 집 시뮬레이션은 그 초점거리·주점을 640×480으로 축소한 정류 카메라와 이상적인 오도메트리를 사용한다. 기본 마커 817·42·43의 위치와 크기는 시뮬레이션 시험용이다. 실물 인식 거리, 조명, 렌즈 왜곡, 모션 블러를 재현한 값은 아니다.
- [시뮬레이터](../scripts/simulate.py), [배치 합성](../scripts/sim_scene.py), [카메라 렌더링](../scripts/sim_camera.py), [오프라인 평가](../scripts/sim_evaluation.py)
- [우수법과 복구](../src/tb4_mission/tb4_mission/straight_wall.py), [라이다 벽 추정](../src/tb4_mission/tb4_mission/right_wall.py), [의자 다리 곡선](../src/tb4_mission/tb4_mission/leg_curve.py), [카메라 관측 판정](../src/tb4_mission/tb4_mission/visual_coverage.py), [상자 추정·4면 조사](../src/tb4_mission/tb4_mission/box_inspection.py), [마커 검출](../src/tb4_mission/tb4_mission/marker_detector.py)

## 다른 컴퓨터에서 Codex에 붙여넣을 프롬프트

> 이 저장소의 docs/HOME_SIMULATION.md를 읽고 Ubuntu 24.04 / ROS 2 Jazzy에서 실물 로봇 없이 092909 시뮬레이션으로 작업해 줘. 먼저 기본 배치로 한 번 완주하고 분석 결과를 기준선으로 저장해. 이어서 고정 벽과 출발 자세는 보존하고 YAML에서 상자와 의자 다리 위치를 바꿔 같은 미션을 다시 실행해. 우선순위는 ① 처음 보는 공간에서 우수법 완주와 SLAM 지도 정확도 ② 카메라의 화각·거리·가림을 고려한 모든 고정 벽면 관측과 실제 ArUco ID 검출 ③ 이동한 상자 위치 추정 ④ 마커가 보여도 추정한 각 상자의 4면 확인이야. 두 실행의 sim-evaluation.json, 경로, 고정 벽 관측 지도, 마커 이벤트를 비교해. 미관측 벽면과 누락·오검출된 상자, 확인하지 못한 면을 먼저 보여주고 가장 큰 문제부터 수정·재검증해. 완성 지도나 정답 위치를 미션 노드에 전달하지 말고 SLAM·센서·TF로만 주행해.
