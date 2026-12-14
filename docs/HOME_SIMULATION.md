# 092909 집 시뮬레이션

Ubuntu 24.04와 ROS 2 Jazzy를 기준으로 한다. 로봇 LAN, SSH, 카메라, 이전 노트북의 홈 디렉터리는 필요하지 않다. 시뮬레이터는 로컬 ROS 도메인에서 가상 라이다·오도메트리·카메라만 미션에 제공한다. SLAM은 매번 빈 지도에서 시작한다.

## 설치와 실행

```bash
git clone --branch sim/home-092909-handoff https://github.com/JoonSimJoon/turtlebot4-osp-final-project.git
cd turtlebot4-osp-final-project
./start.sh setup
./start.sh simulate
```

기본값은 저장소의 092909 환경과 RViz이다. 화면 없이 전체 미션을 돌리려면 `./start.sh simulate --no-rviz`를 사용한다. `--duration 60`은 시작 준비를 포함해 60초 뒤 종료를 요청하는 짧은 점검용이다. 시뮬레이터를 실행한 터미널에서 Ctrl+C로 중단할 수 있다. 코드 변경 후에는 `./start.sh build`를 실행한다.

이미 저장소를 받은 컴퓨터에서는 프로젝트 폴더에서 다음 순서로 업데이트한다. 처음 설치하는 컴퓨터는 위의 `setup`을 사용한다.

```bash
git fetch origin
git switch sim/home-092909-handoff
git pull --ff-only
./start.sh build
```

## 의자 다리 구간을 같은 배치에서 시험하기

2026-12-14 실물 주행의 점유 지도, 카메라 보정값, 출발부터 우수법 한 바퀴까지의 지도 좌표계 자세 470개를 함께 넣었다. 시뮬레이터는 첫 자세에서 가상 라이다를 켜고 빈 SLAM 지도에서 출발한다. 실물 경로는 실행 후 비교 그림에 표시한다.

```bash
./start.sh simulate simulation/recorded/20261214-222018-970574
./start.sh analyze --sim-latest
```

실물에서는 우수법을 따라 40.89m를 이동했다. 의자 다리 구간에서 오른쪽 벽을 다시 찾는 상태로 2분여 동안 60번 전환됐다. 경로 비교 때는 같은 구간에서 전진 속도가 얼마나 자주 0으로 떨어지는지 확인한다. 이 배치는 저장된 점유 격자로 라이다를 합성하므로 가는 다리의 순간적인 반사와 가림을 재현하는 데 한계가 있다. [실물 정지 위치와 속도](../simulation/recorded/20261214-222018-970574/chair-wall-stops.png)

현재 우수법은 외곽 벽 옆에 연결된 의자 다리 무리마다 통로 쪽으로 나온 점들을 기준으로 직선 하나를 잡는다. 가장 튀어나온 다리의 라이다 대표점에서 통로 쪽으로 12cm를 더 둔 선이 벽과의 간격을 재는 기준이다. 중간에 들어간 다리는 이 직선 뒤에 둔다. 우회 대상으로 잡은 작은 장애물이 가상 벽을 구성하는 다리로 확인되면 벽 추종을 이어간다. 가상 벽의 길이는 같은 무리에서 측정한 양 끝과 외곽 벽 주변 범위로 제한된다.

실물에서 확정한 마커는 1, 723, 817번이다. 이 배치에는 인쇄물의 실제 크기와 부착 방향이 없어 합성 카메라 영상은 비어 있다. 마커 검출과 상자 네 면 관측을 평가할 때는 시험용 마커를 배치한 기본 092909 환경을 사용한다. [실물 경로·예상 화각·확정 마커](../simulation/recorded/20261214-222018-970574/camera-route-analysis.png)

우수법은 원래 벽 앞에서 분리된 장애물을 감지하면 관측된 통로로 우회한 뒤 벽에 복귀한다. 독립 장애물을 오른쪽에 두고 한 바퀴 돈 경우에는 경로가 감싼 면적과 회전 방향으로 이를 판별하고 외곽 벽을 다시 찾는다. 우회가 시작된 위치는 실행별 `summary.json`의 `right_wall.bypass_observations`에서 확인한다.

## 장애물 배치 바꾸기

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

## 데이터와 코드

- 092909의 원본은 2026-12-12 실물 주행 `20261212-092909-019668`에서 저장한 [map.yaml](../simulation/092909/map.yaml)과 [map.pgm](../simulation/092909/map.pgm)이다. 원본 PGM SHA-256은 `65a9ec12de5fa644202d0ff9fd0f2ad1f07983ec2904ad0ce729c8e9627b8a7f`다. 기본 배치에서 합성한 점유 셀은 원본과 일치한다.
- 실물 로그에서는 우수법으로 47.2m를 주행해 312.9초 만에 한 바퀴를 마쳤고 상자 후보 2개를 대기열에 넣었다. 이후 카메라·라이다 수신 복구 제한시간에 도달해 상자 촬영 전에 종료됐다. 당시 기록된 마커 5개의 추정 좌표, 상자 꼭짓점, 종료 사유는 [실물 주행 요약](../simulation/092909/reference-run.json)에서 확인한다.
- `reference-path.csv`는 실물 우수법 시작부터 한 바퀴 완료까지의 map→base 자세다. 실물 기준 경로는 바꾼 배치에서도 비교용으로만 표시한다. `camera.json`은 당시 유효한 보정 기록이다. 집 시뮬레이션은 그 초점거리·주점을 640×480으로 축소한 정류 카메라와 이상적인 오도메트리를 사용한다. 기본 마커 817·42·43의 위치와 크기는 시뮬레이션 시험용이다. 실물 인식 거리, 조명, 렌즈 왜곡, 모션 블러를 재현한 값은 아니다.
- [시뮬레이터](../scripts/simulate.py), [배치 합성](../scripts/sim_scene.py), [카메라 렌더링](../scripts/sim_camera.py), [오프라인 평가](../scripts/sim_evaluation.py)
- [우수법과 복구](../src/tb4_mission/tb4_mission/straight_wall.py), [라이다 벽 추정](../src/tb4_mission/tb4_mission/right_wall.py), [의자 다리 가상 벽](../src/tb4_mission/tb4_mission/leg_curve.py), [카메라 관측 판정](../src/tb4_mission/tb4_mission/visual_coverage.py), [상자 추정·4면 조사](../src/tb4_mission/tb4_mission/box_inspection.py), [마커 검출](../src/tb4_mission/tb4_mission/marker_detector.py)

## 다른 컴퓨터에서 Codex에 붙여넣을 프롬프트

> 이 저장소의 docs/HOME_SIMULATION.md를 읽고 Ubuntu 24.04 / ROS 2 Jazzy에서 실물 로봇 없이 092909 시뮬레이션으로 작업해 줘. 먼저 기본 배치로 한 번 완주하고 분석 결과를 기준선으로 저장해. 이어서 고정 벽과 출발 자세는 보존하고 YAML에서 상자와 의자 다리 위치를 바꿔 같은 미션을 다시 실행해. 우선순위는 ① 처음 보는 공간에서 우수법 완주와 SLAM 지도 정확도 ② 카메라의 화각·거리·가림을 고려한 모든 고정 벽면 관측과 실제 ArUco ID 검출 ③ 이동한 상자 위치 추정 ④ 마커가 보여도 추정한 각 상자의 4면 확인이야. 두 실행의 sim-evaluation.json, 경로, 고정 벽 관측 지도, 마커 이벤트를 비교해. 미관측 벽면과 누락·오검출된 상자, 확인하지 못한 면을 먼저 보여주고 가장 큰 문제부터 수정·재검증해. 완성 지도나 정답 위치를 미션 노드에 전달하지 말고 SLAM·센서·TF로만 주행해.

## 3시간 병렬 실험

프로젝트 루트에서 `./start.sh simulate-batch`를 실행한다. RViz 없이 3개까지 동시에 주행하며, 한 실행이 종료되면 빈 자리에 다음 배치를 시작한다. 주행 시작 준비부터 최종 `summary.json` 저장까지 실행별 20분, 전체 주행은 3시간이다. 종료 시각에 지도를 내보내고 남은 그림 분석을 마치므로 명령이 반환되는 시각은 조금 늦을 수 있다.

매 실행에서 기존 기둥과 고정 벽을 유지하고, 상자 4개의 배치와 로봇 출발 좌표·방향을 바꾼다. 홀수 번째는 벽 마커 2개·상자 마커 1개, 짝수 번째는 벽 마커 1개·서로 다른 상자에 마커 2개를 둔다. 마커는 통로를 향하는 표면에서 선택한다. `--seed 1234`로 배치 생성 순서를 재현할 수 있다.

결과는 `~/tb4-campaigns/<시각>/results.csv`에 종료순으로 누적한다. `failed_timeout`은 개별 제한 초과, `campaign_cutoff`는 마지막 실행 도중 전체 시간 소진, `failed`는 그 밖의 실행 실패다. `mission_complete`는 미션이 스스로 완료를 보고한 경우다. 실제 마커 확정과 네 상자의 관측 성과는 각 실행의 `targets.csv`, `sim-evaluation.json`에서 확인한다.

각 `trial-NNNN/`에 재실행용 `layout.yaml`과 `result.json`을 저장한다. 그 아래 실행 시각 폴더에 SLAM 지도와 경로 그림(`sim-result.png`), 경로 선택·재시도 사유(`console.log`), 상자 조사 경유점(`box_routes.jsonl`, 경로가 생성된 경우), 분석 로그(`analysis.log`)가 남는다. 같은 배치는 `./start.sh simulate --no-rviz --layout <배치.yaml> --duration 1200`으로 다시 실행할 수 있다.
