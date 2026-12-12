# 092909 검증 비용과 실행 순서

2026년 12월 12일에 Apple Silicon 10코어·16 GiB 호스트와 Ubuntu 24.04 Jazzy 가상 머신(8 vCPU·8 GiB)에서 측정했다. VM 할당량과 개별 작업의 소비량은 구분했다.

## 반복할 때 선택할 검증

| 작업 | 실행 시간 | CPU 시간 | 메모리 | 실행 조건 |
|---|---:|---:|---:|---|
| 14회 저장 동선의 마커 노출 추정 | 0.71초 | 0.71초 | 74 MiB | 호스트, 세 번의 중앙값 |
| 벽 추종·관측 단위 테스트 80개 | 1.78초 | 1.63초 | 79 MiB | 호스트 |
| 기존 기본 주행의 지도·기록 분석, GIF 생략 | 2.08초 | 1.89초 | 289 MiB | 호스트 |
| 같은 기록의 기존 분석, GIF 포함 | 7.89초 | 7.48초 | 497 MiB | 호스트 |
| 로컬 테스트 전체 | 9.69초 | 9.67초 | 166 MiB | 호스트, 373개 통과·23개 생략 |
| Jazzy 빌드 이후 ROS 포함 테스트 | 123.23초 | 75.11초 | 364 MiB | 게스트, 489개 통과, 낮은 실행 우선순위 |
| 45초 제한 기존 합성 카메라 실행 | 49.85초 | 55.39초 | 712 MiB | 게스트 서비스 전체 |
| 45초 제한 보정·TF 전용 실행 | 49.87초 | 48.37초 | 593 MiB | 게스트 서비스 전체, 경로 변경 전 |

호스트는 `/usr/bin/time -l` 최대 RSS를 바이트에서 환산했다. 게스트 테스트는 GNU time의 최대 RSS(KiB)이며 동시 프로세스의 합산 피크를 뜻하지 않는다. 주행은 Linux [cgroup v2](https://docs.kernel.org/admin-guide/cgroup-v2.html)의 `cpu.stat` 내 `usage_usec`와 `memory.peak`로 자식 노드를 포함해 측정했다. 이 환경에서는 systemd-run 종료 요약의 메모리 값이 수백 KiB로 과소 표시돼 서비스가 끝나기 직전에 직접 읽었다.

45초 실험은 RViz 없이 동일한 기본 배치·동일한 기존 회전 정책으로 한 번씩 실행했다. 시작·정리·종료 그림 생성을 포함했다. CPU 시간은 12.7%, 메모리는 16.8% 감소했다. 45초 제한에 따른 종료는 의도한 중단이다. 시뮬레이터와 제어기가 벽시계로 동작하기 때문에 소비 CPU를 줄여도 같은 동선의 실시간 대기는 남는다. 이후 경로 전용 실행은 자동 GIF도 생략한다. 종료 처리 시간과 반복 편차를 감안하면 이 절감률을 전체 임무에 그대로 적용할 수 없다.

## 개발 중 권장 절차

1. 화각·거리·가림·마커 크기·노출 횟수를 바꾸면 저장 경로부터 다시 채점한다. ROS와 이미지가 필요 없다. 임계값 변경으로 기존 경로의 판정이 얼마나 달라지는지 확인한다.
2. 제어 변경은 관련 단위 테스트를 먼저 실행한다. 주행 경로가 달라질 때는 두 배치의 실제 폐루프 시뮬레이션을 진행한다. 저장 경로는 새 명령에 따른 경로 변화나 SLAM 오차를 검증할 수 없다.
3. ROS 인터페이스·런치 변경 또는 통합 전에는 전체 테스트를 실행한다. [pytest 실행 시간 보고](https://docs.pytest.org/en/stable/how-to/usage.html)로 느린 항목을 확인한다. 최종 비교 시에는 CPU 간섭을 피하도록 단독으로 한 배치씩, 각 3회 이상을 권장한다. 한 쌍의 실행은 탐색 실험으로 기록한다.
4. 그림은 비교 대상만 생성하고 GIF는 동선 재현에 필요할 때만 만든다. 실제 ID 검출을 검증할 때는 합성 카메라 모드를 별도 실행한다.

저장 경로 채점과 빠른 테스트는 프로젝트 루트에서 실행한다.

```bash
./start.sh score --history --output /tmp/history.json
./start.sh score --history --size 0.18
python3 -m pytest -q tests/test_right_wall.py tests/test_surface_navigation.py tests/test_score_exposure.py
```

Ubuntu 게스트에서 ROS 실행 비용을 측정하려면 다음 순서로 실행한다. 측정 스크립트는 systemd 사용자 세션과 cgroup v2를 사용한다. 두 수치는 `simulation_cpu_usec`와 `simulation_memory_peak_bytes`로 표시된다.

```bash
./start.sh build
scripts/measure_simulation.sh --duration 45
scripts/measure_simulation.sh --path-only --duration 45
scripts/measure_simulation.sh --path-only --duration 670
scripts/measure_simulation.sh --path-only --duration 670 --layout simulation/092909/layout-moved.yaml
```

670초는 기동·추가 조사·중단을 관리하는 외부 제한이다. 과제 점수 비교는 임무 시작 후 600초에서 자른다. 전체 임무 폴더는 다음처럼 확인한다.

```bash
./start.sh analyze --sim-latest --no-replay
python3 -m pytest -q --durations=8
```

전체 ROS 테스트는 [CI 실행 조건](../../../../docs/CI.md)을 적용한다. 장시간 주행의 실제 시간 배속을 높이려면 시뮬레이터 물리, ROS 시간, 제어기 타이머, 센서 유효 시간, 임무 종료를 함께 바꿔야 한다. 이번에는 시간 의미를 보존했다.

## 전체 주행 사용량

| 실행 | 기동·종료 포함 | CPU 시간 | cgroup 최대 메모리 | 원본 기록 |
|---|---:|---:|---:|---:|
| 1차 기본 | 525.76초 | 370.56초 | 636 MiB | 12 MiB |
| 1차 변경 | 564.59초 | 401.64초 | 641 MiB | 12 MiB |
