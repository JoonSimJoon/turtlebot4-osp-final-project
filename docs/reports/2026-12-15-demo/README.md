# 2026년 12월 15일 TurtleBot4 시연

- [최종 보고서](turtlebot4-demo-report.docx)
- [세 차례 시연의 지도와 경로](figures/demo-routes.png)
- [등록된 마커의 RViz 지도](figures/demo-marker-maps.png)
- [경로 탐색 구간의 선속도와 각속도](figures/demo-motion.png)

| 시연 | 실행 기록 (한국 시각) | 저장된 마커 ID |
|---|---|---|
| 1차 | [16:31](../../../simulation/recorded/20261215-163126-168409/) | 없음 |
| 2차 | [16:36](../../../simulation/recorded/20261215-163627-232944/) | 1, 2 |
| 3차 | [16:44](../../../simulation/recorded/20261215-164409-254556/) | 3 |

각 실행 폴더에 콘솔·ROS 로그, 속도·센서·TF 기록, 지도, 마커 좌표와 검출 기록, 실행 설정을 담았다. 카메라 스냅샷은 JSON 메타데이터만 포함했다. 예상 화각은 저장된 자세로 계산한 관측 추정이며, 확정 마커는 `targets.csv`에서 확인할 수 있다.
