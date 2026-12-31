# E3: 기하 특징과 3부위 마스크

- `core/geometry.py`
  - `extract_geom_features(landmarks_px, yaw_deg, frame_is_mirrored=False)`: 얼굴 비율 10개. `yaw_deg`는 항상 본인 기준(음수 = 왼얼)이다.
  - `region_patch_masks(landmarks_crop_px)`: `(3, 16, 16)` 부위별 패치 덮임 비율. 뒤집은 사진에는 `masks[..., ::-1]`을 쓴다.
- 시험: `python -m unittest discover -s tests`
- London 확인: `python experiments/e3_geometry/evaluate.py LONDON_DIR VOTES_CSV face_landmarker.task blaze_face_short_range.tflite [local_captures]`
  (`pandas`, `scipy` 필요. 사진과 투표 파일은 각자 컴퓨터에만 둔다.)

## 결과 (2026-12-31, London 102명 202쌍, 사진 408장)

| 확인한 것 | 결과 | 기준 |
|---|---|---|
| 랜드마크를 정확히 뒤집었을 때 특징 오차 | `1e-9` 미만 | `1e-5` 미만, 통과 |
| 마스크가 비는 비율 (30° 이하 38장, 30° 초과 370장) | 세 부위 모두 0% | 0%, 통과 |
| 처음 보는 사람의 표 예측 (특징 10개, 사람 단위 5겹) | 51.6% [49.1%, 54.2%] | 50%보다 높다고 할 수 없음 |

- 시험이 둔해서 못 찾은 것은 아니다. 특징 안에 답을 심은 가짜 투표(정답을 아는 모델 60.2%)에서는 59.7%를 찾았다.
- 하나씩 보면 `eye_open_near`(더 보이는 쪽 눈의 크기)만 10개 보정 후 p=0.02였다. 무표정과 웃음 사이의 반복 상관은 0.23으로 낮다.
- 사진을 실제로 뒤집어 랜드마크를 다시 찾으면 특징이 표준편차의 0.24~0.44배만큼 달라진다. 뒤집은 사진에서는 랜드마크를 다시 찾지 않아야 한다.
- 턱 마스크(중앙값 34패치)가 눈(9)과 코(7)보다 훨씬 크다. 부위 기여를 비교할 때 크기 차이를 함께 봐야 한다.

특징 10개는 투표를 보기 전에 정했다. London은 최종 평가에도 쓰므로 이 결과로 특징을 고르면 안 된다.
