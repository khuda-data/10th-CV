# Experiments (`E1`–`E8`)

실험 계획과 담당 분담은 [../docs/EXPERIMENTS.md](../docs/EXPERIMENTS.md)를 참고하세요.

## 폴더 규칙

- `experiments/e1_lighting_subspace/` — `ALPHAS_GRID` 재스윕 및 조명 제거 부분공간
- `experiments/e2_xai_gate/` — Layer-0 3부위 토큰 드롭핑 Shapley vs 4부위 픽셀 Occlusion
- `experiments/e3_masks_geom/` — `16×16` 패치 마스크 커버리지 및 `phi_geom`
- `experiments/e4_baseline_eval/` — `A`, `A-Q`, `C` 통일 기준(London + BIWI) 평가
- `experiments/e5_capture_field/` — 각도 버킷 축소(17→9→7), `ΔL_cheek`, macOS MPS 실측
- `experiments/e6_kface_vote_qc/` — K-Face 투표 QC, Fleiss' κ, 반분 일치율 상한
- `experiments/e7_two_tier_bench/` — Tier 1 Zero-Shot vs Tier 2 ~20파라미터 보정 최종 벤치마크
- `experiments/e8_abstain_user_test/` — `σ_light` Risk-Coverage 곡선 및 실사용자 검증

## 공개 저장소 커밋 주의

이 저장소는 **Public**입니다. 아래 파일은 `.gitignore`로 차단되어 있으며 절대 강제 커밋하지 마세요:
- 데이터셋 원본(`SCUT`, `London`, `BIWI`, `K-Face`) 및 암호화 팩(`*.enc`)
- 대용량 모델 체크포인트(`*.pt`, `*.pth`, `*.safetensors`, `*.onnx`, `*.bin`)
- 얼굴 이미지(`*.jpg`, `*.png`, `*.webp`), 웹캠 캡처(`SelfieV3_*/`), 피드백 로그(`feedback*.jsonl`)
- 비밀번호, API 키, `firebase-config.js`, `.env*`

실험 결과는 **재현 코드 + 집계 요약(JSON/CSV/MD)**만 커밋합니다.
