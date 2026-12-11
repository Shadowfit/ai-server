# demo_videos

## ⚠️ `demo_squat.mp4` 는 스쿼트 데모가 **아니다** — 찍다 만 실패 테이크

- 얼굴만 잡혔다. 하체 6점 가시성이 0.0~0.002 라 판정에 한 프레임도 안 들어간다
  (`StreamingSquatAnalyzer.VISIBILITY_FLOOR = 0.55`, 정답지 추출의 `is_plausible_squat_pose` 둘 다에서 전량 탈락).
- 이름 때문에 «유일한 데모 자산» 으로 먼저 집히고, 그때마다 rep 0 을 «코드 고장» 으로 오해했다
  ([#196](https://github.com/Shadowfit/init/issues/196) 통주행 · [#256](https://github.com/Shadowfit/init/issues/256) 지터 측정).
- 여러 측정 기록이 이 경로를 인용하고 있어 이름은 그대로 둔다.

## 대신 쓸 것

| 하려는 것 | 쓸 것 |
|---|---|
| E1 통주행(가입 → 세션 → rep → Spring 적재 → 리포트) | `scripts/e1_walkthrough.py --landmarks ../frontend/lib/motion/fixtures/squat_normal_01.json` — 녹화 좌표, 저장소 안에서 돈다 ([#266](https://github.com/Shadowfit/init/issues/266)) |
| 서버 MediaPipe(사진 경로)까지 포함한 확인 | 하체가 나오는 실제 스쿼트 영상 — 저장소에 없다(라이선스). 직접 찍으려면 `scripts/record_demo_video.py` |
