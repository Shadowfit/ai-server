# 횟수 정확도 자료

사람이 센 정답과 지금 판정을 비교하는 자료입니다. `ai-server` 시험이 PR마다 실행하고, 기준보다 나빠지면 실패합니다.

| 파일 | 내용 |
|---|---|
| `cases.csv` | 영상별 정답 횟수, 촬영 방향, 촬영 안내를 따랐는지(`supported`) |
| `*.json.gz` | 영상에서 뽑은 관절 좌표(초당 15장). 영상은 저장소에 두지 않습니다 |
| `baseline.json` | 지금 판정의 횟수. 정답이 아니라 비교 기준입니다 |

```bash
cd ai-server
python -m tests.rep_accuracy            # 표 보기
python -m tests.rep_accuracy --update   # 정확도가 좋아졌을 때 기준 저장
```

기준을 저장할 때는 `baseline.json`의 차이를 보고, 나빠진 영상이 섞여 있으면 PR에 이유를 적습니다.

## 영상 추가

1. 한 사람만 나오게, 옆이나 45도에서 찍습니다. 앞뒤로 2초씩 서 있습니다. 출연자의 동의를 받습니다.
2. 사람이 횟수를 셉니다. AI 결과를 먼저 보지 않습니다.
3. 좌표를 뽑습니다. MediaPipe가 필요합니다.

   ```bash
   cd ai-server
   python scripts/export_landmarks.py squat 영상.mp4 clip.json --fps 15
   gzip -9n clip.json && mv clip.json.gz tests/fixtures/rep_accuracy/
   ```

4. `cases.csv`에 한 줄 추가하고 기준을 저장합니다.

공개 저장소이므로 `clip.json` 안의 `source`(파일 이름)와 `cases.csv`에 이름 같은 개인정보를 적지 않습니다.

## 지금 자료

- `normal`·`shallow`·`side`: 직접 찍은 영상. 정답은 `samples/validation/2026-09-21/ground-truth.json`. 좌표가 초당 약 3장으로만 남아 있어 그대로 한 번만 돌립니다.
- `stock_*`: 공개 스톡 영상. 정답은 `samples/validation/2026-12-10/labels.csv`(01~06)와 `2026-12-24/labels.csv`(07~16)에 있습니다. 하강 중이나 앉은 채 시작한 첫 회는 정답에서 뺍니다. 07~16은 0.33초 간격 장면을 보고 AI가 셌고 사람이 확인한 것은 07뿐입니다. 초당 15·5·2장으로 돌립니다.
- `fold_01`: 직접 찍은 틀린 자세 영상(상체만 접은 4회, 얕게 앉은 2회). 자세 판정 시험(`test_rep_accuracy.py`)에만 쓰고 횟수 정확도에는 넣지 않습니다.

## 한계

- 영상이 20개뿐이라 정확도 몇 %라고 말할 수 없습니다. 변경 전후를 비교하는 용도입니다.
- `normal` 두 영상은 카운터를 고칠 때 쓴 것이라 결과가 좋게 나옵니다.
- 좌표는 서버용 MediaPipe로 뽑았습니다. 앱이 쓰는 모델과 좌표가 조금 다를 수 있습니다.
- 얕은 동작을 세지 않는지는 초당 약 3장으로만 봅니다. 초당 15장으로 보려면 원본 영상이 필요합니다.
- 횟수만 봅니다. 자세 판정의 정확도는 [별도 절차](../../../../docs/22-accuracy-validation.md)로 측정해야 합니다.
