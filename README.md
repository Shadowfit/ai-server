# ShadowFit AI 서버

앱이 보낸 관절 좌표로 운동 횟수를 세고, 기준 동작과 비교해 싱크로율을 계산하는 FastAPI 서버입니다.

[ShadowFit](https://github.com/Shadowfit/init)은 3인 팀 졸업작품입니다. 이 폴더는 `Shadowfit/ai-server` 저장소로 자동 복사됩니다. 전체 구조와 실행 방법은 [통합 저장소](https://github.com/Shadowfit/init)에 있습니다.

| 영역 | 기술 |
| :--- | :--- |
| 언어·프레임워크 | Python 3.12 · FastAPI · Uvicorn · Pydantic |
| 분석 | DTW(dtaidistance) · NumPy · MediaPipe·OpenCV(기준 영상 분석) |
| 연동·관측 | gRPC · Prometheus |

---

## 하는 일

- **횟수 세기**: 무릎 각도의 변화로 스쿼트와 런지의 횟수를 셉니다. 세지 않은 스쿼트는 이유를 함께 알려 줍니다.
- **싱크로율 계산**: 스쿼트 1회가 끝날 때마다 DTW로 기준 동작과 비교합니다. 런지는 횟수만 셉니다.
- **기준 동작 추출**: 관리자가 등록한 영상에서 관절 좌표를 뽑습니다. 서버에서 MediaPipe를 쓰는 곳은 여기뿐입니다.

**운동 영상은 받지 않습니다.** 처음에는 사진을 받아 서버에서 관절을 찾았지만, 실기기에서 사진 간격이 1.3~2초까지 벌어져 횟수를 놓쳤습니다. 지금은 앱이 관절을 찾아 좌표만 보냅니다([ADR-0014](https://github.com/Shadowfit/init/blob/main/docs/adr/0014-detect-pose-on-device-keep-analysis-on-server.md)).

---

## 운동 한 세션의 흐름

```mermaid
sequenceDiagram
    participant App as 앱
    participant BE as Spring
    participant AI as AI 서버

    App->>BE: POST /exercises/sessions
    BE-->>App: 세션 번호 · 비밀값
    BE->>AI: gRPC StartAnalysis (기준 좌표)

    loop 좌표 묶음마다 (최대 10프레임)
        App->>AI: POST /api/v1/pose/frames
        AI-->>App: 횟수 · 싱크로율 · 안내
        opt 1회를 마쳤을 때
            AI->>BE: gRPC SavePoseDataBatch
            AI->>BE: gRPC ReportFeedbackBatch
        end
        opt 스쿼트를 세지 않았을 때
            AI->>BE: gRPC SaveRejectedAttempt
        end
    end

    App->>BE: 운동 종료
    BE->>AI: gRPC StopAnalysis
    AI->>BE: gRPC CompleteAnalysis (완료 결과)
```

- **백엔드로 보내는 일은 앱의 응답을 늦추지 않습니다.** 세션마다 전송 큐를 두고 순서대로 보냅니다.
- **피드백 전송이 일시적으로 실패하면** 버리지 않고 두었다가 다음 회차나 운동 종료 때 다시 보냅니다([ADR-0004](https://github.com/Shadowfit/init/blob/main/docs/adr/0004-rep-unit-self-healing-feedback-retransmission.md)).
- **세션 상태는 메모리에 있습니다.** 그래서 워커가 재시작되면 진행 중이던 세션을 잊습니다. 앱이 백엔드에 재연결을 요청하면 `ReattachAnalysis`로 다시 이어집니다.

---

## 워커와 인증

- **워커를 여러 개 띄웁니다.** Python GIL 때문에 프로세스 하나로는 CPU 코어를 하나밖에 쓰지 못합니다. nginx가 같은 세션의 요청을 항상 같은 워커로 보냅니다([ADR-0002](https://github.com/Shadowfit/init/blob/main/docs/adr/0002-split-ai-server-into-3-processes.md)).
- **앱 요청은 세션마다 다른 비밀값으로 확인합니다.** Spring이 세션을 만들 때 발급합니다. 세션 번호만으로는 남의 세션에 좌표를 보낼 수 없습니다.
- **앱이 쓰지 않는 HTTP 경로는** 서버끼리만 아는 토큰이 있어야 열립니다.

| 경로 | 인증 |
| :--- | :--- |
| `POST /api/v1/pose/frames` | 세션 번호 + 세션 비밀값 |
| `/api/v1/sync`, `/api/v1/diag/*` | 내부 토큰 |

---

## 한계

스쿼트 영상 6개를 초당 3~15장으로 분석했을 때 횟수가 정확히 맞은 영상은 2~3개였고, 나머지는 실제보다 적게 셌습니다([측정 결과](https://github.com/Shadowfit/init/blob/main/docs/verification/2026-12-10-fps-sweep/README.md)). 자세 판정의 정확도는 아직 측정하지 못했습니다.

---

## 실행과 테스트

백엔드와 함께 실행하는 방법은 [실행 가이드](https://github.com/Shadowfit/init/blob/main/docs/14-how-to-run.md)를 참고해 주세요.

```bash
cp .env.example .env
pip install -r requirements.txt
uvicorn app.main:app --reload
python -m pytest tests
```

HTTP 서버와 gRPC 서버는 같은 프로세스에서 함께 실행됩니다.
