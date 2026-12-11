"""E1 통주행 — 「시연이 처음부터 끝까지 한 번에 도는가」를 한 명령으로 확인한다 (이슈 #196).

왜 스크립트인가
---------------------------------------------------------------------------
#196 의 통주행은 손으로 돌린 것이고, 이슈 스스로 «E1 이 이걸로 통과한다 를 회귀로 고정할
자리가 필요하다» 고 적었다. 그 자리가 여기다. 프론트(RN)가 하는 호출을 그대로 흉내 낸다 —
앱→Spring(HTTP)과 앱→AI(POST /api/v1/pose, 분기 H2 직결) 두 갈래이고, AI→Spring gRPC 콜백은
건드리지 않는다(저절로 일어나야 하는 구간이라 그것이 관측 대상이다).

무엇을 판정하는가
---------------------------------------------------------------------------
#196 이 «배관은 통과했는데 내용이 비었다» 였다. HTTP 는 전 구간 200 이었는데 rep 이 0회라
rep → 콜백 → pose_data 적재 → 리포트 선계산이 한 번도 안 돌았다. 그래서 이 스크립트는
**200 을 세지 않고 rep 과 리포트 값을 센다.** totalReps 가 0이면 실패로 끝낸다.

🔴 「검출 30/31」로 세면 정상으로 보이지만 판정에 들어간 프레임은 0일 수 있다 — #196 이 지적한
함정이라 여기서는 **AI 응답의 rep_number 증가**를 따로 센다.

  ⚠️ 2026-08-20 (#267) 로 계약이 바뀌었다. 예전에는 가시성 미달 프레임이 `200 + success=true`
  로 와서 이 스크립트도 한 번 속았는데(`edb91cf`), 지금은 **판정에 못 들어간 프레임은 전부
  `success=false` + `skip_reason`** 이다. 그래서 아래 집계는 사람이 읽는 `message` 문자열이
  아니라 **`skip_reason` enum** 으로 센다 — 문자열 계약은 다음 사람이 또 걸린다.

입력 — 둘 중 하나
---------------------------------------------------------------------------
**① 녹화 좌표 (`--landmarks`, 기본으로 쓸 것 — #266).** 저장소에 있는 것만으로 돈다.
`frontend/lib/motion/fixtures/*.json` 은 실촬영 영상에서 뽑은 33관절 좌표다(스쿼트 4·런지 3, ~2.7fps).
앱의 온디바이스 경로와 **똑같이** `POST /pose/frames` 로, 앱의 묶음 규칙(5장·330ms)과 **실제 촬영 간격**대로 보낸다.
서버 코드에 시험용 갈래는 없다 — 운영 경로 그대로다.

  cd ai-server
  PYTHONPATH=. .venv/Scripts/python.exe scripts/e1_walkthrough.py \
      --landmarks ../frontend/lib/motion/fixtures/squat_normal_01.json
  # 런지: --landmarks ../frontend/lib/motion/fixtures/lunge_normal_01.json --exercise-id 2

  ⚠️ 이 모드가 **못 보는 것**: 검출 품질(카메라 → 관절 좌표). 좌표는 이미 뽑혀 있다. 그 구간은 폰(온디바이스)
     또는 ② 가 본다. 대신 컨테이너·nginx·인증 미들웨어·네트워크는 실물로 탄다 — 첫 실행에서 `/pose/frames` 가
     인증 목록에서 빠져 전부 401 이던 것을 이 모드가 잡았다(2026-12-12).

**② 영상 (`--video`).** 사진 경로(`POST /pose`, 서버 MediaPipe)까지 본다. 하체가 화면에 들어오고
실제로 스쿼트를 하는 영상이어야 한다. 저장소의 `demo_videos/demo_squat.mp4` 는 **못 쓴다**(얼굴만 잡힌
실패 테이크, 가시성 0.24 — #196 원인 ①). 영상은 저장소에 두지 않는다(라이선스). 경로를 인자로 준다.

  PYTHONPATH=. .venv/Scripts/python.exe scripts/e1_walkthrough.py --video ~/Downloads/<squat>.mp4

선행: docker compose 3서비스가 떠 있고, exercise_references 에 정답지가 있어야 한다
(V4 시드. 0행이면 rep 이 살아도 sync_rate 가 0 으로 떨어진다 — #192).
"""

from __future__ import annotations

import argparse
import atexit
import base64
import json
import math
import sys
import time

import httpx

# 🔴 사유는 **enum 에서 가져온다.** 바로 아래 재시도 게이트가 문자열 리터럴이었는데, 그건 이
#    스크립트 머리(#267 항목)가 「문자열 계약은 다음 사람이 또 걸린다」고 적어둔 것과 정면으로
#    어긋난다. 리터럴이면 서버에서 멤버 이름이 바뀌어도 비교가 조용히 «항상 거짓» 이 되고,
#    그러면 배정 대기 루프가 통째로 사라져 #196 의 경쟁이 다시 열린다 — 그것도 테스트 없이.
#    이 import 는 사용법(위 §)이 요구하는 `PYTHONPATH=.` 아래에서 그대로 동작한다.
from app.models.pose import PoseSkipReason

# 배정이 아직 안 끝났다는 신호. 이 둘일 때만 재시도한다 — 나머지 사유는 배정이 끝난 뒤에야
# 나올 수 있어서, 재시도해도 같은 답이 온다.
_NOT_ASSIGNED_YET = {
    PoseSkipReason.NO_LEASE.value,
    PoseSkipReason.SESSION_NOT_FOUND.value,
}


def log(step: str, detail: str = "") -> None:
    print(f"[E1] {step:<34} {detail}")


def _drive_video(args, http: httpx.Client, session_id: int, session_nonce: str | None,
                 ai_headers: dict[str, str]) -> dict | None:
    """영상을 앱과 같은 3fps 로 골라 사진 경로로 보낸다. 실패하면 None."""
    import cv2  # 좌표 모드는 OpenCV 없이 돈다

    # ── ③-영상 ─ 영상 프레임을 사진 경로(/pose)로 ─────────────────────────────
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        log("영상 열기 실패", args.video)
        return None

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    log("영상", f"{args.video} ({src_fps:.2f}fps → {args.fps:g}fps 시각 기준 추출, "
              f"{1000 / args.fps:.0f}ms 간격으로 전송)")

    sent = detected = judged = 0
    max_rep = 0
    complete_coaching = partial_coaching = 0
    last_send_at = None
    idx = 0
    next_sample_time = 0.0
    skipped_msgs: dict[str, int] = {}
    # 🔴 페이싱 (#714). `--fps` 는 영상에서 «몇 프레임마다 고르나» 만 정했고 보내는 속도는 영상을
    #    읽는 속도 그대로였다 — 그러면 AI 의 유입 상한(`session_state.MIN_FRAME_INTERVAL_SEC`,
    #    0.300s)에 걸려 프레임이 `RATE_LIMITED` 로 판정에서 빠진다(실측 11 전송 → 7 판정, rep 0).
    #    HTTP 는 200 이라 겉으론 정상이고, rep 0 의 원인이 「영상이 못 쓴다」 로 오귀속된다.
    #    앱은 3fps(`exercise.tsx` intervalMs=330)로 보내므로 같은 fps 를 벽시계 간격으로도 쓴다 —
    #    새 상수를 만들지 않는다. 간격은 «직전 응답을 받은 시각» 기준이라 요청 지연이 얹혀도 상한
    #    아래로 내려가지 않는다(상한은 서버 도착 간격으로 재기 때문).
    send_interval = 1.0 / args.fps
    next_send_at = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        timestamp = idx / src_fps
        if timestamp + 1e-9 < next_sample_time:
            idx += 1
            continue
        idx += 1
        next_sample_time = timestamp + 1 / args.fps

        ok, buf = cv2.imencode(".jpg", frame)
        if not ok:
            continue
        payload = {
            "image": base64.b64encode(buf.tobytes()).decode(),
            "exercise_type": "squat",
            "session_id": session_id,
            "session_nonce": session_nonce,
        }
        wait = next_send_at - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        # 첫 프레임은 AI 배정이 끝날 때까지 재시도한다(위 ②-1 참고).
        attempts = 12 if sent == 0 else 1
        for attempt in range(attempts):
            if last_send_at is not None:
                remaining = last_send_at + 1 / args.fps - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)
            last_send_at = time.monotonic()
            rr = http.post(f"{args.ai}/api/v1/pose", json=payload, headers=ai_headers)
            if rr.status_code != 200:
                log("프레임 전송 실패", f"{rr.status_code} {rr.text[:160]}")
                return None
            body = rr.json()
            # 🔴 재시도 조건은 «성공했나» 가 아니라 «아직 배정 안 됐나» 다 (#267).
            #    success 로 판단하면 가시성 미달·속도 상한 프레임까지 «배정 대기» 로 오해해
            #    12초를 헛기다린다 — 그 둘은 배정이 끝난 뒤에야 나올 수 있는 사유다.
            if body.get("skip_reason") not in _NOT_ASSIGNED_YET:
                break
            if attempt == 0:
                log("AI 배정 대기", str(body.get("message"))[:90])
            time.sleep(1.0)
        if sent == 0 and body.get("skip_reason") in _NOT_ASSIGNED_YET:
            log("AI 배정 실패", "12회 재시도 후에도 분석기가 배정되지 않았다")
            return None
        next_send_at = time.monotonic() + send_interval
        sent += 1

        # landmarks 는 **스킵된 프레임에도 들어 있다.** 그게 #196 이 속은 지점이라 스킵보다
        # 먼저 센다 — 「랜드마크 30 · 판정 0」이 로그에 나란히 찍혀야 함정이 보인다.
        if body.get("landmarks"):
            detected += 1

        # 🔴 200 은 아무것도 보장하지 않는다. success=false 면 그 프레임은 판정에 안 들어갔다.
        if not body.get("success"):
            reason = str(body.get("skip_reason") or "UNKNOWN")
            skipped_msgs[reason] = skipped_msgs.get(reason, 0) + 1
            continue
        if body.get("angles"):
            judged += 1
        if body.get("message"):
            if body.get("rep_completed"):
                complete_coaching += 1
            else:
                partial_coaching += 1
        rep = body.get("rep_count") or 0
        if rep > max_rep:
            max_rep = rep
            log("rep 완성", f"rep_count={rep} (프레임 {sent}번째)")
    cap.release()
    return {"sent": sent, "detected": detected, "judged": judged, "max_rep": max_rep,
            "complete_coaching": complete_coaching, "partial_coaching": partial_coaching,
            "skipped": skipped_msgs}

# 앱의 묶음 규칙(`frontend/lib/devicePose/batcher.ts`) — 5장이 모이거나 첫 장이 330ms 묵으면 보낸다.
_BATCH_FLUSH_COUNT = 5
_BATCH_FLUSH_AGE_MS = 330
# 녹화 자료의 운동 이름 → Spring exerciseId (V4·V22 시드)
_EXERCISE_IDS = {"squat": 1, "lunge": 2}


def _batches(frames: list[dict]) -> list[list[dict]]:
    """촬영 시각으로 앱과 같은 묶음을 만든다 — 앞 장에서 330ms 안, 최대 5장."""
    out: list[list[dict]] = []
    for f in frames:
        if out and len(out[-1]) < _BATCH_FLUSH_COUNT and f["t_ms"] - out[-1][0]["t_ms"] < _BATCH_FLUSH_AGE_MS:
            out[-1].append(f)
        else:
            out.append([f])
    return out


def _drive_landmarks(args, http: httpx.Client, session_id: int, session_nonce: str | None,
                     ai_headers: dict[str, str]) -> dict | None:
    """녹화된 관절 좌표를 앱의 온디바이스 경로(`POST /pose/frames`)로 **실제 촬영 간격대로** 보낸다. 실패하면 None."""
    with open(args.landmarks, encoding="utf-8") as fh:
        rec = json.load(fh)
    frames = [{"t_ms": int(round(f["t"] * 1000)), "lm": f["lm"]} for f in rec["frames"]]
    batches = _batches(frames)
    log("좌표", f"{args.landmarks} ({rec.get('exercise')} · {len(frames)}장 · "
              f"{frames[-1]['t_ms'] / 1000:.1f}초 · 묶음 {len(batches)}개, 원본 {rec.get('source')})")

    sent = detected = judged = 0
    max_rep = 0
    complete_coaching = partial_coaching = 0
    skipped_msgs: dict[str, int] = {}
    t0_wall = None
    for i, batch in enumerate(batches):
        # 묶음 마지막 장의 촬영 시각에 맞춰 보낸다 — 앱도 그때 보낸다. 서버의 «촬영 시계가 도착보다 앞서나» 검사가 이 간격을 본다.
        if t0_wall is not None:
            wait = t0_wall + batch[-1]["t_ms"] / 1000 - time.monotonic()
            if wait > 0:
                time.sleep(wait)
        payload = {
            "session_id": session_id,
            "session_nonce": session_nonce,
            "pose_model": args.pose_model,
            "image_aspect_ratio": rec.get("aspect") or 0.5625,
            "frames": batch,
        }
        # 첫 묶음은 AI 배정이 끝날 때까지 재시도한다(②-1). 같은 묶음을 다시 보내도 안전하다 — 처리된 t_ms 는 OUT_OF_ORDER 로 버려진다.
        attempts = 12 if i == 0 else 1
        for attempt in range(attempts):
            rr = http.post(f"{args.ai}/api/v1/pose/frames", json=payload, headers=ai_headers)
            if rr.status_code != 200:
                log("좌표 전송 실패", f"{rr.status_code} {rr.text[:160]}")
                return None
            body = rr.json()
            if body.get("skip_reason") not in _NOT_ASSIGNED_YET:
                break
            if attempt == 0:
                log("AI 배정 대기", str(body.get("message"))[:90])
            time.sleep(1.0)
        if body.get("skip_reason") in _NOT_ASSIGNED_YET:
            log("AI 배정 실패", "12회 재시도 후에도 세션이 배정되지 않았다")
            return None
        if t0_wall is None:
            t0_wall = time.monotonic() - batch[-1]["t_ms"] / 1000
        if not body.get("success"):
            # 묶음 전체 거절 — 세션 문제다(UNSUPPORTED_EXERCISE 등). 이 뒤로 보내도 같은 답이다.
            log("묶음 거절", f"{body.get('skip_reason')} {str(body.get('message'))[:90]}")
            return None

        sent += len(batch)
        detected += sum(1 for f in batch if f["lm"] is not None)
        judged += body.get("accepted") or 0
        for sk in body.get("skipped") or []:
            skipped_msgs[sk["reason"]] = skipped_msgs.get(sk["reason"], 0) + 1
        for ev in body.get("events") or []:
            if ev["type"] == "REP_COMPLETED":
                if ev.get("message"):
                    complete_coaching += 1
                if (ev.get("rep_count") or 0) > max_rep:
                    max_rep = ev["rep_count"]
                    log("rep 완성", f"rep_count={max_rep} (t={ev['t_ms'] / 1000:.2f}s)")
            elif ev["type"] == "COACHING":
                partial_coaching += 1
    return {"sent": sent, "detected": detected, "judged": judged, "max_rep": max_rep,
            "complete_coaching": complete_coaching, "partial_coaching": partial_coaching,
            "skipped": skipped_msgs}

def main() -> int:
    p = argparse.ArgumentParser(description="E1 통주행 드라이버 (#196)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="스쿼트 영상 경로 (하체가 보여야 한다) — 사진 경로(/pose)로 보낸다")
    src.add_argument("--landmarks",
                     help="녹화된 관절 좌표 JSON (frontend/lib/motion/fixtures/*.json) — 앱의 좌표 경로(/pose/frames)로 보낸다 (#266)")
    p.add_argument("--pose-model", default="blazepose_full",
                   choices=["blazepose_lite", "blazepose_full", "blazepose_heavy"],
                   help="좌표 모드에서 보고할 폰 모델 이름(기록용 — 판정은 안 바뀐다)")
    p.add_argument("--spring", default="http://localhost:8080")
    p.add_argument("--ai", default="http://localhost:8000")
    # 옛 공개 토큰 자리. /pose 는 이제 세션 nonce 로 인증하므로 쓰지 않는다(B-4). 옛 호출을 깨지 않으려고 받기만 한다.
    p.add_argument("--ai-token", default=None, help="(사용 안 함 — B-4 이후 /pose 는 세션으로 인증)")
    p.add_argument("--exercise-id", type=int, default=1)
    p.add_argument(
        "--fps",
        type=float,
        default=3.0,
        help="전송 프레임률 (앱과 같은 3fps). 영상에서 고르는 간격이자 **실제로 보내는 벽시계 간격**이다 (#714)",
    )
    p.add_argument("--expected-reps", type=int, help="사람이 센 완료 횟수")
    p.add_argument("--expect-complete-coaching", action="store_true",
                   help="완료 이벤트마다 화면용 자세 안내가 있는지도 검사")
    p.add_argument("--depth-mode", choices=["full", "half"], default="full",
                   help="스쿼트 깊이 모드 (2026-09-21). 생략하면 기존과 동일한 full")
    p.add_argument("--expected-depth-score-min", type=int,
                   help="리포트 squatDepthAnalysis.depthScore가 이 값 이상이어야 한다")
    p.add_argument("--expected-depth-grade",
                   choices=["EXCELLENT", "GOOD", "FAIR", "NEEDS_WORK", "POOR"],
                   help="리포트 squatDepthAnalysis.depthGrade가 이 값과 정확히 일치해야 한다")
    p.add_argument(
        "--target-reps-per-set", type=int, default=None,
        help="세트당 목표 횟수(V26). 생략하면 Spring 이 추천 공식으로 채운다 — 리포트의 sets[] 로 경계를 확인한다",
    )
    args = p.parse_args()
    if args.landmarks:
        # 녹화의 운동과 세션의 운동이 다르면 rep 0 이 «배관이 고장» 처럼 보인다 — 시작 전에 막는다.
        with open(args.landmarks, encoding="utf-8") as fh:
            rec_exercise = json.load(fh).get("exercise")
        if _EXERCISE_IDS.get(rec_exercise) != args.exercise_id:
            p.error(f"--landmarks 의 운동({rec_exercise})과 --exercise-id {args.exercise_id} 가 다르다")
    if not math.isfinite(args.fps) or args.fps <= 0 or (args.expected_reps is not None and args.expected_reps < 0):
        p.error("fps must be positive and expected-reps must be nonnegative")

    # 매 판 새 계정을 쓴다 — 같은 계정을 재사용하면 «이미 진행 중인 세션»(W005)에 걸려
    # 두 번째 판부터 다른 것을 재게 된다.
    stamp = int(time.time())
    email = f"e1-{stamp}@test.local"
    username = f"e1runner{stamp}"
    password = "E1passw0rd!"

    http = httpx.Client(timeout=30.0)

    # ── ① 가입 · 로그인 ──────────────────────────────────────────────────────
    r = http.post(f"{args.spring}/member/signup",
                  json={"username": username, "email": email,
                        "password": password, "sex": "MALE"})
    if r.status_code != 200:
        log("signup 실패", f"{r.status_code} {r.text[:200]}")
        return 1
    log("signup", "200")

    r = http.post(f"{args.spring}/member/login", json={"email": email, "password": password})
    if r.status_code != 200:
        log("login 실패", f"{r.status_code} {r.text[:200]}")
        return 1
    token = r.json()["accessToken"]
    auth = {"Authorization": f"Bearer {token}"}
    log("login", "200")

    # ── ②-0 온보딩 ─────────────────────────────────────────────────────────
    # 예전에는 preferredUrl 이 없으면 세션 시작이 400 이었지만 #802 로 조건이 아니게 됐다.
    # 그래도 «온보딩을 마친 사용자» 를 E1 의 전제로 둔다(옛 서버에도 돌도록 URL 을 같이 보낸다).
    r = http.patch(f"{args.spring}/member/onboarding/{email}",
                   json={"selectedPersona": "BEGINNER", "workoutLevel": "BEGINNER",
                         "height": 175.0, "weight": 70.0,
                         "preferredUrl": "https://example.com/squat"},
                   headers=auth)
    if r.status_code != 200:
        log("온보딩 실패", f"{r.status_code} {r.text[:200]}")
        return 1
    log("온보딩", "200")

    # ── ② 세션 시작 (여기서 Spring → AI gRPC StartAnalysis 가 일어난다) ──────
    session_req = {"exerciseId": args.exercise_id, "depthMode": args.depth_mode.upper()}
    if args.target_reps_per_set is not None:
        session_req["targetRepsPerSet"] = args.target_reps_per_set
    r = http.post(f"{args.spring}/exercises/sessions", json=session_req, headers=auth)
    if r.status_code not in (200, 202):
        log("세션 시작 실패", f"{r.status_code} {r.text[:200]}")
        return 1
    session_body = r.json()
    session_id = session_body["sessionId"]
    # 세션 고정 라우팅(docs/decisions/ai-channel-pool-hardening.md) — Spring 이 이 세션을
    # 처리할 AI 워커를 여기서 이미 정해서 돌려준다. nginx-ai(conf.d/default.conf)는
    # X-AI-Worker 헤더로만 그 워커에 보낸다 — 헤더가 없으면 무조건 worker 0 이라, 세션이
    # 다른 워커에 있으면 그 프로세스는 이 session_id 를 몰라 SESSION_NOT_FOUND 를 낸다.
    ai_worker = str(session_body.get("aiWorkerIndex", 0))
    # 세션 소유권 검증값 (#187 안 (d)) — 이 응답으로만 나온다. /pose 에 안 실으면 AI 가
    # "소유권 대조 실패"로 프레임을 버리는데, 그 응답이 일부러 SESSION_NOT_FOUND 와
    # 똑같은 모양이라(session 열거 방지) 겉으로는 "배정이 안 끝났다"와 구분이 안 된다.
    session_nonce = session_body.get("sessionNonce")
    log("세션 시작", f"{r.status_code} sessionId={session_id} aiWorker={ai_worker} "
                  f"targetRepsPerSet={session_body.get('targetRepsPerSet')} targetSets={session_body.get('targetSets')}")

    # CLI 자체가 예외로 끝나더라도 AI 검출기 lease 를 남기지 않는다. 이전에는 출력 인코딩
    # 오류 하나로 세션이 정리되지 않아 같은 워커의 다음 E1 이 풀 소진으로 실패했다.
    cleanup = {"needed": True}

    def _end_session_on_exit() -> None:
        if not cleanup["needed"]:
            return
        try:
            http.patch(f"{args.spring}/sessions/{session_id}/end", headers=auth, timeout=10.0)
        except Exception as exc:  # 종료 중에는 원래 실패 원인을 가리지 않는다.
            log("세션 자동 정리 실패", str(exc)[:160])

    atexit.register(_end_session_on_exit)

    # ── ②-1 AI 세션 배정 대기 ───────────────────────────────────────────────
    # 세션 시작은 202 다 — Spring 이 받았다는 뜻이지 AI 가 배정을 끝냈다는 뜻이 아니다.
    # 배정 전에 프레임을 보내면 AI 는 200 + success=false 로 답한다("배정된 분석기가 없습니다").
    # 🔴 status 만 보면 정상으로 보인다. #196 이 지적한 함정이 정확히 이것이고, 이 드라이버도
    #    처음엔 여기 걸려 28프레임을 헛보냈다.
    ai_headers = {"X-AI-Worker": ai_worker}

    # ── ③ 프레임 유입 ───────────────────────────────────────────────────────
    if args.landmarks:
        intake = _drive_landmarks(args, http, session_id, session_nonce, ai_headers)
    else:
        intake = _drive_video(args, http, session_id, session_nonce, ai_headers)
    if intake is None:
        return 1
    sent, detected, judged, max_rep = (intake[k] for k in ("sent", "detected", "judged", "max_rep"))
    complete_coaching, partial_coaching = intake["complete_coaching"], intake["partial_coaching"]
    skipped_msgs = intake["skipped"]

    # 「검출 N/N」이 아니라 «판정에 들어간 프레임» 을 따로 센다 — 가시성 미달·속도 상한 프레임은
    # landmarks 는 들어 있고 angles 가 없다. 둘을 같은 숫자로 세면 #196 처럼 오독한다.
    log("프레임 유입", f"전송 {sent} · 랜드마크 {detected} · 판정에 들어감 {judged} · rep {max_rep}회")
    log("자세 안내", f"완료 {complete_coaching}건 · 깊이 미확인 {partial_coaching}건")
    for reason, n in skipped_msgs.items():
        log("  스킵", f"{n}회 — {reason}")
    # 페이싱을 넣은 뒤에도 이게 0 이 아니면 «영상» 이 아니라 «드라이버» 가 원인이다 — 판정
    # 프레임을 잘라먹은 채 rep 을 읽으면 #714 의 오귀속이 그대로 되풀이된다.
    if skipped_msgs.get(PoseSkipReason.RATE_LIMITED.value):
        log("  ⚠️ RATE_LIMITED", f"--fps {args.fps:g} 의 간격이 AI 유입 상한보다 짧다 — fps 를 낮춰서 다시")

    # ── ④ 세션 종료 ─────────────────────────────────────────────────────────
    r = http.patch(f"{args.spring}/sessions/{session_id}/end", headers=auth)
    log("세션 종료", f"{r.status_code}")
    if r.status_code != 200:
        return 1
    cleanup["needed"] = False

    # ── ⑤ 리포트 ────────────────────────────────────────────────────────────
    # 종료 PATCH 는 «클라가 끝냈다» 까지다. 리포트는 그 뒤 아웃박스 → AI → CompleteAnalysis
    # 콜백 → precomputeReport 로 만들어지므로 시차가 있다. 즉시 조회하면 404 다.
    # 그 사슬이 도는지가 E1 의 뒷구간이므로 기다려서 확인한다.
    report = None
    for attempt in range(20):
        r = http.get(f"{args.spring}/reports/session/{session_id}", headers=auth)
        if r.status_code == 200:
            report = r.json()
            log("리포트", f"200 (종료 후 {attempt + 1}초)")
            break
        time.sleep(1.0)
    if report is None:
        log("리포트 미생성", "20초 기다려도 404 — 종료 통보→AI→CompleteAnalysis 사슬이 안 돌았다")
        return 1
    for key in ("totalReps", "avgSyncRate", "workoutMinutes", "caloriesBurned"):
        print(f"        {key:<18} {report.get(key)}")
    worst = report.get("worstSection") or {}
    print(f"        worstSection       rep={worst.get('repNumber')} reason={worst.get('reason')}")
    print(f"        repTrend           {len(report.get('repTrend') or [])}건")
    depth = report.get("squatDepthAnalysis") or {}
    if depth:
        print(f"        squatDepthAnalysis mode={depth.get('depthMode')} "
              f"score={depth.get('depthScore')} grade={depth.get('depthGrade')}")
        for line in depth.get("narrative") or []:
            print(f"          - {line}")
    # 2026-10-05: 런지 깊이·체간 기울기·보폭 카드도 같이 본다 — 시연 전 «새 채점이 리포트까지 나오는가»
    extra_blocks = {
        "lungeDepthAnalysis": ("depthScore", "depthGrade"),
        "squatTrunkLeanAnalysis": ("tiltScore", "tiltGrade"),
        "lungeTrunkLeanAnalysis": ("tiltScore", "tiltGrade"),
        "lungeStepLengthAnalysis": ("stepScore", "stepGrade"),
    }
    present_blocks = []
    for name, (score_key, grade_key) in extra_blocks.items():
        block = report.get(name)
        if block:
            present_blocks.append(name)
            print(f"        {name} score={block.get(score_key)} grade={block.get(grade_key)}")
            for line in block.get("narrative") or []:
                print(f"          - {line}")
    # 세트(V26) — Spring 이 pose_data 의 rep 집계를 ceil(rep/T) 로 묶은 것. 세트 도입 전 세션은 [].
    details = report.get("syncRateDetails") or []
    print(f"        setInfo            {details[0].get('setInfo') if details else None}")
    for st in report.get("sets") or []:
        print(f"        set {st.get('setNo')}              reps={st.get('reps')} avgSync={st.get('avgSyncRate')} "
              f"t={st.get('startedSec')}~{st.get('endedSec')}s")

    # ── 판정 ────────────────────────────────────────────────────────────────
    # 200 을 세지 않는다. #196 은 «전 구간 200 인데 전부 0» 이었다.
    problems = []
    if max_rep == 0:
        problems.append("AI 가 rep 을 한 번도 완성하지 못했다 (영상이 못 쓰는 것이거나 #217)")
    if args.expected_reps is not None and max_rep != args.expected_reps:
        problems.append(f"검출 {max_rep}회가 사람 기준 {args.expected_reps}회와 다르다")
    if args.expect_complete_coaching and complete_coaching != max_rep:
        problems.append(f"완료 안내 {complete_coaching}건이 완료 횟수 {max_rep}회와 다르다")
    if not report.get("totalReps"):
        problems.append("리포트 totalReps 가 0 이다 (rep→콜백→적재 구간이 안 돌았다)")
    # 런지(exercise-id 2)는 횟수만 측정해 avgSyncRate 가 의도적으로 비어 있다(V22 repetition_only).
    if args.exercise_id == 1 and not report.get("avgSyncRate"):
        problems.append("avgSyncRate 가 0 이다 (정답지가 비었을 수 있다 — #192)")
    expected_blocks = (["squatTrunkLeanAnalysis"] if args.exercise_id == 1
                       else ["lungeDepthAnalysis", "lungeTrunkLeanAnalysis", "lungeStepLengthAnalysis"])
    for name in expected_blocks:
        if name not in present_blocks:
            problems.append(f"리포트에 {name} 가 없다 (배관이 안 돌았거나 해당 데이터가 비었다)")
    if args.expected_depth_score_min is not None:
        if not depth:
            problems.append("리포트에 squatDepthAnalysis 가 없다 (스쿼트가 아니거나 깊이 데이터 없음)")
        elif (depth.get("depthScore") or 0) < args.expected_depth_score_min:
            problems.append(
                f"깊이 점수 {depth.get('depthScore')}가 기대 최소값 {args.expected_depth_score_min} 미만이다")
    if args.expected_depth_grade is not None and depth.get("depthGrade") != args.expected_depth_grade:
        problems.append(f"깊이 등급 {depth.get('depthGrade')}가 기대값 {args.expected_depth_grade}와 다르다")

    print()
    if problems:
        log("판정", "🔴 E1 미통과")
        for x in problems:
            print(f"        - {x}")
        return 1
    log("판정", "✅ E1 통과 — 배관과 내용이 함께 돌았다")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
