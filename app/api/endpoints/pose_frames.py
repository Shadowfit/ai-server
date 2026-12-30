"""좌표 입력 API — `POST /pose/frames` (2026-12-10, ADR-0014 1단계). 2026-12-20 부터 **유일한 프레임 경로**다.

폰(웹은 브라우저)이 MediaPipe 를 돌려 관절 좌표만 묶어 보낸다. 서버는 사진 디코딩·추론 없이 분석기로 판정한다.
설계: docs/decisions/on-device-landmarks-input-design.md §2~§7.

예전 사진 경로(`POST /pose`, 2026-12-20 삭제)와 다른 것:
- 한 요청에 프레임 1~10장 → 분석기를 장마다 부르고, 응답은 묶음 안 사건(rep 완성·미인정·코칭)을 **일어난 순서대로** 담는다.
- 시각은 **촬영 시각**(t_ms)이다. 서버 도착 간격은 판정에 안 쓴다 — 묶음으로 몰려 오므로 동작과 무관하다.
- 도착 간격 상한(`MIN_FRAME_INTERVAL_SEC` 0.3)은 안 건다 — 묶음 안 간격은 ~67ms 라 전부 잘린다. 대신 촬영 간격 하한(20ms)과
  서버 도착 기준 초당 수락 장수 상한(남용 방어)을 둔다.
- 검출기를 안 쓴다 — 관문은 registry 조회와 nonce 대조로 충분하다. (사진 경로 시절의 세션별 검출기 풀은 2026-12-20 같이 걷어냈다.)

같은 것: nonce 대조(첫 줄에서), «세션 없음» 과 같은 거절 모양, 세션 락 범위(묶음 전체를 한 번), 대상 연속성 검사,
Spring 전송(`frame_common.finish_rep`)·미인정 기록 — 락 밖에서, 묶음 처리가 끝난 뒤 순서대로.
"""

import logging
import time
from dataclasses import dataclass, field

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.api.endpoints.frame_common import (
    _landmarks_to_json,
    _owns_session,
    _rejected_count,
    _report_rejected_attempt,
    finish_rep,
)
from app.core.analyzer_registry import ExerciseRule, get_rule
from app.grpc.session_state import PerRepFrame, get_registry
from app.models.pose import (
    FRAMES_BODY_LIMIT_BYTES,
    FrameEvent,
    FrameSkip,
    PoseFramesRequest,
    PoseFramesResponse,
    PoseSkipReason,
    SquatProgress,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/pose", tags=["포즈 감지"])

# 촬영 간격 하한(§3) — 50fps 초과는 폰 카메라가 낼 수 없는 값이다.
MIN_CAPTURE_GAP_MS = 20
# 남용 방어(§4) — 서버 도착 시각 기준 창 안의 수락 장수. 15fps 로 3~5장씩 보내면 창당 30장이고, 지연 뒤 몰려 와도
# 넘지 않게 창을 2초로 잡았다. 판정 상수가 아니다.
DEVICE_RATE_WINDOW_SEC = 2.0
DEVICE_RATE_MAX_FRAMES = 60
# 빈 구간으로 셀 촬영 간격(#643). 앱은 사람이 없어도 프레임을 보내므로(NO_POSE) 정상 간격은 1/fps — 가장 느린 좌표 모드(5fps)도
# 200ms 다. 1초를 넘게 비면 묶음이 여럿 빠졌거나 앱이 멈췄던 것이다. 1초 아래(15fps 묶음 하나 ≈ 0.4초)는 안 센다 — rep 판정이
# 프레임 여럿의 중복으로 흡수하는 크기라(ai-frame-path-backpressure.md 갈림길 D), 세어도 판단이 안 바뀐다. 판정 상수가 아니라 세는 기준이다.
DEVICE_GAP_MS = 1000
# 화면비가 이만큼 넘게 바뀌면 다른 화면으로 본다 — 같은 화면도 반올림으로 조금은 흔들린다.
_ASPECT_TOLERANCE = 0.02

_TARGET_CHANGED_MESSAGE = "다른 사람이 감지됐어요. 화면에 한 명만 서서 다시 준비해주세요."
_NO_POSE_MESSAGE = "전신을 찾을 수 없습니다. 원위치에서 다시 준비해주세요."


def _session_not_found(session_id: int) -> PoseFramesResponse:
    """«세션 없음» — 소유권 실패·미시작·입력 방식 섞기가 전부 이 모양이어야 한다(#187·#605)."""
    return PoseFramesResponse(
        success=False,
        skip_reason=PoseSkipReason.SESSION_NOT_FOUND,
        message=f"세션 {session_id}가 시작되지 않았습니다 (StartAnalysis 먼저 호출 필요)",
    )


@dataclass
class _PendingRep:
    rep_event: object
    frames: list[PerRepFrame]
    # 앱에 나갈 REP_COMPLETED 사건 — 자세 결함 유형은 락 밖(finish_rep)에서 정해져 응답 직전에 채운다.
    event: FrameEvent


@dataclass
class _BatchOutcome:
    accepted: int = 0
    skipped: list[FrameSkip] = field(default_factory=list)
    events: list[FrameEvent] = field(default_factory=list)
    # 락 밖에서 순서대로 처리할 것 — ("rejected", attempt, frame) 또는 ("rep", _PendingRep)
    after_lock: list[tuple] = field(default_factory=list)


def _invalidate_attempt(state, message: str) -> None:
    """진행 중 시도 무효화 — 사진 경로의 NO_POSE·TARGET_CHANGED 처리와 같다. 완성된 횟수는 보존한다."""
    if state.lunge_state is not None:
        state.lunge_state.invalidate(message)
    if state.squat_counter is not None:
        # 사람을 놓친 경우는 사진 경로와 같은 기본 안내를 쓴다(squat_counter.invalidate 기본값).
        if message == _NO_POSE_MESSAGE:
            state.squat_counter.invalidate()
        else:
            state.squat_counter.invalidate(message)
    if state.cycle_state is not None:
        state.cycle_state.invalidate()
    state.current_rep_frames.clear()


def _lose_person(state, timestamp_sec: float) -> None:
    """사람을 못 찾은 장. 스쿼트는 잠깐이면 회차를 지킨다(SquatCounter.lose).

    지키는 동안은 연속성 검사의 기준도 남긴다 — 놓친 사이 다른 사람이 들어왔으면 다음 장에서 TARGET_CHANGED 로 버려진다.
    """
    if state.squat_counter is not None and state.squat_counter.lose(timestamp_sec):
        return
    _invalidate_attempt(state, _NO_POSE_MESSAGE)
    state.target_continuity.reset()


def _within_rate(state, now: float) -> bool:
    if state.device_window_start_mono is None or now - state.device_window_start_mono >= DEVICE_RATE_WINDOW_SEC:
        state.device_window_start_mono = now
        state.device_window_count = 0
    if state.device_window_count >= DEVICE_RATE_MAX_FRAMES:
        state.dropped_frame_count += 1
        return False
    state.device_window_count += 1
    return True


def _note_clock(state, t_ms: int, now: float) -> None:
    """시계 어긋남 기록(§3·§7) — 촬영 경과가 도착 경과보다 얼마나 앞섰나. 판정은 막지 않는다."""
    if state.device_first_arrival_mono is None:
        state.device_first_arrival_mono = now
        return
    lead = (t_ms - state.device_t0_ms) / 1000 - (now - state.device_first_arrival_mono)
    if lead > state.device_clock_lead_max_sec:
        state.device_clock_lead_max_sec = round(lead, 3)


# 재부착 뒤 첫 묶음의 촬영 시각이 옛 시계에서 이만큼 넘게 벗어나면 시계가 바뀐 것으로 본다.
# 10초(2026-12-27 사용자 확정). 앱이 다시 보내는 묶음·쌓아 둔 프레임은 5초 안쪽이라(resend.ts 2초, 버퍼 약 3초)
# 그보다 넉넉해야 같은 시계의 늦은 묶음을 새 시계로 잘못 보고 두 번 세지 않는다. 이보다 적게 뒤로 간 새 시계는 그 차이만큼(최대
# 10초) OUT_OF_ORDER 로 버려진 뒤 저절로 이어진다.
CLOCK_CHANGE_TOLERANCE_SEC = 10.0
_CLOCK_CHANGED_MESSAGE = "운동을 다시 이어요. 원위치에서 다시 준비해주세요."


def _check_clock_after_reattach(state, first_t_ms: int, now: float) -> None:
    """상태가 살아 있는 채 재부착된 뒤 첫 묶음 — 촬영 시계가 바뀌었으면 기준을 새로 잡는다(설계 §5).

    안 잡으면 새 시계가 작을 때는 모든 좌표가 OUT_OF_ORDER 로 버려지고, 훨씬 클 때는 timestamp_sec 이 튀어 Spring 이 거절한다.
    횟수와 분석기의 시각 단조성은 지킨다: 새 0 은 «마지막 좌표 + 그 뒤 도착까지 흐른 시간» 이다. 진행 중이던 시도만 버린다.
    옛 시계보다 «앞서되 도착 경과보다는 뒤» 인 것은 그대로 둔다 — 끊기기 전에 찍어 둔 묶음이 늦게 온 모양이다.
    """
    state.device_clock_check = False
    if state.device_last_t_ms is None:
        return
    waited = max(0.001, now - state.device_last_arrival_mono)
    moved = (first_t_ms - state.device_last_t_ms) / 1000
    if -CLOCK_CHANGE_TOLERANCE_SEC <= moved <= waited + CLOCK_CHANGE_TOLERANCE_SEC:
        return
    last_sec = state.elapsed_offset_sec + (state.device_last_t_ms - state.device_t0_ms) / 1000
    state.elapsed_offset_sec = round(last_sec + waited, 3)
    state.device_t0_ms = state.device_last_t_ms = state.device_aspect_ratio = None
    state.device_first_arrival_mono = None
    state.target_continuity.reset()
    _invalidate_attempt(state, _CLOCK_CHANGED_MESSAGE)
    logger.info("세션 %s — 재부착 뒤 촬영 시계가 바뀌었다(%.1f초 차이). %.1f초부터 이어서 센다",
                state.session_id, moved, state.elapsed_offset_sec)


def _process_batch(state, rule: ExerciseRule, req: PoseFramesRequest, now: float) -> _BatchOutcome:
    """묶음을 한 장씩 분석기에 넣는다. 🔴 호출부가 `state.state_lock` 을 쥔 채로 부른다."""
    out = _BatchOutcome()
    aspect = req.image_aspect_ratio
    if state.device_clock_check:
        _check_clock_after_reattach(state, req.frames[0].t_ms, now)

    for frame_in in req.frames:
        t_ms = frame_in.t_ms
        if state.received_max_t_ms is None or t_ms > state.received_max_t_ms:
            state.received_max_t_ms = t_ms
            state.received_frame_count += 1

        # ── 시각 규칙(§3) — 어기면 그 프레임만 건너뛰고 묶음 나머지는 계속 ──
        if state.device_last_t_ms is not None:
            if t_ms <= state.device_last_t_ms:
                out.skipped.append(FrameSkip(t_ms=t_ms, reason=PoseSkipReason.OUT_OF_ORDER))
                continue
            if t_ms - state.device_last_t_ms < MIN_CAPTURE_GAP_MS:
                out.skipped.append(FrameSkip(t_ms=t_ms, reason=PoseSkipReason.TOO_DENSE))
                continue
        if state.device_aspect_ratio is not None and abs(aspect - state.device_aspect_ratio) > _ASPECT_TOLERANCE:
            out.skipped.append(FrameSkip(t_ms=t_ms, reason=PoseSkipReason.ASPECT_CHANGED))
            continue

        if state.device_t0_ms is None:
            state.device_t0_ms = t_ms
            state.device_aspect_ratio = aspect
            # 리포트 시각의 기준점 — 사진 경로의 «첫 수락 프레임 도착 = 0» 과 같은 뜻(elapsed_sec).
            state.first_frame_mono = now
        elif t_ms - state.device_last_t_ms > DEVICE_GAP_MS:
            state.device_gap_count += 1
            state.device_gap_total_ms += t_ms - state.device_last_t_ms
        state.device_last_t_ms = t_ms
        state.device_last_arrival_mono = now
        _note_clock(state, t_ms, now)

        timestamp_sec = round(state.elapsed_offset_sec + (t_ms - state.device_t0_ms) / 1000, 3)
        landmarks = frame_in.landmarks()
        if landmarks is None:
            # 사람을 못 찾았다. 수락 수에는 안 넣는다(사진 경로도 accept 전에 반환).
            _lose_person(state, timestamp_sec)
            out.skipped.append(FrameSkip(t_ms=t_ms, reason=PoseSkipReason.NO_POSE))
            continue

        if not _within_rate(state, now):
            out.skipped.append(FrameSkip(t_ms=t_ms, reason=PoseSkipReason.RATE_LIMITED))
            continue
        state.accepted_frame_count += 1

        if not state.target_continuity.check(landmarks, aspect):
            state.target_change_count += 1
            _invalidate_attempt(state, _TARGET_CHANGED_MESSAGE)
            out.skipped.append(FrameSkip(t_ms=t_ms, reason=PoseSkipReason.TARGET_CHANGED))
            continue

        angles, smoothed_knee_angle, rep_event, torso_tilt_deg, stagger_ratio = rule.analyzer.process_frame(
            state, landmarks, timestamp_sec=timestamp_sec, image_aspect_ratio=aspect,
        )

        coaching = state.squat_counter.coaching_event if state.squat_counter is not None else None
        rejected_attempt = state.pending_rejected_attempt
        state.pending_rejected_attempt = None

        if angles is None:
            state.visibility_skip_count += 1
            out.skipped.append(FrameSkip(t_ms=t_ms, reason=PoseSkipReason.LOW_VISIBILITY))
            continue

        frame = PerRepFrame(
            timestamp_sec=timestamp_sec,
            joint_coordinates=_landmarks_to_json(landmarks),
            angles=angles,
            smoothed_knee_angle=smoothed_knee_angle,  # type: ignore[arg-type]
            landmarks=landmarks,
            torso_tilt_deg=torso_tilt_deg,
            stagger_ratio=stagger_ratio,
        )
        state.current_rep_frames.append(frame)
        out.accepted += 1

        if coaching:
            out.events.append(FrameEvent(t_ms=t_ms, type="COACHING", message=coaching))
        if rejected_attempt is not None:
            out.events.append(FrameEvent(t_ms=t_ms, type="REJECTED", reason=rejected_attempt.reason,
                                         rep_count=state.rep_count))
            out.after_lock.append(("rejected", rejected_attempt, frame))
        if rep_event is not None:
            # 스냅샷 직후 버퍼를 비운다 — 묶음의 다음 프레임은 다음 rep 의 것이다.
            snapshot = list(state.current_rep_frames)
            state.current_rep_frames.clear()
            completed = FrameEvent(
                t_ms=t_ms, type="REP_COMPLETED", rep_count=state.rep_count,
                sync_rate=rep_event.sync_rate if rule.scores_sync else None,
                message=rep_event.feedback_message,
                go_deeper=getattr(rep_event, "go_deeper", False),  # 횟수만 세는 종목의 사건에는 없는 필드다
            )
            out.events.append(completed)
            out.after_lock.append(("rep", _PendingRep(rep_event, snapshot, completed)))
    return out


@router.post("/frames", response_model=PoseFramesResponse)
def detect_pose_frames(req: PoseFramesRequest, request: Request) -> PoseFramesResponse | JSONResponse:
    """좌표 묶음 → 판정. `def` 인 이유는 `/pose` 와 같다 — Spring 콜백 gRPC 가 동기 블로킹이라 threadpool 에서 돈다."""
    now = time.monotonic()

    # 본문 상한(§2) — 사진 경로의 20MB 상한은 이 경로에 안 맞는다. 10장이면 15KB 안쪽이다.
    length = request.headers.get("content-length")
    if length is not None and length.isdigit() and int(length) > FRAMES_BODY_LIMIT_BYTES:
        return JSONResponse(status_code=413, content={"detail": "본문이 너무 큽니다"})

    # 🔴 nonce 대조가 첫 줄이다 — 디코딩이 없으니 값싼 것부터 볼 것도 없이 바로 본다.
    state = get_registry().get(req.session_id)
    if state is None or not _owns_session(state, req.session_nonce):
        if state is not None:
            logger.warning("세션 %s 소유권 대조 실패 — 좌표 묶음을 버린다 (#187). 응답은 «세션 없음» 과 같다",
                           req.session_id)
        return _session_not_found(req.session_id)

    rule = get_rule(state.exercise_type)
    if rule is None:
        return PoseFramesResponse(success=False, skip_reason=PoseSkipReason.UNSUPPORTED_EXERCISE,
                                  message=f"미지원 운동: {state.exercise_type}")

    with state.state_lock:
        # 입력 방식 고정(§5) — 사진으로 시작한 세션에 좌표가 오면 거절한다.
        if state.input_source is None:
            state.input_source = "device"
            state.pose_model = req.pose_model
            logger.info("세션 %s 좌표 입력으로 시작 (pose_model=%s)", req.session_id, req.pose_model)
        elif state.input_source != "device":
            logger.warning("세션 %s 는 %s 입력으로 시작했다 — 좌표 묶음을 거절한다 (§5)",
                           req.session_id, state.input_source)
            return _session_not_found(req.session_id)

        out = _process_batch(state, rule, req, now)
        rep_count = state.rep_count
        rejected_count = _rejected_count(state)
        squat_progress = (
            SquatProgress(stage=state.squat_counter.stage, guidance=state.squat_counter.guidance)
            if state.squat_counter is not None else None
        )
        lunge_progress = state.lunge_state.progress() if state.lunge_state is not None else None

    # 락 밖 — Spring 전송은 묶음 안에서 일어난 순서대로.
    last_sync_rate = None
    for item in out.after_lock:
        if item[0] == "rejected":
            _, attempt, frame = item
            _report_rejected_attempt(state.session_id, attempt, frame)
        else:
            pending = item[1]
            pending.event.feedback_type = finish_rep(state, pending.rep_event, pending.frames)
            if rule.scores_sync:
                last_sync_rate = pending.rep_event.sync_rate

    return PoseFramesResponse(
        accepted=out.accepted,
        skipped=out.skipped,
        events=out.events,
        rep_count=rep_count,
        rejected_count=rejected_count,
        squat=squat_progress,
        lunge=lunge_progress,
        sync_rate=last_sync_rate,
    )
