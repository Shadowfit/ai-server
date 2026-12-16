"""좌표 입력 API — `POST /pose/frames` (2026-12-10, ADR-0014 1단계).

폰이 MediaPipe 를 돌려 관절 좌표만 묶어 보낸다. 서버는 사진 디코딩·추론 없이 **사진 경로와 같은 분석기**로 판정한다.
설계: docs/decisions/on-device-landmarks-input-design.md §2~§7.

사진 경로(`pose.py`)와 다른 것:
- 한 요청에 프레임 1~10장 → 분석기를 장마다 부르고, 응답은 묶음 안 사건(rep 완성·미인정·코칭)을 **일어난 순서대로** 담는다.
- 시각은 **촬영 시각**(t_ms)이다. 서버 도착 간격은 판정에 안 쓴다 — 묶음으로 몰려 오므로 동작과 무관하다.
- 도착 간격 상한(`MIN_FRAME_INTERVAL_SEC` 0.3)은 안 건다 — 묶음 안 간격은 ~67ms 라 전부 잘린다. 대신 촬영 간격 하한(20ms)과
  서버 도착 기준 초당 수락 장수 상한(남용 방어)을 둔다.
- 검출기 풀(`lease_detector`)을 안 쓴다 — 관문은 registry 조회와 nonce 대조로 충분하다. StartAnalysis 가 입력 방식을
  모르고 잡아 둔 풀 자리는 **첫 묶음에서 돌려준다**(`release_unused_seat`) — 안 그러면 좌표 세션도 «검출기 1개 = 98.7MB» 공식에
  묶여 동시 세션 상한이 사진 경로와 같아진다(2026-12-16).

같은 것: nonce 대조(첫 줄에서), «세션 없음» 과 같은 거절 모양, 세션 락 범위(묶음 전체를 한 번), 대상 연속성 검사,
Spring 전송(`pose.finish_rep`)·미인정 기록 — 락 밖에서, 묶음 처리가 끝난 뒤 순서대로.
"""

import logging
import time
from dataclasses import dataclass, field

from fastapi import APIRouter, Request
from fastapi.responses import ORJSONResponse

from app.api.endpoints.pose import (
    _landmarks_to_json,
    _owns_session,
    _rejected_count,
    _report_rejected_attempt,
    finish_rep,
)
from app.core.analyzer_registry import get_analyzer
from app.core.mediapipe_detector import release_unused_seat
from app.core.lunge_analyzer import StreamingLungeAnalyzer
from app.core.squat_analyzer import StreamingSquatAnalyzer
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

router = APIRouter(prefix="/pose", tags=["포즈 감지"], default_response_class=ORJSONResponse)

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
    state.current_rep_frames.clear()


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


def _process_batch(state, analyzer, req: PoseFramesRequest, now: float) -> _BatchOutcome:
    """묶음을 한 장씩 분석기에 넣는다. 🔴 호출부가 `state.state_lock` 을 쥔 채로 부른다."""
    out = _BatchOutcome()
    aspect = req.image_aspect_ratio

    for frame_in in req.frames:
        t_ms = frame_in.t_ms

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
        _note_clock(state, t_ms, now)

        landmarks = frame_in.landmarks()
        if landmarks is None:
            # 사람을 못 찾았다 — 사진 경로의 NO_POSE 와 같다. 수락 수에는 안 넣는다(사진 경로도 accept 전에 반환).
            _invalidate_attempt(state, _NO_POSE_MESSAGE)
            state.target_continuity.reset()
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

        timestamp_sec = round(state.elapsed_offset_sec + (t_ms - state.device_t0_ms) / 1000, 3)
        if isinstance(analyzer, (StreamingLungeAnalyzer, StreamingSquatAnalyzer)):
            angles, smoothed_knee_angle, rep_event, torso_tilt_deg, stagger_ratio = analyzer.process_frame(
                state, landmarks, timestamp_sec=timestamp_sec, image_aspect_ratio=aspect,
            )
        else:
            angles, smoothed_knee_angle, rep_event = analyzer.process_frame(state, landmarks)
            torso_tilt_deg = stagger_ratio = None

        coaching = (state.squat_counter.coaching_event
                    if state.exercise_type == "squat" and state.squat_counter is not None else None)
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
            smoothed_knee_angle=smoothed_knee_angle,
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
            # 스냅샷 직후 버퍼를 비운다 — 묶음의 다음 프레임은 다음 rep 의 것이다(finish_rep 의 buffer_cleared).
            snapshot = list(state.current_rep_frames)
            state.current_rep_frames.clear()
            out.events.append(FrameEvent(
                t_ms=t_ms, type="REP_COMPLETED", rep_count=state.rep_count,
                sync_rate=rep_event.sync_rate if state.exercise_type != "lunge" else None,
                message=rep_event.feedback_message,
            ))
            out.after_lock.append(("rep", _PendingRep(rep_event, snapshot)))
    return out


@router.post("/frames", response_model=PoseFramesResponse)
def detect_pose_frames(req: PoseFramesRequest, request: Request) -> PoseFramesResponse:
    """좌표 묶음 → 판정. `def` 인 이유는 `/pose` 와 같다 — Spring 콜백 gRPC 가 동기 블로킹이라 threadpool 에서 돈다."""
    now = time.monotonic()

    # 본문 상한(§2) — 사진 경로의 20MB 상한은 이 경로에 안 맞는다. 10장이면 15KB 안쪽이다.
    length = request.headers.get("content-length")
    if length is not None and length.isdigit() and int(length) > FRAMES_BODY_LIMIT_BYTES:
        return ORJSONResponse(status_code=413, content={"detail": "본문이 너무 큽니다"})

    # 🔴 nonce 대조가 첫 줄이다 — 디코딩이 없으니 값싼 것부터 볼 것도 없이 바로 본다.
    state = get_registry().get(req.session_id)
    if state is None or not _owns_session(state, req.session_nonce):
        if state is not None:
            logger.warning("세션 %s 소유권 대조 실패 — 좌표 묶음을 버린다 (#187). 응답은 «세션 없음» 과 같다",
                           req.session_id)
        return _session_not_found(req.session_id)

    analyzer = get_analyzer(state.exercise_type)
    if analyzer is None:
        return PoseFramesResponse(success=False, skip_reason=PoseSkipReason.UNSUPPORTED_EXERCISE,
                                  message=f"미지원 운동: {state.exercise_type}")

    started_now = False
    with state.state_lock:
        # 입력 방식 고정(§5) — 사진으로 시작한 세션에 좌표가 오면 거절한다.
        if state.input_source is None:
            state.input_source = "device"
            state.pose_model = req.pose_model
            started_now = True
            logger.info("세션 %s 좌표 입력으로 시작 (pose_model=%s)", req.session_id, req.pose_model)
        elif state.input_source != "device":
            logger.warning("세션 %s 는 %s 입력으로 시작했다 — 좌표 묶음을 거절한다 (§5)",
                           req.session_id, state.input_source)
            return _session_not_found(req.session_id)

        out = _process_batch(state, analyzer, req, now)
        rep_count = state.rep_count
        rejected_count = _rejected_count(state)
        squat_progress = (
            SquatProgress(stage=state.squat_counter.stage, guidance=state.squat_counter.guidance)
            if state.exercise_type == "squat" and state.squat_counter is not None else None
        )
        lunge_progress = state.lunge_state.progress() if state.lunge_state is not None else None

    # 좌표 세션은 검출기가 필요 없다 — StartAnalysis 가 잡아 둔 자리를 놓는다(세션 락 밖에서: 풀 락과 순서를 엮지 않는다).
    if started_now and release_unused_seat(req.session_id):
        logger.info("세션 %s 좌표 입력 — 검출기 풀 자리를 돌려줬다", req.session_id)

    # 락 밖 — Spring 전송은 묶음 안에서 일어난 순서대로.
    last_sync_rate = None
    for item in out.after_lock:
        if item[0] == "rejected":
            _, attempt, frame = item
            _report_rejected_attempt(state.session_id, attempt, frame)
        else:
            pending = item[1]
            finish_rep(state, pending.rep_event, pending.frames, buffer_cleared=True)
            if state.exercise_type != "lunge":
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
