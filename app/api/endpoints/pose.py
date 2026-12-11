"""실시간 포즈 감지 API.

session_id가 함께 오면 누적 분석 + rep 감지를 수행하고,
rep 1회가 완성될 때마다 Spring에 PoseData 묶음을 콜백한다.
스쿼트의 «미인정 시도»(내려갔다 올라왔지만 인정되지 않은 시도)는 1건씩 요약해 SaveRejectedAttempt 로 남긴다(2026-10-21).
"""

import logging
import secrets
import time

import cv2
import orjson

from fastapi import APIRouter
from fastapi.responses import ORJSONResponse

import exercise_pb2
from app.config import settings
from app.core.analyzer_registry import get_analyzer
from app.core.lunge_analyzer import StreamingLungeAnalyzer, lunge_geometry
from app.core.angle_calculator import extract_angles
from app.core.mediapipe_detector import get_detector, lease_detector
from app.core.squat_analyzer import StreamingSquatAnalyzer, _torso_tilt_degrees
from app.grpc import spring_client
from app.grpc.correlation import wrap as correlation_wrap
from app.grpc.session_sender import get_session_sender
from app.grpc.session_state import (
    MIN_FRAME_INTERVAL_SEC,
    PerRepFrame,
    accept_frame,
    elapsed_sec,
    get_registry,
)
from app.models.pose import Landmark, PoseRequest, PoseResponse, PoseSkipReason, SquatProgress
from app.observability import frame_path, frame_stage
from app.utils.image_utils import base64_to_image

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/pose", tags=["포즈 감지"], default_response_class=ORJSONResponse)

# 분석기 레지스트리는 app.core.analyzer_registry 로 옮겼다(이슈 #147). gRPC servicer 도 같은
# 표를 봐야 하는데, 그게 HTTP 엔드포인트 모듈에 있으면 참조 방향이 거꾸로가 된다.

# BACK_BENT(#193·#228) 판정 컷. squat_analyzer.analyze_squat_frames:228 의 기존 mean_torso 컷과
# 같은 값이다 — 새 임계값이 아니라 배치(영상 업로드) 경로가 이미 쓰는 "과도한 전방 기울임"
# 판정을 스트리밍 경로에 재사용한다. 정답지 대비 상대 판정이 아니라 절대값인 것은 의도적인
# 축소다(feedback-type-detector.md 의 "정답지 대비" 설계와는 다르다) — 판정 자체는
# squat_analyzer.py·exercise_servicer.py를 안 건드리고 이 파일 안에서 끝낸다(SessionState에
# pending_feedback_events 버퍼 하나는 재전송 때문에 추가돼 있다, 아래 flush_pending_feedback).
# 값이 어긋나면(둘 중 하나만 바뀌면) 두 경로가 다른 기준으로 "등 굽음"을 판정하게 된다는
# 뜻이니 같이 바꿀 것.
_BACK_BENT_TILT_THRESHOLD = 35.0


def _landmarks_to_json(landmarks: list[Landmark], image_aspect_ratio: float | None = None) -> str:
    """랜드마크 → joint_coordinates JSON. image_aspect_ratio 를 주면 맨 뒤에 index=-1 표식 항목으로 싣는다.

    기준 좌표(exercise_references)는 정규화 좌표만 저장돼 «어떤 비율의 영상에서 찍혔는지» 를 잃는다. 그러면
    각도를 2D 로 바로 재는 지금 방식에서 기준(가로 4:3)과 사용자(세로 9:16)의 x 축 눈금이 달라 자세가 같아도
    각도가 어긋난다. 표식은 _parse_reference_poses 가 읽고 각도 계산에서 뺀다. 사용자 프레임(pose_data)에는
    싣지 않는다 — Spring 이 그 JSON 을 그대로 리포트 그림에 쓴다.
    """
    items = [
        {"index": lm.index, "x": lm.x, "y": lm.y, "z": lm.z, "visibility": lm.visibility}
        for lm in landmarks
    ]
    if image_aspect_ratio is not None and image_aspect_ratio > 0:
        items.append({"index": -1, "x": 0.0, "y": 0.0, "z": 0.0, "visibility": 0.0,
                      "image_aspect_ratio": round(float(image_aspect_ratio), 4)})
    return orjson.dumps(items).decode()


def _rejected_count(state) -> int:
    """응답의 rejected_count — 스쿼트 세션의 미인정 시도 수. 런지 등은 미인정 개념이 없어 0 이다(2026-10-21)."""
    return state.rejected_count if state.exercise_type == "squat" else 0


def _send_later(session_id: int, fn, /, *args, **kwargs) -> None:
    """Spring 전송 하나를 그 세션 전송 큐 끝에 세운다(#676). 상관 ID 를 이어 붙인다 — 큐 스레드는 이 요청의 ContextVar 를
    물려받지 않아서, 안 감싸면 전송 로그가 그 rep 을 끝낸 요청과 안 이어진다."""
    get_session_sender().submit(session_id, correlation_wrap(lambda: fn(*args, **kwargs)))


def _report_rejected_attempt(session_id: int, attempt, terminal_frame: PerRepFrame) -> None:
    """미인정 시도 1건을 Spring 에 남긴다 (`SaveRejectedAttempt`, 2026-10-21). **세션 락 밖에서** 부른다.

    보내기는 응답 뒤로 미룬다 — 세션별 전송 큐에 세운다(#676, app/grpc/session_sender.py). 이 응답이 «미인정» 소리를 부른다.

    무릎각·체간·시각·좌표는 그 시도에서 가장 깊이 앉은 프레임(squat_analyzer.RejectedAttemptEvent.deepest_frame)
    에서 꺼낸다. 시도 프레임이 버퍼에 하나도 없었으면(시도 도중 발목 튐 등으로 비워진 드문 경우) 그 시도를 끝낸
    프레임(다시 선 프레임)으로 대신한다 — 번호를 비우면 화면의 «미인정 M회» 와 리포트의 행 수가 어긋나서다.
    pose_data 배치·피드백 배치·completed_reps 는 건드리지 않는다 — 미인정은 횟수와 CompleteAnalysis 합계 밖이다.
    """
    deepest = attempt.deepest_frame if attempt.deepest_frame is not None else terminal_frame
    _send_later(
        session_id,
        spring_client.send_rejected_attempt,
        session_id=session_id,
        attempt_number=attempt.attempt_number,
        reason=attempt.reason,
        sync_rate=attempt.sync_rate,
        # PoseDataRequest.smoothed_knee_angle 과 같은 정의(좌우 평균 무릎각의 평활값)
        min_knee_angle=deepest.smoothed_knee_angle,
        torso_tilt_deg=deepest.torso_tilt_deg or 0.0,
        timestamp_sec=deepest.timestamp_sec,
        joint_coordinates=deepest.joint_coordinates,
    )
    logger.info(
        "세션 %s 미인정 시도 %d (%s, sync_rate=%.2f, 최저 무릎 %.1f°)",
        session_id, attempt.attempt_number, attempt.reason, attempt.sync_rate,
        deepest.smoothed_knee_angle,
    )


def flush_pending_feedback(state) -> None:
    """`state.pending_feedback_events`를 오래된 것부터 1건씩 Spring에 보낸다.

    (#193 재전송, `docs/decisions/feedback-batch-retransmission.md` §7)

    한 번에 1건만 보내는 이유: `FeedbackBatchOutcome`은 배치 전체에 대해서만 나온다. batch를
    항상 1로 고정하면 "이 배치 안에서 어느 건이 무효인가"를 가릴 필요 자체가 없어진다 —
    방금 보낸 그 1건이 곧 거절당한 그 건이다.

    호출자(`pose.py`의 rep 완성 분기, `exercise_servicer.py`의 `StopAnalysis`)가 락 밖에서
    불러야 한다 — 매 시도가 gRPC 호출이라 락 안에서 돌리면 그 세션의 다음 프레임이 막힌다.
    """
    while state.pending_feedback_events:
        event = state.pending_feedback_events[0]
        outcome, _ = spring_client.report_feedback_batch(
            state.session_id,
            1,      # set_no — BT-NONE 호환 고정값. 세트 경계 개념이 아직 없다
            False,  # is_final — Spring 이 현재 안 읽는 필드(ExerciseGrpcService.reportFeedbackBatch)
            [event],
        )
        if outcome == spring_client.FeedbackBatchOutcome.OK:
            state.pending_feedback_events.pop(0)
            continue
        if outcome == spring_client.FeedbackBatchOutcome.SESSION_GONE:
            # 재시도해도 세션은 안 돌아온다 — 버퍼째 버린다.
            state.pending_feedback_events.clear()
            return
        if outcome == spring_client.FeedbackBatchOutcome.INVALID:
            # 우리 쪽 값 오류다. 같은 값을 또 보내도 똑같이 거절당하니 이 1건만 버리고 다음으로.
            state.pending_feedback_events.pop(0)
            continue
        # TRANSIENT — 버퍼는 유지하고 이번엔 여기서 그만 시도한다. 다음 rep 완성(또는
        # StopAnalysis의 마지막 flush)때 이 건부터 다시 시도된다.
        return


# 응답 생성 방식(팔). `ai-process-ceiling-cause.md` §11 — 기본은 현행(`model`)이다.
#
# 🔴 `response_model` 은 **데코레이터 시점에 굳는다.** 그래서 런타임 분기가 아니라 여기서
#    한 번 고른다 — 기동 후에는 못 바꾼다(판마다 재기동하는 rig 구조와 맞는다).
_RESPONSE_MODE = settings.RESPONSE_MODE
_RESPONSE_MODEL = PoseResponse if _RESPONSE_MODE == "model" else None

# 널 핸들러 팔. 🔴 기동 시 한 번 굳힌다 — 요청마다 settings 를 읽으면 그 조회 자체가
# 재려는 구간 안에 들어간다(`_RESPONSE_MODE` 와 같은 이유).
_NULL_HANDLER = settings.POSE_NULL_HANDLER
# 같은 이유로 기동 시 굳힌다 (config.POSE_ALLOW_STATELESS 주석).
_ALLOW_STATELESS = settings.POSE_ALLOW_STATELESS


@router.post("", response_model=_RESPONSE_MODEL)
def detect_pose(req: PoseRequest):
    """반환 시각을 **한 자리에서** 찍기 위한 얇은 껍질.

    🔑 여기서 값을 돌려주는 순간 **threadpool 스레드가 반납되고, 그 뒤는 이벤트 루프**다
    (FastAPI 의 응답 직렬화). 그 경계를 안 찍으면 `post` 가 «앱 후처리» 와 «루프 직렬화» 를
    한 칸에 담아, 후보 ㄴ(단일 이벤트 루프)과 ㄷ(스레드풀 상한)이 안 갈린다
    (`docs/decisions/ai-process-ceiling-cause.md` §2-4).

    🔴 `try/finally` 인 이유 — 본문에 return 이 넷이고 예외 경로도 있다. 어느 쪽으로 끝나도
    스레드는 반납되므로 **짝이 맞아야 한다.**
    ⚠️ 계측이 꺼져 있으면 `mark_handler_out()` 은 즉시 반환한다(다른 `mark_*` 와 같다).
    """
    try:
        if _NULL_HANDLER:
            # 🔑 `mark_handler_in()` 은 **찍는다.** 널 팔에서 빼려는 것은 «계산» 이지
            #    «수신 경로» 가 아니다 — 이 표지가 없으면 `wait`(도착 → 워커에 실림)가
            #    통째로 사라지는데, 그게 이 팔에서 가장 보고 싶은 값이다(§4 wait 22.0%).
            frame_path.mark_handler_in()
            # 🔬 널 핸들러 팔 (`per-process-ceiling-cause.md` 축 3). 본문은 **이미 받았고**
            #    Pydantic 검증까지 끝났다 — 여기서 끊으면 그 뒤(디코딩·추론·분석·콜백)가
            #    통째로 빠진다. 「파이썬 계산을 다 빼도 프로세스당 천장이 남는가」가 질문이다.
            #    ⚠️ `mark_decoded()` 아래 표지는 **안 찍는다** — 안 한 일을 0ms 로 남기면
            #       구간 표가 「빨랐다」로 읽힌다. 빠진 구간은 비어 있어야 한다.
            return PoseResponse(
                success=False,
                skip_reason=PoseSkipReason.NULL_HANDLER,
                message="널 핸들러 팔 — 측정용",
            )
        result = _detect_pose(req)
        if _RESPONSE_MODE == "model":
            return result
        # 🔴 여기부터는 **측정용 팔**이다. `model_dump()` 를 핸들러 안에서 부르므로 그 몫이
        #    루프가 아니라 **이 스레드**에서 나간다 — `post_loop` 가 줄고 `post_app` 이
        #    그만큼 느는지가 §11 의 검산이다. «비용이 사라진 것» 으로 읽으면 안 된다.
        payload = result.model_dump(mode="json")
        if _RESPONSE_MODE == "dict":
            return payload
        return ORJSONResponse(content=payload)
    finally:
        frame_path.mark_handler_out()


def _session_not_found(req: PoseRequest) -> PoseResponse:
    """«세션 없음» 응답 — 소유권 실패·미시작·배정 없음이 전부 이 모양이어야 한다(#187 안 (d), #605)."""
    return PoseResponse(
        success=False,
        skip_reason=PoseSkipReason.SESSION_NOT_FOUND,
        message=f"세션 {req.session_id}가 시작되지 않았습니다 (StartAnalysis 먼저 호출 필요)",
    )


def _owns_session(state, presented: str | None) -> bool:
    """요청이 이 세션의 주인인가 — 세션 비밀값(session_nonce) 대조 (#187 안 (d)).

    공개 토큰을 없앤 뒤(B-4) `/pose` 를 지키는 것은 이 대조 **하나**다. session_id 는 순차 정수라
    추측되므로, 값을 몰라도 되는 분기는 남기지 않는다:

    - 세션에 보관값이 없으면(None) **거절한다.** 예전에는 통과였다 — V8 이전 옛 세션을 재부착할 때를
      위한 호환이었는데, 그런 세션은 타임아웃으로 이미 걷혔고 Spring 은 새 세션마다 값을 발급한다
      (`SessionService`). 공개 토큰이 있을 때도 그 토큰은 번들에서 꺼낼 수 있었으니, 이 분기는
      «session_id 만 맞히면 남의 세션에 프레임을 꽂는» 길이었다.
    - 요청이 값을 안 보냈거나 틀리면 거절한다. 두 경우는 같은 응답이다 — 구분하면 «이 세션은
      nonce 를 요구한다» 는 사실이 새어 나간다.

    비교는 상수 시간(`secrets.compare_digest`). 값은 절대 로그에 남기지 않는다.
    """
    expected = state.session_nonce
    if not expected or not presented:
        return False
    return secrets.compare_digest(presented, expected)


def _authorize_frame(req: PoseRequest) -> PoseResponse | None:
    """디코딩 전에 거를 수 있는 것을 거른다. 통과면 None, 아니면 돌려줄 응답.

    여기서 보는 것은 **값싼 것만**이다 — registry 조회와 문자열 비교. 이미지는 건드리지 않는다.
    """
    if req.session_id is None:
        if _ALLOW_STATELESS:
            return None
        # 로그를 남기지 않는다 — 이 갈래는 반복 호출이 곧 공격 형태라, 매번 찍으면 로그가 증폭기가 된다.
        return PoseResponse(
            success=False,
            skip_reason=PoseSkipReason.SESSION_NOT_FOUND,
            message="session_id 가 필요합니다 (세션 시작 후 호출)",
        )

    state = get_registry().get(req.session_id)
    if state is None:
        return _session_not_found(req)

    # 세션 소유권 대조 (#187 안 (d)) — 상세 근거는 _owns_session.
    if not _owns_session(state, req.session_nonce):
        # 값은 절대 로그에 남기지 않는다 — 남기면 로그를 읽는 사람이 그 세션의 소유자가 된다.
        logger.warning(
            "세션 %s 소유권 대조 실패 — 디코딩 전에 프레임을 버린다 (#187). 응답은 «세션 없음» 과 같다",
            req.session_id,
        )
        return _session_not_found(req)
    # 입력 방식 고정 (온디바이스 설계 §5) — 좌표로 시작한 세션에 사진이 오면 거절한다. 응답은 «세션 없음» 과 같다.
    if state.input_source not in (None, "server"):
        logger.warning("세션 %s 는 %s 입력으로 시작했다 — 사진 프레임을 거절한다 (§5)", req.session_id, state.input_source)
        return _session_not_found(req)
    return None


def _detect_pose(req: PoseRequest):
    """Base64 이미지 → 관절 감지 + (선택) 세션 누적 분석.

    MediaPipe 추론, OpenCV 변환, Spring 콜백 gRPC가 모두 동기 블로킹이라
    `async def`로 두면 이벤트 루프를 점유해 다른 요청을 굶긴다. FastAPI는
    `def` 핸들러를 자동으로 threadpool에서 실행하므로 그대로 두면 된다.
    """
    # 유입 «도착» 시각. 반드시 디코딩·추론 **앞** 에서 찍는다 — 뒤에서 찍으면 상한이 재는 것이
    # 클라 전송 간격이 아니라 MediaPipe 추론까지 끝난 완료 간격이 된다. 그 경우 프레임당 처리가
    # 상한(300ms)을 넘는 기기에서는 클라가 아무리 빨리 보내도 전부 수락되고, 이 상한이 막으려던
    # rep 소실이 그대로 재발한다. `test_frame_rate_limit` 의 핸들러 회귀 테스트가 이 순서를 고정한다.
    received_at = time.monotonic()
    # 여기가 «워커에 실린» 순간이다. 요청 도착과의 차(`wait`)가 §12 가 물은 값이고, 계측이
    # 꺼져 있으면 이 호출들은 전부 즉시 반환한다(decisions/ai-receive-path-scaling.md §12).
    frame_path.mark_handler_in()
    t_handler_in = time.perf_counter()  # 상시 구간 지표(frame_stage) — frame_path 와 별개로 항상 찍는다

    # 🔴 소유권 대조는 디코딩·추론 **앞** 이다 (보안 점검 2026-12-02). 예전에는 맨 뒤에서 했다 —
    #    그러면 거절될 프레임도 디코딩과 MediaPipe 추론을 다 받았고, 그 추론이 **피해자 세션의
    #    검출기**(세션 전용, #164)에서 돌아 추적 상태를 건드렸다. 토큰은 앱 번들에서 꺼낼 수 있으니
    #    «거절은 되지만 비용은 다 치르는» 경로가 곧 과부하 경로였다.
    rejected = _authorize_frame(req)
    if rejected is not None:
        return rejected

    image_bgr = base64_to_image(req.image)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    frame_path.mark_decoded()

    # 세션이 있으면 «그 세션 전용» 검출기를 쓴다(#164). 스레드 로컬이면 요청이 아무 스레드나
    # 집어가면서 직전에 본 다른 세션 때문에 트래킹이 깨진다 — 실사용 3fps 에서 검출률 손실
    # 41~63%p (loadtest/results/thread-collision-2026-08-11/).
    # with 블록은 세션 락이다. 클라 백프레셔가 없어 같은 세션 프레임이 겹칠 수 있는데,
    # 겹쳐서 같은 PoseDetector 를 동시에 부르면 지금보다 나쁘다.
    lease = lease_detector(req.session_id)
    if lease is None:
        # 풀에 자리가 없다 = 세션이 시작되지 않았거나 상한에 걸렸다.
        #
        # 🔴 응답은 아래 `state is None` 분기와 **똑같아야 한다** (#187 안 (d), #605).
        #    이 게이트는 registry 검사보다 먼저 도니, 여기서 구분되는 응답을 내면 그 원칙이
        #    두 번째 게이트에서만 지켜지고 첫 번째 게이트에서는 session_id 를 훑어 "지금 배정된
        #    분석기가 있는 세션"(≈ 진행 중)을 열거할 수 있게 된다 — #605 가 실제로 재현했다.
        #    구분은 서버 로그에만 남긴다.
        logger.warning(
            "세션 %s 에 배정된 분석기가 없다 (풀 상한 또는 미시작) — 응답은 «세션 없음» 과 같다 (#605)",
            req.session_id,
        )
        return PoseResponse(
            success=False,
            skip_reason=PoseSkipReason.SESSION_NOT_FOUND,
            message=f"세션 {req.session_id}가 시작되지 않았습니다 (StartAnalysis 먼저 호출 필요)",
        )
    with lease as detector:
        # 리스 획득까지가 후보 2순위(검출기 획득 경로, §10-2)다. 추론과 갈라서 잰다 —
        # 합쳐 재면 「추론이 비싸다」로 읽히고 그건 R6 가 이미 반증한 답이다.
        frame_path.mark_leased()
        t_leased = time.perf_counter()
        landmarks = detector.detect(image_rgb)
    frame_path.mark_inferred()
    frame_stage.record(t_handler_in, t_leased, time.perf_counter())
    image_aspect = image_rgb.shape[1] / image_rgb.shape[0]

    if not landmarks:
        # Only the owner may invalidate an in-flight repetition.
        missing_state = get_registry().get(req.session_id) if req.session_id is not None else None
        if (missing_state is not None and missing_state.exercise_type in ("lunge", "squat")
                and _owns_session(missing_state, req.session_nonce)):
            with missing_state.state_lock:
                if missing_state.lunge_state is not None:
                    missing_state.lunge_state.invalidate("전신을 찾을 수 없습니다. 원위치에서 다시 준비해주세요.")
                    missing_state.current_rep_frames.clear()
                if missing_state.squat_counter is not None:
                    missing_state.squat_counter.invalidate()
                    missing_state.current_rep_frames.clear()
                missing_state.target_continuity.reset()
        return PoseResponse(
            success=False,
            skip_reason=PoseSkipReason.NO_POSE,
            message="포즈를 감지할 수 없습니다",
        )

    # 세션 미지정 — 기존 stateless 동작 (각도만 반환)
    if req.session_id is None:
        if req.exercise_type == "lunge":
            try:
                _, _, angles = lunge_geometry(landmarks, image_rgb.shape[1] / image_rgb.shape[0])
            except ValueError:
                return PoseResponse(success=False, skip_reason=PoseSkipReason.LOW_VISIBILITY)
            return PoseResponse(success=True, landmarks=landmarks, image_aspect_ratio=image_aspect, angles=angles)
        angles = extract_angles(landmarks, req.exercise_type, image_aspect)
        return PoseResponse(success=True, landmarks=landmarks, image_aspect_ratio=image_aspect, angles=angles)

    state = get_registry().get(req.session_id)
    if state is None:
        return PoseResponse(
            success=False,
            skip_reason=PoseSkipReason.SESSION_NOT_FOUND,
            message=f"세션 {req.session_id}가 시작되지 않았습니다 (StartAnalysis 먼저 호출 필요)",
        )

    # 세션 소유권 재확인 (이슈 #187 안 (d)) — 판정은 _owns_session.
    #
    # 🔴 **거절 응답이 «세션 없음» 과 같은 모양이어야 한다.** 여기서 «세션은 있는데 네 것이
    #    아니다» 라고 답하면, 공격자가 session_id 를 훑어 **살아있는 세션을 열거**할 수 있다 —
    #    막으려던 것의 절반을 응답으로 되돌려주는 셈이다. 구분은 서버 로그에만 남긴다.
    #
    # ⚠️ 같은 대조를 _authorize_frame 이 디코딩 앞에서 이미 했다. 여기 남긴 것은 **추론하는 동안**
    #    세션이 지워졌다 다시 만들어지는(재부착) 경우를 위한 재확인이고, 값싸서 두 번 해도 된다.
    if not _owns_session(state, req.session_nonce):
        # 값은 절대 로그에 남기지 않는다 — 남기면 로그를 읽는 사람이 그 세션의 소유자가 된다.
        logger.warning(
            "세션 %s 소유권 대조 실패 — 프레임을 버린다 (#187). 응답은 «세션 없음» 과 같다",
            req.session_id,
        )
        return PoseResponse(
            success=False,
            skip_reason=PoseSkipReason.SESSION_NOT_FOUND,
            message=f"세션 {req.session_id}가 시작되지 않았습니다 (StartAnalysis 먼저 호출 필요)",
        )

    analyzer = get_analyzer(state.exercise_type)
    if analyzer is None:
        return PoseResponse(
            success=False,
            skip_reason=PoseSkipReason.UNSUPPORTED_EXERCISE,
            message=f"미지원 운동: {state.exercise_type}",
        )

    # 유입 속도 상한 (#143 ㄱ-2) 판정부터 rep 버퍼 조작까지 한 락으로 묶는다(#162). 세션당
    # 하나뿐인 락이라 다른 세션과는 안 걸리고, 같은 세션 동시 요청만 직렬화한다 — MediaPipe
    # 추론(위에서 이미 끝남)은 락 밖이라 무거운 계산은 안 묶인다. gRPC 콜백(Spring 전송)도
    # 락 밖에서 돈다 — 네트워크 호출을 락 안에 두면 그 세션의 다음 프레임이 그동안 전부 막힌다.
    with state.state_lock:
        # 상태머신에 넣기 **전** 에 자른다 — 판정 상수가 전부 프레임 개수라, 클라가 빨라지면
        # 실효 시간이 짧아져 정상 rep 이 «휴식» 으로 버려진다.
        #
        # 랜드마크는 그대로 돌려준다. 여기서 막는 것은 «판정에 들어가는 프레임» 이지 클라의
        # 스켈레톤 오버레이가 아니다. 즉 화면은 클라가 보내는 속도 그대로 부드럽고, 판정만
        # 상한을 탄다. MediaPipe 추론 자체를 아끼는 것은 별건이다(#92) — 그건 유입 «양» 의
        # 문제이고 여기는 «속도» 다.
        if state.input_source is None:
            state.input_source = "server"
        elif state.input_source != "server":
            # 추론 도중 좌표 경로가 먼저 세션을 잡은 드문 경우 — 위 _authorize_frame 과 같은 거절.
            return _session_not_found(req)
        if not accept_frame(state, received_at):
            if state.dropped_frame_count == 1:
                # 세션당 한 번만 남긴다. 드롭은 매 프레임 일어날 수 있어서 그대로 두면 로그가
                # 잠긴다. 누적 수치는 StopAnalysis 의 요약 로그가 담당한다.
                logger.warning(
                    "[#143] 프레임 유입이 상한(%.0fms)을 넘어 초과분을 드롭한다 (session=%s). "
                    "클라 전송 간격이 규약(exercise.tsx intervalMs=330)보다 빨라졌다는 뜻이다 — "
                    "판정이 빠른 입력에서 맞는지는 아직 안 쟀다(온디바이스 설계 §10).",
                    MIN_FRAME_INTERVAL_SEC * 1000,
                    req.session_id,
                )
            # 🔴 success=False 다 (이슈 #267). 이건 서버가 «의도적으로» 자른 것이라 세션이
            # 건강해도 나오지만, 그래도 **판정에는 안 들어갔다.** «정상 동작인가» 는
            # skip_reason 이 답한다. landmarks 는 그대로 채운다 — 막는 것은 판정이지 클라의
            # 스켈레톤 오버레이가 아니다.
            return PoseResponse(
                success=False,
                skip_reason=PoseSkipReason.RATE_LIMITED,
                landmarks=landmarks,
                image_aspect_ratio=image_aspect,
                message="유입 속도 상한 초과 — 분석 스킵",
                rep_count=state.rep_count,
                rejected_count=_rejected_count(state),
            )

        # 대상 연속성 (2026-12-10, 온디바이스 설계 §11) — 직전 판정 프레임과 몸통이 순간이동했으면 다른
        # 사람(또는 거울 속 모습)으로 보고 이 프레임을 버린다. 진행 중 시도는 NO_POSE 와 같이 무효화한다 —
        # 두 사람의 동작이 이어 붙어 rep 하나로 세지는 것을 막는다. 완성된 횟수는 건드리지 않는다.
        if not state.target_continuity.check(landmarks, image_aspect):
            state.target_change_count += 1
            if state.target_change_count == 1:
                logger.warning("[§11] 대상이 바뀐 것으로 보이는 프레임 — 진행 중 시도 무효화 (session=%s)",
                               req.session_id)
            if state.lunge_state is not None:
                state.lunge_state.invalidate("다른 사람이 감지됐어요. 화면에 한 명만 서서 다시 준비해주세요.")
            if state.squat_counter is not None:
                state.squat_counter.invalidate("다른 사람이 감지됐어요. 화면에 한 명만 서서 다시 준비해주세요.")
            state.current_rep_frames.clear()
            return PoseResponse(
                success=False,
                skip_reason=PoseSkipReason.TARGET_CHANGED,
                landmarks=landmarks,
                image_aspect_ratio=image_aspect,
                message="대상이 바뀐 것으로 보여 분석 스킵",
                rep_count=state.rep_count,
                rejected_count=_rejected_count(state),
            )

        if isinstance(analyzer, (StreamingLungeAnalyzer, StreamingSquatAnalyzer)):
            angles, smoothed_knee_angle, rep_event, torso_tilt_deg, stagger_ratio = analyzer.process_frame(
                state, landmarks, timestamp_sec=received_at,
                image_aspect_ratio=image_rgb.shape[1] / image_rgb.shape[0],
            )
        else:
            angles, smoothed_knee_angle, rep_event = analyzer.process_frame(state, landmarks)
            torso_tilt_deg = None
            stagger_ratio = None
        lunge_progress = state.lunge_state.progress() if state.lunge_state is not None else None
        # 앱이 «준비됐는지/지금 뭘 해야 하는지»를 화면에 보여주도록 스쿼트 단계와 안내를 같이 싣는다.
        squat_progress = (
            SquatProgress(stage=state.squat_counter.stage, guidance=state.squat_counter.guidance)
            if state.exercise_type == "squat" and state.squat_counter is not None else None
        )
        coaching_message = (state.squat_counter.coaching_event
                            if state.exercise_type == "squat" and state.squat_counter is not None
                            else None)
        # 미인정 시도 (2026-10-21, 스쿼트) — 이번 프레임에서 났으면 분석기가 상태에 올려 둔 요약을 꺼내고 비운다
        # (비워야 같은 시도가 두 번 나가지 않는다). Spring 전송은 아래 락 밖에서 한다.
        rejected_attempt = state.pending_rejected_attempt
        state.pending_rejected_attempt = None
        rejected_reason = rejected_attempt.reason if rejected_attempt is not None else None

        if angles is None:
            # visibility 부족 — 프레임 스킵. 🔴 success=False 다 (이슈 #267).
            #
            # 이 자리가 #196 통주행이 속은 바로 그 자리다 — landmarks 는 들어 있어서 «검출
            # 30/31» 로 세면 정상으로 보이는데, 판정에 들어간 프레임은 0 이었다. 하체가
            # 프레임 밖이면 계속 이 갈래로 떨어지고 리포트가 전 필드 0 으로 끝난다.
            # (미인정은 이 갈래와 겹치지 않는다 — 스쿼트 분석기는 관측값이 있으면 늘 각도를 내고, 미인정은 관측값이
            # 있는 프레임에서만 난다. 그래서 위에서 꺼낸 rejected_attempt 는 여기서 항상 None 이다.)
            state.visibility_skip_count += 1
            return PoseResponse(
                success=False,
                skip_reason=PoseSkipReason.LOW_VISIBILITY,
                landmarks=landmarks,
                image_aspect_ratio=image_aspect,
                message="가시성 부족으로 분석 스킵",
                rep_count=state.rep_count,
                rejected_count=_rejected_count(state),
                lunge=lunge_progress,
                squat=squat_progress,
            )

        # 프레임 시각은 **서버가 만든다** (이슈 #156). 예전에는 두 갈래였고 둘 다 틀렸다:
        #   req.timestamp_sec       클라의 Date.now()/1000 = epoch. 리포트 시각이
        #                           "29770991:08" 이 됐다
        #   float(state.frame_index) 누락 시 fallback. 개수가 초 자리에 들어가 3fps 면
        #                           정확히 3배로 «그럴듯하게» 틀렸다 — epoch 보다 오히려 나빴다
        # 이제 origin 이 하나다. req.timestamp_sec 은 더 읽지 않는다.
        frame = PerRepFrame(
            timestamp_sec=elapsed_sec(state, received_at),
            joint_coordinates=_landmarks_to_json(landmarks),
            angles=angles,
            smoothed_knee_angle=smoothed_knee_angle,
            landmarks=landmarks,
            torso_tilt_deg=torso_tilt_deg,
            stagger_ratio=stagger_ratio,
        )
        state.current_rep_frames.append(frame)

        if rep_event is None:
            # 응답은 락 안에서 만든다(rep_count·rejected_count 를 이 프레임의 판정 직후 값으로). 미인정 전송이 락 밖에서
            # 끝난 뒤 돌려준다.
            no_rep_response = PoseResponse(
                success=True,
                landmarks=landmarks,
                image_aspect_ratio=image_aspect,
                angles=angles,
                rep_count=state.rep_count,
                rejected_count=_rejected_count(state),
                rejected_reason=rejected_reason,
                lunge=lunge_progress,
                squat=squat_progress,
                message=coaching_message,
            )
        else:
            # rep 완성 — Spring 전송·로컬 요약에 쓸 프레임을 **한 번만** 스냅샷한다. 락을 풀고
            # gRPC 콜백을 부른 뒤 다시 잡아 completed_reps 에 넣을 때 current_rep_frames 를 다시
            # 읽으면, 그 사이 끼어든 다음 요청이 버퍼에 새 프레임을 넣어 두 기록(Spring 전송분과
            # 로컬 completed_reps)이 서로 달라질 수 있다 — 스냅샷 하나를 양쪽에 같이 쓴다.
            rep_frames_snapshot = list(state.current_rep_frames)
            if state.exercise_type == "lunge":
                # 다음 런지가 콜백 대기 중 시작돼도 새 프레임을 지우지 않도록 분리한다.
                state.current_rep_frames.clear()

    # 락 밖 — 미인정 시도 기록(gRPC). pose 배치와 같은 이유로 세션 락을 쥔 채 네트워크를 타지 않는다.
    # 미인정과 rep 완성은 한 프레임에서 같이 나지 않는다(SquatCounter 가 둘 중 하나만 낸다).
    if rejected_attempt is not None:
        _report_rejected_attempt(state.session_id, rejected_attempt, frame)

    if rep_event is None:
        return no_rep_response

    finish_rep(state, rep_event, rep_frames_snapshot)

    return PoseResponse(
        success=True,
        landmarks=landmarks,
        image_aspect_ratio=image_aspect,
        angles=angles,
        rep_count=state.rep_count,
        rejected_count=_rejected_count(state),
        rep_completed=True,
        sync_rate=rep_event.sync_rate if state.exercise_type != "lunge" else None,
        lunge=lunge_progress,
        squat=squat_progress,
        message=coaching_message,
    )


def finish_rep(state, rep_event, rep_frames_snapshot: list[PerRepFrame], *, buffer_cleared: bool = False) -> None:
    """rep 완성 뒤처리 — Spring 전송·BACK_BENT·재전송·completed_reps. **세션 락 밖에서** 부른다.

    사진 경로(`/pose`)와 좌표 경로(`/pose/frames`, 2026-12-10)가 같이 쓴다 — 두 경로가 Spring 에 보내는 내용이
    갈리지 않게 한 곳에 둔다. 버퍼 정리 규칙: 런지는 호출부가 스냅샷 직후 이미 비웠고, 그 밖은 여기서 스냅샷한 만큼만
    왼쪽에서 덜어낸다. 🔴 좌표 경로는 묶음 처리 중 스냅샷 직후 버퍼를 비우고 **다음 rep 프레임을 이미 넣었으므로**
    `buffer_cleared=True` 로 불러 덜어내기를 건너뛴다 — 안 그러면 다음 rep 의 앞부분을 지운다.
    """
    # 락 밖 — Spring 전송(gRPC)은 다른 세션은 물론 이 세션의 다음 프레임도 막지 않는다.
    pose_data_list = [
        exercise_pb2.PoseDataRequest(
            timestamp_sec=f.timestamp_sec,
            joint_coordinates=f.joint_coordinates,
            sync_rate=rep_event.sync_rate,
            feedback_message=rep_event.feedback_message,
            # 재부착 시 Spring 이 MAX(rep_number) 로 rep 카운트를 복원하는 근거 (이슈 #59 2단계)
            rep_number=rep_event.rep_number,
            # sync_rate 는 rep 상수라 프레임을 구분하지 못한다. Spring 이 다운샘플에서 어느
            # 프레임을 남길지, 리포트에서 어느 프레임을 대표로 쓸지 고르는 기준이 이 값이다
            # (decisions/worst-section-rep-resolution.md §4-ㄹ). 작을수록 깊게 앉은 것.
            smoothed_knee_angle=f.smoothed_knee_angle,
            # 런지 rep_event(LungeRepEvent)에만 있는 필드다. 스쿼트의 StreamingRepEvent는
            # lead_leg가 없으므로 getattr 기본값(빈 문자열)이 그대로 나간다 — proto3 기본값과
            # 같아 구버전 계약과도 구분되지 않는다(#156 등 다른 필드와 같은 규약).
            lead_leg=getattr(rep_event, "lead_leg", "") or "",
            # 체간 기울기 점수(백엔드 TrunkLeanAnalysisCalculator, 2026-09-28)용. 스쿼트·런지
            # 공용이며 아래 BACK_BENT 실시간 판정과는 별개 경로다. None이면(landmark
            # 가시성 부족 등으로 이번 프레임에서 계산 못 함) proto3 기본값 0.0이 나가는데, 이는
            # "완전 직립"과 구분되지 않는다 — 백엔드가 이 필드를 nullable 컬럼에 그대로 못 박지
            # 않고 0.0을 유효값으로 받아들이는 이유이기도 하다(어차피 세션 내내 계산 불가능한
            # 프레임은 드물고, 드물게 섞여도 rep 평균에 0.0 하나가 끼는 정도라 왜곡이 작다).
            torso_tilt_deg=f.torso_tilt_deg or 0.0,
            # 보폭 점수(백엔드 LungeStepLengthAnalysisCalculator, 2026-09-28)용. 런지 전용 —
            # 스쿼트 프레임은 항상 None이라 proto3 기본값 0.0이 나간다. 이 계산기는 런지
            # 세션만 채점하므로(exercise_id 가드) 스쿼트 행에 0.0이 들어가도 소비되지 않는다.
            # 런지 행에서 0.0은 이론상 "발이 완전히 붙음"이지만, 그 값이면 애초에 stagger_min
            # 문턱을 못 넘어 "returning" 단계(=Spring 전송 구간)에 도달하지 못하므로 실제로는
            # 나타나지 않는다.
            stagger_ratio=f.stagger_ratio or 0.0,
        )
        for f in rep_frames_snapshot
    ]
    # 🔴 응답 뒤로 미룬다(#676). 이 함수가 끝나야 PoseResponse 가 나가고, 그 응답이 앱의 «한 번!» 소리·음성을 부른다.
    #    예전에는 여기서 기다렸다 — 평소엔 수 ms 지만 재시도가 끝까지 가면 19초 동안 소리가 안 났다. 세션 안 순서와
    #    «완료 보고 전에 다 보냄» 은 전송 큐가 지킨다(app/grpc/session_sender.py). 재시도·멱등은 전송 함수가 그대로 가진다.
    _send_later(state.session_id, spring_client.report_pose_data_batch, state.session_id, pose_data_list)

    # BACK_BENT 감지 (#193·#228). 게이트는 이미 있는 3종 심각도를 그대로 쓴다 — "자세 양호"면
    # 애초에 유형을 안 만든다(새 임계값 0개). 🔄 2026-09-03 정정: 예전엔 여기서 joint_coordinates
    # (Spring 전송용으로 dumps해 둔 JSON)를 다시 loads해서 썼다("PerRepFrame에 새 필드를 안
    # 만들기 위해서"). 그런데 이 프레임을 만들 때 이미 감지된 원본 landmarks 객체가 있는데
    # 같은 요청 안에서 그걸 문자열로 만들었다가 도로 파싱하는 왕복이라, PerRepFrame에 필드
    # 하나(landmarks)를 얹어 그 왕복 자체를 없앴다.
    if state.exercise_type == "squat" and rep_event.feedback_message != "자세 양호" and rep_frames_snapshot:
        tilts = []
        for f in rep_frames_snapshot:
            if not f.landmarks:
                continue
            lm_by_index = {lm.index: lm for lm in f.landmarks}
            tilts.append(_torso_tilt_degrees(lm_by_index))
        if tilts and (sum(tilts) / len(tilts)) > _BACK_BENT_TILT_THRESHOLD:
            state.pending_feedback_events.append(
                spring_client.PendingFeedbackEvent(
                    feedback_type="BACK_BENT",
                    rep_number=rep_event.rep_number,
                    sync_rate_at_trigger=rep_event.sync_rate,
                )
            )

    # 이번 rep에서 새로 생겼든 이전 rep에서 못 보내고 남았든, rep 완성마다 한 번 비워본다
    # (재전송, #193·docs/decisions/feedback-batch-retransmission.md §7). 같은 전송 큐에 세운다 — 위 묶음 다음에 돌고,
    # 버퍼를 비우는 스레드가 늘 하나다(종료 때의 마지막 비우기도 큐가 빈 뒤에 돈다).
    _send_later(state.session_id, flush_pending_feedback, state)

    # 누적 요약 보관 + 현재 rep 버퍼 비우기 — 다시 락을 잡는다. clear() 가 스냅샷 이후 새로
    # 들어온 프레임까지 지우면 안 되므로, 통째로 비우지 않고 스냅샷한 만큼만 왼쪽에서 덜어낸다.
    from app.grpc.session_state import CompletedRep

    with state.state_lock:
        state.completed_reps.append(
            CompletedRep(
                rep_number=rep_event.rep_number,
                sync_rate=rep_event.sync_rate,
                frames=rep_frames_snapshot,
                feedback_message=rep_event.feedback_message,
            )
        )
        if state.exercise_type != "lunge" and not buffer_cleared:
            for _ in range(len(rep_frames_snapshot)):
                if not state.current_rep_frames:
                    break
                state.current_rep_frames.popleft()

    logger.info(
        "세션 %s rep %d 완성 (sync_rate=%.2f)",
        state.session_id,
        rep_event.rep_number,
        rep_event.sync_rate,
    )
