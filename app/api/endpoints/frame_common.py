"""프레임 판정의 공용 뒷처리 — 좌표 경로(`/pose/frames`)와 gRPC servicer 가 같이 쓴다.

2026-12-20 사진 경로(`POST /pose`, 서버가 사진에서 MediaPipe 로 관절을 찾던 대체 경로)를 걷어내면서, 그 모듈(pose.py)에
있던 공용 함수를 여기로 옮겼다. 동작은 그대로다:

- 세션 소유권 대조(`_owns_session`) — `/pose/frames` 를 지키는 것은 이 대조 하나다(#187 안 (d))
- rep 완성 뒷처리(`finish_rep`) — Spring 전송·자세 결함·재전송·completed_reps
- 미인정 시도 기록(`_report_rejected_attempt`), 피드백 재전송(`flush_pending_feedback`), 좌표 JSON(`_landmarks_to_json`)

밑줄 이름은 옮기기 전 이름을 그대로 둔 것이다 — 시험·호출부가 같은 이름을 쓴다.
"""

import logging
import secrets

from pydantic_core import to_json

import exercise_pb2
from app.core.analyzer_registry import get_rule
from app.core.form_checks import is_heel_lifted, is_trunk_folded
from app.core.squat_analyzer import _torso_tilt_degrees
from app.grpc import spring_client
from app.grpc.correlation import ensure_correlation_id
from app.grpc.correlation import wrap as correlation_wrap
from app.grpc.rep_delivery import rep_delivery
from app.grpc.result_spool import get_spool
from app.grpc.session_sender import get_session_sender
from app.grpc.spring_client import pose_line
from app.grpc.session_state import PerRepFrame
from app.models.pose import Landmark, SquatDefect

logger = logging.getLogger(__name__)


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
    # NaN·무한대는 null 로 — JSON 에 없는 값이라 Spring·MySQL 이 못 읽는다.
    return to_json(items, inf_nan_mode="null").decode()


def _rejected_count(state) -> int:
    """응답의 rejected_count — 미인정 시도 수. 미인정 개념이 없는 종목은 0 이다(2026-10-21)."""
    return state.rejected_count if get_rule(state.exercise_type).counts_rejected else 0  # type: ignore[union-attr]


def _send_later(session_id: int, fn, /, *args, **kwargs) -> None:
    """Spring 전송 하나를 그 세션 전송 큐 끝에 세운다(#676). 상관 ID 를 이어 붙인다 — 큐 스레드는 이 요청의 ContextVar 를
    물려받지 않아서, 안 감싸면 전송 로그가 그 rep 을 끝낸 요청과 안 이어진다."""
    get_session_sender().submit(session_id, correlation_wrap(lambda: fn(*args, **kwargs)))


def _send_pose_batch_later(session_id: int, pose_data_list: list) -> None:
    """회차 묶음을 전송 큐에 세우고, 아직 안 끝난 묶음이 있음을 `pose_line` 에 알린다 — 완료 통보가 앞지르지 않게."""
    send = spring_client.report_pose_data_batch
    if pose_data_list:
        rep_delivery.made(session_id, pose_data_list[0].rep_number)  # 줄에서 기다리는 동안에도 «아직 못 보냄» 으로 보이게 (#1454)
    # 줄에 세우기 전에 파일로 남긴다 — 줄에서 기다리거나 재시도하는 사이 AI 가 죽어도 이 회차를 잃지 않게(app/grpc/result_spool.py).
    spool = get_spool()
    saved = None
    if spool.enabled:
        saved = spool.save_pose(
            session_id, exercise_pb2.PoseDataBatchRequest(session_id=session_id, pose_data=pose_data_list),
            ensure_correlation_id())
    args = (session_id, pose_data_list) if saved is None else (session_id, pose_data_list, saved)

    def job() -> None:
        try:
            send(*args)
        finally:
            pose_line.settle(session_id)

    pose_line.expect(session_id)
    try:
        _send_later(session_id, job)
    except Exception:
        pose_line.settle(session_id)  # 줄에 못 섰다 — job 이 돌지 않으므로 여기서 한 번만 닫는다
        raise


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

    호출자(`finish_rep` 의 전송 큐, `exercise_servicer.py`의 `StopAnalysis`)가 락 밖에서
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


def _owns_session(state, presented: str | None) -> bool:
    """요청이 이 세션의 주인인가 — 세션 비밀값(session_nonce) 대조 (#187 안 (d)).

    공개 토큰을 없앤 뒤(B-4) `/pose/frames` 를 지키는 것은 이 대조 **하나**다. session_id 는 순차 정수라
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


def finish_rep(state, rep_event, rep_frames_snapshot: list[PerRepFrame]) -> SquatDefect | None:
    """rep 완성 뒤처리 — Spring 전송·자세 결함·재전송·completed_reps. **세션 락 밖에서** 부른다.

    이 회차에서 찾은 자세 결함 유형을 돌려준다(없으면 None). 호출부가 앱 응답에 싣는다 — 리포트와 운동 중 안내가 같은 판정을 쓴다.

    프레임 버퍼는 여기서 건드리지 않는다. 호출부가 스냅샷을 뜬 직후 이미 비웠고, 지금 버퍼에 있는 것은 다음 rep 의 프레임이다.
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
    # 🔴 응답 뒤로 미룬다(#676). 이 함수가 끝나야 프레임 응답이 나가고, 그 응답이 앱의 «한 번!» 소리·음성을 부른다.
    #    예전에는 여기서 기다렸다 — 평소엔 수 ms 지만 재시도가 끝까지 가면 19초 동안 소리가 안 났다. 세션 안 순서와
    #    «완료 보고 전에 다 보냄» 은 전송 큐가 지킨다(app/grpc/session_sender.py). 재시도·멱등은 전송 함수가 그대로 가진다.
    _send_pose_batch_later(state.session_id, pose_data_list)

    # BACK_BENT 감지 (#193·#228). 게이트는 이미 있는 3종 심각도를 그대로 쓴다 — "자세 양호"면
    # 애초에 유형을 안 만든다(새 임계값 0개). 🔄 2026-09-03 정정: 예전엔 여기서 joint_coordinates
    # (Spring 전송용으로 dumps해 둔 JSON)를 다시 loads해서 썼다("PerRepFrame에 새 필드를 안
    # 만들기 위해서"). 그런데 이 프레임을 만들 때 이미 감지된 원본 landmarks 객체가 있는데
    # 같은 요청 안에서 그걸 문자열로 만들었다가 도로 파싱하는 왕복이라, PerRepFrame에 필드
    # 하나(landmarks)를 얹어 그 왕복 자체를 없앴다.
    defects: list[SquatDefect] = []
    if get_rule(state.exercise_type).detects_form_defects and rep_frames_snapshot:  # type: ignore[union-attr]
        tilts = [_torso_tilt_degrees({lm.index: lm for lm in f.landmarks}) for f in rep_frames_snapshot if f.landmarks]
        if is_trunk_folded(max((f.torso_tilt_deg or 0.0 for f in rep_frames_snapshot), default=0.0)):
            defects.append("TRUNK_FOLD")  # 상체만 접은 회차는 BACK_BENT 에도 걸린다 — 더 구체적인 쪽 하나만 남긴다
        elif rep_event.feedback_message != "자세 양호" and tilts and sum(tilts) / len(tilts) > _BACK_BENT_TILT_THRESHOLD:
            defects.append("BACK_BENT")
        # 싱크로율은 발을 보지 않으므로 «자세 양호» 여도 본다.
        if is_heel_lifted(rep_frames_snapshot, state.device_aspect_ratio or 1.0):
            defects.append("HEEL_LIFT")
    for defect in defects:
        state.pending_feedback_events.append(
            spring_client.PendingFeedbackEvent(
                feedback_type=defect,
                rep_number=rep_event.rep_number,
                sync_rate_at_trigger=rep_event.sync_rate,
            )
        )

    # 이번 rep에서 새로 생겼든 이전 rep에서 못 보내고 남았든, rep 완성마다 한 번 비워본다
    # (재전송, #193·docs/decisions/feedback-batch-retransmission.md §7). 같은 전송 큐에 세운다 — 위 묶음 다음에 돌고,
    # 버퍼를 비우는 스레드가 늘 하나다(종료 때의 마지막 비우기도 큐가 빈 뒤에 돈다).
    _send_later(state.session_id, flush_pending_feedback, state)

    # 누적 요약 보관 — 다시 락을 잡는다.
    from app.grpc.session_state import CompletedRep

    with state.state_lock:
        state.completed_reps.append(
            CompletedRep(
                rep_number=rep_event.rep_number,
                sync_rate=rep_event.sync_rate,
                feedback_message=rep_event.feedback_message,
            )
        )

    logger.info(
        "세션 %s rep %d 완성 (sync_rate=%.2f)",
        state.session_id,
        rep_event.rep_number,
        rep_event.sync_rate,
    )
    # 운동 중에는 한 회차에 하나만 말한다 — 앞에 있는 것이 먼저다. 리포트에는 모두 남는다.
    return defects[0] if defects else None
