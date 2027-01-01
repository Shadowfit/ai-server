"""Spring 백엔드로 콜백을 보내는 gRPC 클라이언트.

ExerciseServicer가 rep 완성·세션 종료 시점에 호출한다.
"""

from __future__ import annotations

import enum
import logging
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import grpc
from google.protobuf.timestamp_pb2 import Timestamp

import exercise_pb2
import exercise_pb2_grpc
from app.config import settings
from app.grpc.correlation import correlation_metadata
from app.grpc.pose_late_retry import PoseLateRetry
from app.grpc.rep_delivery import rep_delivery
from app.grpc.result_spool import get_spool
from app.observability import metrics

logger = logging.getLogger(__name__)

_channel: grpc.Channel | None = None
_stub: exercise_pb2_grpc.ExerciseServiceStub | None = None
_lock = threading.Lock()

# CompleteAnalysis 콜백이 실패하면 세션 결과가 영구 유실되므로 재시도한다.
# 즉시 재시도: 3회 시도, 시도 사이 1s → 3s 백오프. 그래도 안 되면 «느린 재시도»(#799)로 넘어가 COMPLETE_RETRY_WINDOW_SEC 동안
# COMPLETE_RETRY_INTERVAL_SEC 간격으로 타이머가 다시 보낸다. 그 창도 다 쓰면 ERROR 로그와 exhausted 지표를 남기고 포기 —
# AI 프로세스가 죽으면 메모리의 대기 결과는 사라진다. 파일로 남긴 것(app/grpc/result_spool.py)을 다음 프로세스가 이어 보낸다.
#
# 🔴 2026-08-23 정정: 여기 「총 worst-case 4초」라고 적혀 있었는데 **그건 틀린 계산이었다**
#    (#206 결함 A). 호출에 timeout 이 없어 grpc-python 기본값이 None(무한 대기)이었으므로,
#    Spring 이 hang 하면 첫 시도가 영영 안 끝나고 **재시도 루프는 한 번도 안 돈다.**
#    「결과가 영구 유실되므로 재시도한다」가 정작 그 유실 시나리오에서 발동하지 않는 구조였다.
#    이제 호출마다 데드라인을 건다(settings.BACKEND_GRPC_TIMEOUT_SECONDS, 기본 5초).
#    그래서 실제 상한은 **3 × 데드라인 + 백오프 4초 = 최대 19초**다 — 4초가 아니다.
_COMPLETE_MAX_ATTEMPTS = 3
_COMPLETE_BACKOFF_SECONDS = (1.0, 3.0)

# SavePoseDataBatch 도 실패하면 rep 하나 분량이 통째로 사라진다 (#188). 값은 위 CompleteAnalysis
# 계약을 그대로 복제한 것이다 — 유실 빈도가 미측정이라(#151) 새 숫자를 고를 근거가 없다.
# 🔴 «다시 던져도 되는 실패» 와 «영구 실패» 를 가른다 (#209 · #276 ③).
#
# 예전에는 grpc.RpcError 면 무엇이든 3회를 던졌다. 그런데 서버가 상태코드를 안 갈라줘서
# (전부 INTERNAL) 가를 방법이 없었던 것이기도 하다 — 그 절반이 2026-08-23 에 고쳐졌다.
# 이제 Spring 은 이렇게 답한다:
#   ABORTED            = 데드락 재시도 상한 소진. 잠시 뒤면 대개 성공한다 → 던진다
#   UNAVAILABLE        = 서버가 없거나 내려갔다 → 던진다
#   DEADLINE_EXCEEDED  = 예산 초과 → 던진다 (상위 예산이 있으면 그쪽이 자른다)
#   RESOURCE_EXHAUSTED = 지금은 과부하 → 던진다
#   NOT_FOUND          = 세션이 사라졌다 → **던지지 않는다.** 3회를 더 던져도 사라진 세션은 안 돌아온다
#   INVALID_ARGUMENT · FAILED_PRECONDITION · PERMISSION_DENIED · UNAUTHENTICATED = 우리 잘못 → 안 던진다
#
# 안 던지는 쪽이 중요한 이유: 영구 실패를 3회 던지면 **worst-case 4초 동안 이 워커가 붙잡히고**
# 그만큼 프레임 유입이 밀린다(아래 report_pose_data_batch 주석의 그 대가다).
_RETRYABLE_CODES = frozenset(
    {
        grpc.StatusCode.ABORTED,
        grpc.StatusCode.UNAVAILABLE,
        grpc.StatusCode.DEADLINE_EXCEEDED,
        grpc.StatusCode.RESOURCE_EXHAUSTED,
    }
)


def _is_retryable(e: grpc.RpcError) -> bool:
    """상태코드가 «다시 던져도 되는» 부류인가. 코드를 못 읽으면 보수적으로 재시도한다."""
    code = e.code() if hasattr(e, "code") else None
    if code is None:
        return True
    return code in _RETRYABLE_CODES


_POSE_BATCH_MAX_ATTEMPTS = 3
_POSE_BATCH_BACKOFF_SECONDS = (1.0, 3.0)


def auth_metadata() -> tuple[tuple[str, str], ...]:
    return (("authorization", f"Bearer {settings.INTERNAL_API_TOKEN}"),)


def call_metadata() -> tuple[tuple[str, str], ...]:
    """인증 토큰 + correlation id. Spring 쪽 서버 인터셉터가 id 를 꺼내 자기 로그에 찍는다."""
    return auth_metadata() + correlation_metadata()


def get_stub() -> exercise_pb2_grpc.ExerciseServiceStub:
    global _channel, _stub
    with _lock:
        if _stub is None:
            _channel = grpc.insecure_channel(settings.BACKEND_GRPC_ADDRESS)
            _stub = exercise_pb2_grpc.ExerciseServiceStub(_channel)
            logger.info("Spring gRPC 채널 생성: %s", settings.BACKEND_GRPC_ADDRESS)
        return _stub


def report_pose_data_batch(
    session_id: int, pose_data_list: list[exercise_pb2.PoseDataRequest], saved: Path | None = None
) -> None:
    """rep 1회 완성 시 Spring에 PoseData 묶음 전송. 실패 시 백오프로 재시도.

    재시도가 없던 동안 이 경로는 실패하면 **rep 하나 분량이 통째로 사라졌다**(#188).
    세 콜백 중 유일하게 재전송도 수신측 멱등도 없던 자리다.

    값(3회 · 1s → 3s)은 새로 정한 상수가 아니라 **같은 채널·같은 방향인 CompleteAnalysis 의
    계약을 그대로 복제**한 것이다. 유실 빈도가 아직 측정된 적이 없어(#151 — AI 계측 0줄)
    지금 새 숫자를 고르면 근거 없는 값이 된다.

    ⚠️ CompleteAnalysis 와 다른 점: 저건 **세션당 1회**지만 이건 **rep 마다** 온다. 재시도가
    끝까지 가면 worst-case 4초 동안 이 워커가 붙잡히고, 그만큼 프레임 유입이 밀린다.
    CompleteAnalysis 에는 없던 대가다 — 유입 지연이 관측되면 #206(gRPC 예산 미전파)과 묶어
    다시 본다.

    중복은 수신측이 흡수한다 — Spring 이 (session_id, rep_number, timestamp_sec, created_at)
    유니크 키로 멱등을 건다(docs/decisions/pose-batch-idempotency-implementation.md).
    재전송에도 created_at 이 같아야 하므로 그 값은 **AI 가 보내지 않고 Spring 이 세션 시작
    시각에서 가져온다** — 이 함수가 시각을 만들지 않는 것이 설계다.

    3회를 다 써도 버리지 않고 `pose_line` 에 맡겨 늦게 다시 보낸다(app/grpc/pose_late_retry.py). 이미 밀린 묶음이 있는
    세션이면 시도하지 않고 바로 그 뒤에 세운다 — 순서를 지키고, 끊긴 동안 회차마다 전송 스레드를 최대 19초씩 쥐지 않게.

    `saved` 는 이 묶음을 남겨 둔 보관 파일이다. 보냈거나 더 보내지 않기로 하면 지운다.
    """
    request = exercise_pb2.PoseDataBatchRequest(
        session_id=session_id,
        pose_data=pose_data_list,
    )

    # 메타데이터를 루프 밖에서 한 번만 만든다 — 안에서 만들면 매 attempt 마다 새 correlation id
    # 가 발급돼 같은 배치의 시도들이 서로 안 묶인다(report_complete_analysis 와 같은 이유).
    metadata = call_metadata()

    if pose_line.is_parked(session_id):
        _park_pose_batch(session_id, request, metadata, saved)
        return

    for attempt in range(1, _POSE_BATCH_MAX_ATTEMPTS + 1):
        try:
            response = get_stub().SavePoseDataBatch(
                request,
                metadata=metadata,
                timeout=settings.BACKEND_GRPC_TIMEOUT_SECONDS,
            )
            logger.info(
                "[AI → Spring] PoseData 배치 전송 (session=%s, count=%d, success=%s, attempt=%d)",
                session_id,
                len(pose_data_list),
                response.success,
                attempt,
            )
            metrics.record_callback("SavePoseDataBatch", "ok")
            _note_delivered(request)
            get_spool().remove(saved)
            return
        except grpc.RpcError as e:
            _note_failed(request, e)
            if not _is_retryable(e):
                # 영구 실패다 — 더 던져도 결과가 같고, 그동안 이 워커가 붙잡힌다 (#209 · #276 ③).
                logger.error(
                    "[AI → Spring] PoseData 배치 거절 (session=%s, code=%s) — 재시도하지 않는다: %s",
                    session_id,
                    e.code(),
                    e.details(),
                )
                metrics.record_callback("SavePoseDataBatch", "rejected")
                get_spool().remove(saved)
                return
            if attempt == _POSE_BATCH_MAX_ATTEMPTS:
                logger.warning(
                    "[AI → Spring] PoseData 배치 즉시 재시도 소진 (session=%s, count=%d, %d회 시도): %s",
                    session_id,
                    len(pose_data_list),
                    attempt,
                    e.details(),
                )
                _park_pose_batch(session_id, request, metadata, saved)
                return
            backoff = _POSE_BATCH_BACKOFF_SECONDS[attempt - 1]
            logger.warning(
                "[AI → Spring] PoseData 배치 전송 실패 (session=%s, attempt=%d) — %.1fs 후 재시도: %s",
                session_id,
                attempt,
                backoff,
                e.details(),
            )
            metrics.record_callback("SavePoseDataBatch", "retried")
            time.sleep(backoff)


# 이 코드들은 Spring 의 답을 받지 못했을 때 난다(연결 실패·시간 초과·취소). 나머지는 Spring 이 답을 낸 것으로 본다.
_NO_ANSWER_CODES = frozenset({
    grpc.StatusCode.UNAVAILABLE,
    grpc.StatusCode.DEADLINE_EXCEEDED,
    grpc.StatusCode.CANCELLED,
    grpc.StatusCode.UNKNOWN,
})


def _answered(e: Exception) -> bool:
    code = getattr(e, "code", None)
    return code is not None and code() not in _NO_ANSWER_CODES


def _note_delivered(request) -> None:
    if request.pose_data:
        rep_delivery.delivered(request.session_id, request.pose_data[0].rep_number)


def _note_failed(request, e: Exception) -> None:
    if request.pose_data:
        rep_delivery.failed(request.session_id, request.pose_data[0].rep_number, _answered(e))


def _park_pose_batch(session_id: int, request, metadata, saved: Path | None = None) -> None:
    """묶음을 늦은 재시도에 맡긴다. 못 맡으면 여기서 유실이다."""
    if pose_line.park(session_id, request, metadata, on_done=lambda: get_spool().remove(saved)):
        metrics.record_callback("SavePoseDataBatch", "deferred")
        return
    logger.error("[AI → Spring] PoseData 배치 최종 실패 — 회차 기록이 유실된다 (session=%s)", session_id)
    # 🔴 회차 하나가 사라지는 자리다 (#151). 늦은 재시도가 꺼져 있거나, 메모리 상한을 넘었거나, 타이머를 못 만들었다.
    metrics.record_callback("SavePoseDataBatch", "exhausted")
    get_spool().remove(saved)  # 완료 통보가 곧 앞질러 가므로 남겨도 쓸모가 없다


def _send_pose_once(request, metadata) -> str:
    """늦은 재시도의 시도 한 번 — 대기 없이 결과만 돌려준다. "ok" · "rejected"(영구 실패) · "exhausted"(다음에 다시)."""
    try:
        get_stub().SavePoseDataBatch(request, metadata=metadata, timeout=settings.BACKEND_GRPC_TIMEOUT_SECONDS)
    except grpc.RpcError as e:
        _note_failed(request, e)
        if _is_retryable(e):
            logger.warning(
                "[AI → Spring] PoseData 배치 늦은 재시도 실패 (session=%s): %s", request.session_id, e.details())
            return "exhausted"
        logger.error(
            "[AI → Spring] PoseData 배치 거절 (session=%s, code=%s) — 재시도하지 않는다: %s",
            request.session_id, e.code(), e.details(),
        )
        metrics.record_callback("SavePoseDataBatch", "rejected")
        return "rejected"
    logger.info(
        "[AI → Spring] PoseData 배치 늦게 전송 (session=%s, count=%d)", request.session_id, len(request.pose_data))
    metrics.record_callback("SavePoseDataBatch", "recovered_late")
    _note_delivered(request)
    return "ok"


# 구버전 Spring 이 SaveRejectedAttempt 를 몰라 UNIMPLEMENTED 로 답한 것을 이미 경고했는가 (2026-10-21).
# 미인정은 세션마다 여러 번 나므로 매번 WARNING 을 남기면 로그가 잠긴다 — 프로세스당 한 번만 남기고 나머지는 DEBUG.
# 여러 스레드가 동시에 처음 만나면 두어 번 찍힐 수 있다(락을 걸 만큼의 일이 아니다).
_rejected_attempt_unimplemented_warned = False


def send_rejected_attempt(
    session_id: int,
    attempt_number: int,
    reason: str,
    sync_rate: float,
    min_knee_angle: float,
    torso_tilt_deg: float,
    timestamp_sec: float,
    joint_coordinates: str,
) -> bool:
    """스쿼트 «미인정 시도» 1건을 Spring 에 남긴다 (`SaveRejectedAttempt`, 2026-10-21).

    내려갔다 올라왔지만 1회로 인정되지 않은 시도(바닥 자세 미확인·런지 자세)의 요약 — 가장 깊이 앉은 순간 하나와
    인정 반복과 같은 식으로 매긴 싱크로율. Spring 은 이것을 리포트에만 쓰고 횟수·세트에는 넣지 않는다.

    전송 정책은 report_pose_data_batch 를 그대로 따른다 — 3회 · 1s → 3s 백오프 · 호출마다 데드라인
    (BACKEND_GRPC_TIMEOUT_SECONDS) · 영구 실패 코드는 재시도 없이 버린다. 실패하면 리포트에서 그 시도가 통째로
    사라진다는 점이 pose 배치와 같아서다. 재전송 중복은 수신측이 (session_id, attempt_number) 로 흡수한다.

    🔴 **던지지 않는다.** 실시간 프레임 요청 안(세션 락 밖)에서 불리므로 여기서 예외가 나면 그 프레임 응답이 깨진다.
    구버전 Spring 은 이 RPC 를 몰라 UNIMPLEMENTED 로 답한다 — 프로세스당 한 번 경고하고 버린다(재시도하지 않는다).

    Returns:
        Spring 이 받았으면 True. 호출부는 결과로 아무것도 바꾸지 않는다 — 로그·테스트용이다.
    """
    global _rejected_attempt_unimplemented_warned
    try:
        request = exercise_pb2.RejectedAttemptRequest(
            session_id=session_id,
            attempt_number=attempt_number,
            reason=reason,
            sync_rate=sync_rate,
            min_knee_angle=min_knee_angle,
            torso_tilt_deg=torso_tilt_deg,
            timestamp_sec=timestamp_sec,
            joint_coordinates=joint_coordinates,
        )
    except (TypeError, ValueError) as e:
        # 우리 쪽 값 오류(None·형 불일치) — 보낼 수 없으니 남기고 버린다. 프레임 응답은 지킨다.
        logger.error(
            "[AI → Spring] 미인정 시도 요청을 만들지 못했다 (session=%s, attempt=%s): %s",
            session_id, attempt_number, e,
        )
        metrics.record_callback("SaveRejectedAttempt", "invalid")
        return False

    # 메타데이터를 루프 밖에서 한 번만 만든다 — 같은 시도의 재전송들이 한 correlation id 로 묶이게(pose 배치와 같은 이유).
    metadata = call_metadata()

    for attempt in range(1, _POSE_BATCH_MAX_ATTEMPTS + 1):
        try:
            response = get_stub().SaveRejectedAttempt(
                request,
                metadata=metadata,
                timeout=settings.BACKEND_GRPC_TIMEOUT_SECONDS,
            )
            logger.info(
                "[AI → Spring] 미인정 시도 전송 (session=%s, no=%d, reason=%s, sync_rate=%.2f, success=%s, attempt=%d)",
                session_id,
                attempt_number,
                reason,
                sync_rate,
                response.success,
                attempt,
            )
            metrics.record_callback("SaveRejectedAttempt", "ok")
            return bool(response.success)
        except grpc.RpcError as e:
            code = e.code() if hasattr(e, "code") else None
            if code == grpc.StatusCode.UNIMPLEMENTED:
                # 구버전 Spring — 이 RPC 자체가 없다. 몇 번을 던져도 같고, 기능이 없을 뿐 장애가 아니다.
                if not _rejected_attempt_unimplemented_warned:
                    _rejected_attempt_unimplemented_warned = True
                    logger.warning(
                        "[AI → Spring] Spring 이 SaveRejectedAttempt 를 모른다(UNIMPLEMENTED, 구버전) — "
                        "미인정 시도 기록을 버린다. 이후 같은 응답은 DEBUG 로만 남긴다 (session=%s)",
                        session_id,
                    )
                else:
                    logger.debug(
                        "[AI → Spring] SaveRejectedAttempt UNIMPLEMENTED — 버림 (session=%s, no=%d)",
                        session_id, attempt_number,
                    )
                metrics.record_callback("SaveRejectedAttempt", "unimplemented")
                return False
            if not _is_retryable(e):
                logger.error(
                    "[AI → Spring] 미인정 시도 거절 (session=%s, no=%d, code=%s) — 재시도하지 않는다: %s",
                    session_id,
                    attempt_number,
                    code,
                    e.details(),
                )
                metrics.record_callback("SaveRejectedAttempt", "rejected")
                return False
            if attempt == _POSE_BATCH_MAX_ATTEMPTS:
                logger.error(
                    "[AI → Spring] 미인정 시도 전송 실패 (session=%s, no=%d, %d회 시도): %s",
                    session_id,
                    attempt_number,
                    attempt,
                    e.details(),
                )
                metrics.record_callback("SaveRejectedAttempt", "exhausted")
                return False
            backoff = _POSE_BATCH_BACKOFF_SECONDS[attempt - 1]
            logger.warning(
                "[AI → Spring] 미인정 시도 전송 실패 (session=%s, no=%d, attempt=%d) — %.1fs 후 재시도: %s",
                session_id,
                attempt_number,
                attempt,
                backoff,
                e.details(),
            )
            metrics.record_callback("SaveRejectedAttempt", "retried")
            time.sleep(backoff)
    return False


# 세션 입력 방식 → proto (SessionState.input_source 값). 모르는 값은 UNSPECIFIED 로 — 억지로 어느 쪽에 넣지 않는다.
_ANALYSIS_SOURCE: dict[str | None, int] = {
    "server": exercise_pb2.ANALYSIS_SOURCE_SERVER,
    "device": exercise_pb2.ANALYSIS_SOURCE_DEVICE,
}


def build_complete_request(
    session_id: int,
    total_reps: int,
    avg_sync_rate: float,
    max_sync_rate: float = 0.0,
    min_sync_rate: float = 0.0,
    calories_burned: float = 0.0,
    measurement_status: str = "OK",
    analysis_source: str | None = None,
    pose_model: str | None = None,
    judgement_rule: str = "",
    frames: tuple[int, int, bool] | None = None,
    first_rep_number: int = 1,
) -> exercise_pb2.SessionCompleteRequest:
    """최종 분석 결과 한 건의 요청을 만든다.

    `measurement_status` 는 proto `MeasurementStatus` 의 값 이름에서 `MEASUREMENT_` 를 뗀 문자열이다(OK · NO_POSE ·
    NOT_FULLY_VISIBLE · NO_REP) — total_reps 가 0 인 이유를 Spring 이 사용자에게 안내할 수 있게 한다.

    `analysis_source` 는 세션 입력 방식("server" 사진 · "device" 좌표 · None 모름), `pose_model` 은 좌표 입력일 때 앱이
    알린 관절 모델이다(온디바이스 설계 §6, 2026-12-10). `judgement_rule` 은 판정 규칙 이름이다(app/core/rule_version.py).

    `frames` 는 (받은 프레임, 판정한 프레임, 처음부터 셌는가). None 이면 단계별 숫자를 싣지 않는다(#1454).
    """
    delivery = None
    if frames is not None:
        delivery = exercise_pb2.DeliveryCounts(
            frames_received=frames[0], frames_judged=frames[1], frames_whole=frames[2],
            first_rep_number=first_rep_number, reps_no_answer=rep_delivery.no_answer(session_id),
        )
    return exercise_pb2.SessionCompleteRequest(
        delivery=delivery,
        session_id=session_id,
        total_reps=total_reps,
        avg_sync_rate=avg_sync_rate,
        max_sync_rate=max_sync_rate,
        min_sync_rate=min_sync_rate,
        calories_burned=calories_burned,
        measurement_status=exercise_pb2.MeasurementStatus.Value(f"MEASUREMENT_{measurement_status}"),
        analysis_source=_ANALYSIS_SOURCE.get(analysis_source, exercise_pb2.ANALYSIS_SOURCE_UNSPECIFIED),
        pose_model=pose_model or "",
        judgement_rule=judgement_rule,
    )


def report_complete_analysis(session_id: int, *args, **kwargs) -> None:
    """최종 분석 결과를 Spring에 콜백. 즉시 재시도(3회) 뒤에도 안 되면 «느린 재시도» 로 넘긴다(#799). 인자는 `build_complete_request` 와 같다."""
    # 요청은 여기서 만든다 — 좌표 뒤로 미뤄졌던 통보면 그사이 간 회차가 반영된 숫자가 실린다(#1454).
    request = build_complete_request(session_id, *args, **kwargs)
    rep_delivery.forget(session_id)
    deliver_complete(request)


def deliver_complete(request, window: float | None = None) -> None:
    """만들어 둔 완료 통보를 보낸다. `window` 는 느린 재시도를 이어 갈 시간 — 재시작 뒤 되살린 것은 남은 기한만 준다."""
    session_id = request.session_id
    # 재시도 루프 **밖에서** 한 번만 만든다 — 안에서 만들면 컨텍스트에 id 가 없을 때
    # 매 attempt 마다 새 id 가 발급돼 같은 CompleteAnalysis 의 시도들이 서로 안 묶인다.
    # 느린 재시도도 이 같은 metadata 를 써서 한 호출의 시도들로 묶인다.
    metadata = call_metadata()

    if _try_complete(request, metadata, session_id, _COMPLETE_MAX_ATTEMPTS, ok_outcome="ok") != "exhausted":
        get_spool().remove_complete(session_id)
        return

    if window is None:
        window = settings.COMPLETE_RETRY_WINDOW_SEC
    if window <= 0:
        _give_up_complete(session_id, "즉시 재시도 소진, 느린 재시도가 꺼졌거나 기한이 끝났다")
        return
    # 즉시 재시도(약 19초)는 다 썼다 — 포기하는 대신 타이머로 이어 간다. 풀 워커를 붙잡고 sleep 하지 않는다: 워커 수가 고정이라
    # Spring 이 몇 분 내려가 있는 동안 sleep 하는 워커가 늘면 **다른 세션의 콜백까지** 큐에서 기다리게 된다.
    #
    # 대기 건수는 **예약하기 전에** 올린다 — 타이머가 바로 울려도 내림이 올림보다 앞서 게이지가 음수로 내려가지 않게. 예약에 실패하면 되돌린다.
    metrics.late_retry_pending(+1)
    if not _schedule_late_retry(request, metadata, session_id, time.monotonic() + window):
        metrics.late_retry_pending(-1)
        _give_up_complete(session_id, "느린 재시도를 예약하지 못했다(창이 간격보다 짧거나 타이머를 못 만들었다)")
        return
    metrics.record_callback("CompleteAnalysis", "deferred")
    logger.warning(
        "[AI → Spring] CompleteAnalysis 즉시 재시도 소진 — 최대 %.0fs 동안 %ds 간격으로 계속 시도한다 (session=%s)",
        window,
        settings.COMPLETE_RETRY_INTERVAL_SEC,
        session_id,
    )


def _try_complete(request, metadata, session_id: int, max_attempts: int, ok_outcome: str) -> str:
    """CompleteAnalysis 를 최대 `max_attempts` 번 던진다. 결과: "ok" · "rejected"(영구 실패) · "exhausted"(다 실패).

    `exhausted` 는 **여기서 지표로 세지 않는다** — 느린 재시도가 이어질 수 있어서 «유실» 인지는 호출자가 안다.
    성공은 `ok_outcome` 으로 센다(즉시 재시도는 "ok", 느린 재시도는 "recovered_late").
    """
    for attempt in range(1, max_attempts + 1):
        try:
            response = get_stub().CompleteAnalysis(
                request,
                metadata=metadata,
                timeout=settings.BACKEND_GRPC_TIMEOUT_SECONDS,
            )
            logger.info(
                "[AI → Spring] CompleteAnalysis 성공 (session=%s, status=%s, attempt=%d, outcome=%s)",
                session_id,
                response.status,
                attempt,
                ok_outcome,
            )
            metrics.record_callback("CompleteAnalysis", ok_outcome)
            return "ok"
        except grpc.RpcError as e:
            if not _is_retryable(e):
                # 영구 실패다 — 더 던져도 결과가 같고, 그동안 이 워커가 붙잡힌다 (#209 · #276 ③).
                logger.error(
                    "[AI → Spring] 분석 완료 콜백 거절 (session=%s, code=%s) — 재시도하지 않는다: %s",
                    session_id,
                    e.code(),
                    e.details(),
                )
                metrics.record_callback("CompleteAnalysis", "rejected")
                return "rejected"
            if attempt >= max_attempts:
                logger.warning(
                    "[AI → Spring] CompleteAnalysis 실패 (session=%s, attempts=%d): %s",
                    session_id,
                    attempt,
                    e.details(),
                )
                return "exhausted"
            wait = _COMPLETE_BACKOFF_SECONDS[attempt - 1]
            logger.warning(
                "[AI → Spring] CompleteAnalysis 실패 — %.1fs 후 재시도 (session=%s, %d/%d): %s",
                wait,
                session_id,
                attempt,
                max_attempts,
                e.details(),
            )
            metrics.record_callback("CompleteAnalysis", "retried")
            time.sleep(wait)
    return "exhausted"  # pragma: no cover - max_attempts >= 1 이면 위 루프가 항상 값을 돌려준다


def _give_up_complete(session_id: int, why: str) -> None:
    logger.error("[AI → Spring] CompleteAnalysis 최종 실패 — 결과가 유실된다 (session=%s): %s", session_id, why)
    # 🔴 세션 결과가 영구 유실되는 자리다 — 이 콜백은 세션당 한 번뿐이라 한 건이 곧 «리포트 하나가 없다» 다 (#151).
    metrics.record_callback("CompleteAnalysis", "exhausted")
    get_spool().remove_complete(session_id)


# 타이머 생성을 한 곳에 모은다 — 시험이 즉시 실행·포착으로 바꿔 끼운다(실제 30초를 기다리지 않게).
_start_timer = lambda delay, fn, args: _spawn_timer(delay, fn, args)  # noqa: E731


def _spawn_timer(delay: float, fn, args) -> None:
    t = threading.Timer(delay, fn, args=args)
    t.daemon = True  # 프로세스 종료를 막지 않는다 — 어차피 메모리 대기라 종료하면 사라진다
    t.start()


def _schedule_late_retry(request, metadata, session_id: int, deadline: float) -> bool:
    """다음 느린 시도를 예약한다. 예약했으면 True.

    **다음 시도가 창 안에 들지 않으면 예약하지 않는다**(False) — 첫 예약이든 재예약이든 같은 규칙이다. 창(`COMPLETE_RETRY_WINDOW_SEC`)이
    간격(`COMPLETE_RETRY_INTERVAL_SEC`)보다 짧게 설정돼도 창이 끝난 뒤에 결과를 쥐고 요청을 보내지 않는다. 타이머를 못 만든 경우도
    False — 호출자가 «유실» 로 마무리하고 대기 건수를 정리한다.
    """
    interval = settings.COMPLETE_RETRY_INTERVAL_SEC
    if time.monotonic() + interval >= deadline:
        return False
    try:
        _start_timer(interval, _late_retry_tick, (request, metadata, session_id, deadline))
    except Exception:
        logger.exception("[AI → Spring] 느린 재시도 타이머를 만들지 못했다 (session=%s)", session_id)
        return False
    return True


def _late_retry_tick(request, metadata, session_id: int, deadline: float) -> None:
    """느린 재시도 한 번 — 단일 시도(자체 데드라인 있음, sleep 없음). 실패하면 창이 남은 만큼 다음 타이머를 건다."""
    still_pending = False
    try:
        if time.monotonic() >= deadline:
            # 타이머가 늦게 울려 창이 이미 끝났다 — 요청을 보내지 않고 마무리한다.
            _give_up_complete(session_id, "타이머가 울렸을 때 느린 재시도 창이 이미 끝나 있었다")
        else:
            outcome = _try_complete(request, metadata, session_id, 1, ok_outcome="recovered_late")
            if outcome != "exhausted":
                get_spool().remove_complete(session_id)
            if outcome == "exhausted":
                if _schedule_late_retry(request, metadata, session_id, deadline):
                    metrics.record_callback("CompleteAnalysis", "retried")
                    still_pending = True   # 아직 끝나지 않았다 — 대기 건수는 그대로
                else:
                    _give_up_complete(session_id, "느린 재시도 창을 다 썼다")
    except Exception:  # 타이머 스레드에서 터지면 아무도 모른다 — 로그를 남기고 이 건은 끝낸다
        logger.exception("[AI → Spring] CompleteAnalysis 느린 재시도 중 예외 (session=%s)", session_id)
        metrics.record_callback("CompleteAnalysis", "exhausted")
    if not still_pending:
        metrics.late_retry_pending(-1)  # ok · rejected · 포기 · 예외 — 어느 쪽이든 이 건은 여기서 끝난다


# 회차 좌표의 늦은 재시도 — 프로세스당 하나. `_start_timer` 는 부를 때 찾는다(시험이 바꿔 끼운다).
pose_line = PoseLateRetry(_send_pose_once, lambda delay, fn, args: _start_timer(delay, fn, args))


class PendingFeedbackEvent(NamedTuple):
    """아직 Spring 에 확인받지 못한 피드백 사건 하나 — `frame_common.finish_rep` 이 만들어 버퍼에 쌓는다.

    이름을 `exercise_pb2.FeedbackEvent` 와 다르게 둔 이유는 이게 **와이어 메시지가 아니라
    AI 쪽 버퍼 원소**이기 때문이다(docs/decisions/feedback-batch-retransmission.md 축 A-2).
    """

    feedback_type: str  # Spring FeedbackType 중 하나 — 지금 만드는 것은 스쿼트의 SquatDefect(app/models/pose.py) 뿐이다
    rep_number: int  # 1-based. 멱등키의 일부다(#193 ②)
    sync_rate_at_trigger: float = 0.0
    occurred_at: datetime | None = None  # None 이면 전송 시각으로 채운다(표시용, 멱등키 아님)


class FeedbackBatchOutcome(enum.Enum):
    """gRPC 상태코드를 «버퍼를 어떻게 할지» 로 좁힌 것 (위 문서 축 C 표 그대로).

    이 함수는 재시도를 하지 않는다 — 실시간 프레임 경로 안에서 도는 호출이라 여기서 블로킹
    재시도(report_pose_data_batch 와 같은 방식)를 넣으면 그만큼 추론이 밀린다. 재시도는
    호출자(`frame_common.flush_pending_feedback`)가 이 outcome 을 보고 다음 rep 이 끝날 때 한다.
    """

    OK = "ok"
    SESSION_GONE = "session_gone"  # NOT_FOUND — 버퍼를 버려도 된다. 재시도해도 안 돌아온다
    INVALID = "invalid"  # INVALID_ARGUMENT — 우리 쪽 값 오류. 재시도로 안 고쳐진다
    TRANSIENT = "transient"  # 그 외 전부(UNAVAILABLE·DEADLINE_EXCEEDED·INTERNAL...) — 버퍼 유지


def report_feedback_batch(
    session_id: int, set_no: int, is_final: bool, events: list[PendingFeedbackEvent]
) -> tuple[FeedbackBatchOutcome, int]:
    """자세 결함 판정 batch 를 Spring 에 보낸다 (`ReportFeedbackBatch`, #193).

    `frame_common.flush_pending_feedback` 이 rep 이 끝날 때마다 부른다. 보내는 유형은 스쿼트의 SquatDefect 다.

    재시도가 없는 이유·«실패 판정 뒤 무엇을 할지» 는 {@link FeedbackBatchOutcome} 참고.
    호출자는 반환된 outcome 으로 버퍼를 비울지/버릴지/유지할지 정한다
    (docs/decisions/feedback-batch-retransmission.md).
    """
    proto_events = []
    for e in events:
        occurred_at = Timestamp()
        if e.occurred_at is not None:
            occurred_at.FromDatetime(e.occurred_at)
        else:
            occurred_at.GetCurrentTime()
        proto_events.append(
            exercise_pb2.FeedbackEvent(
                feedback_type=e.feedback_type,
                sync_rate_at_trigger=e.sync_rate_at_trigger,
                occurred_at=occurred_at,
                rep_number=e.rep_number,
            )
        )

    request = exercise_pb2.FeedbackBatchRequest(
        session_id=session_id,
        set_no=set_no,
        is_final=is_final,
        events=proto_events,
    )

    try:
        response = get_stub().ReportFeedbackBatch(
            request,
            metadata=call_metadata(),
            timeout=settings.BACKEND_GRPC_TIMEOUT_SECONDS,
        )
        logger.info(
            "[AI → Spring] 피드백 배치 전송 (session=%s, set=%d, final=%s, sent=%d, saved=%d)",
            session_id,
            set_no,
            is_final,
            len(events),
            response.saved_count,
        )
        metrics.record_callback("ReportFeedbackBatch", "ok")
        return FeedbackBatchOutcome.OK, response.saved_count
    except grpc.RpcError as e:
        code = e.code() if hasattr(e, "code") else None
        if code == grpc.StatusCode.NOT_FOUND:
            outcome = FeedbackBatchOutcome.SESSION_GONE
        elif code == grpc.StatusCode.INVALID_ARGUMENT:
            outcome = FeedbackBatchOutcome.INVALID
        else:
            outcome = FeedbackBatchOutcome.TRANSIENT
        logger.warning(
            "[AI → Spring] 피드백 배치 전송 실패 (session=%s, set=%d, code=%s, outcome=%s): %s",
            session_id,
            set_no,
            code,
            outcome.value,
            e.details(),
        )
        metrics.record_callback("ReportFeedbackBatch", outcome.value)
        return outcome, 0


def send_reference_poses(
    exercise_id: int, poses: list[exercise_pb2.PoseDataRequest]
) -> bool:
    """추출한 기준 좌표(정답지)를 Spring 에 보내 저장시킨다 (#192).

    🔴 **`ExtractReferenceData` 는 양방향으로 같은 이름이다.** Spring→AI 는 «추출해라» 는
       트리거이고, AI→Spring 은 «추출했다, 저장해라» 다. Spring 쪽 수신부는 이미 완성돼
       있다(`ExerciseGrpcService.extractReferenceData` → `PoseDataService.saveReferencePoses`).
       비어 있던 것은 이쪽 절반뿐이었다.
    """
    request = exercise_pb2.ExtractRequest(
        exercise_id=exercise_id,
        extracted_poses=poses,
    )
    return _send_extract_callback(request, f"기준 좌표 전송 (exercise={exercise_id}, count={len(poses)})")


def send_reference_failure(exercise_id: int, message: str) -> bool:
    """기준 좌표 추출이 **실패했다는 사실과 그 이유**를 Spring 에 알린다 (2026-10-21).

    같은 `ExtractReferenceData` RPC 로 보내되 `extracted_poses` 는 비우고 `error_message` 에 관리자에게
    보여줄 한국어 사유를 싣는다 — «error_message 가 있고 좌표가 비었다» = 추출 실패. 예전엔 실패가
    AI 로그에만 남아 관리자 화면에서는 «접수됨» 뒤로 아무 일도 안 일어난 것처럼 보였다.

    전송 정책은 send_reference_poses 와 같다 — 호출 1회 · 데드라인 BACKEND_GRPC_TIMEOUT_SECONDS · 재시도 없음.
    """
    request = exercise_pb2.ExtractRequest(
        exercise_id=exercise_id,
        error_message=message,
        extracted_poses=[],
    )
    return _send_extract_callback(request, f"기준 좌표 추출 실패 통보 (exercise={exercise_id})")


def _send_extract_callback(request: exercise_pb2.ExtractRequest, what: str) -> bool:
    """AI→Spring `ExtractReferenceData` 역호출 한 번. 성공·실패 통보가 같은 정책을 쓰도록 한 곳에 둔다."""
    try:
        response = get_stub().ExtractReferenceData(
            request,
            metadata=call_metadata(),
            timeout=settings.BACKEND_GRPC_TIMEOUT_SECONDS,
        )
        logger.info("[AI → Spring] %s — success=%s", what, response.success)
        metrics.record_callback("ExtractReferenceData", "ok")
        return response.success
    except grpc.RpcError as e:
        # 이 경로는 원래 재시도가 없다. 대신 **상태코드를 남긴다** — 서버가 코드를 갈라주게 된
        # 뒤로는(#209) 「우리 잘못인가 서버가 아픈가」가 로그 한 줄로 갈린다.
        logger.error("[AI → Spring] %s 실패 (code=%s): %s", what, e.code(), e.details())
        # 이 경로는 재시도가 없다 — 실패가 곧 종착이라 outcome 을 exhausted 로 센다.
        metrics.record_callback("ExtractReferenceData", "exhausted")
        return False
