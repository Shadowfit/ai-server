"""앞 프로세스가 남긴 보관 파일(app/grpc/result_spool.py)을 지금 있는 재시도 줄에 넣는다. 설계: docs/decisions/ai-result-spool.md §4-4.

기한은 다시 뜬 시각이 아니라 **처음 저장한 시각부터** 센다 — Spring 은 AI 가 언제 다시 떴는지와 상관없이 유휴 10분에 세션을 끝낸다.
"""

from __future__ import annotations

import contextvars
import logging
import time

from app.config import settings
from app.grpc import spring_client
from app.grpc.correlation import METADATA_KEY, ensure_correlation_id, set_correlation_id
from app.grpc.result_spool import COMPLETE, POSE, Saved, Tail, get_spool
from app.observability import metrics

logger = logging.getLogger(__name__)

# 되살린 좌표의 첫 시도까지(초). 간격(30초)을 다 기다리면 결과가 그만큼 늦는다.
# Claude 선택(사용자 미확정): 1초 — 뜨자마자 gRPC 연결이 맺어질 틈만 둔 값이고 잰 것은 아니다.
_FIRST_DELAY_SEC = 1.0


def recover_saved_results() -> int:
    """되살린 건수를 돌려준다. **gRPC 서버와 HTTP 를 열기 전에** 부른다 — 먼저 열면 이어하기·종료 요청이 남은 회차를 모른 채 처리된다."""
    spool = get_spool()
    saved = spool.load()
    recovered = 0
    for item in (s for s in saved if s.kind == POSE):
        recovered += _recover_pose(item)
    # 완료 통보는 좌표를 다 맡긴 뒤에 — 그래야 그 뒤에 선다
    for item in (s for s in saved if s.kind == COMPLETE):
        hand_over_complete(item.request, item.cid, item.created)
        metrics.record_spool("recovered")
        recovered += 1
    if saved:
        logger.warning("[보관] 앞 프로세스가 남긴 결과 %d건 중 %d건을 이어서 보낸다", len(saved), recovered)
    return recovered


def _recover_pose(item: Saved) -> bool:
    spool = get_spool()
    session_id = item.request.session_id  # type: ignore[attr-defined]
    left = settings.POSE_RETRY_WINDOW_SEC - max(0.0, time.time() - item.created)
    metadata = spring_client.auth_metadata() + ((METADATA_KEY, item.cid),)
    if left > 0 and spring_client.pose_line.park(
        session_id, item.request, metadata, on_done=lambda: spool.remove(item.path), window=left, first_delay=_FIRST_DELAY_SEC,
    ):
        metrics.record_spool("recovered")
        return True
    logger.error("[보관] 회차 좌표를 버린다 — 기한이 지났거나 맡을 수 없다 (session=%s)", session_id)
    metrics.record_spool("expired")
    metrics.record_callback("SavePoseDataBatch", "exhausted")
    spool.remove(item.path)
    return False


def hand_over_complete(request, cid: str, created: float) -> None:
    """완료 통보를 좌표 뒤에 세운다. 기다릴 좌표가 없으면 바로 보낸다. 기한이 지난 것도 한 번(즉시 재시도 3회)은 보낸다 —
    Spring 이 이미 FAILED 로 끝낸 세션도 이것으로 완료된다."""
    from app.grpc.exercise_servicer import get_complete_callback_pool

    def deliver() -> None:
        set_correlation_id(cid)
        age = max(0.0, time.time() - created)
        spring_client.deliver_complete(request, window=max(0.0, settings.COMPLETE_RETRY_WINDOW_SEC - age))

    def send() -> None:
        # 풀 스레드의 컨텍스트에 이 추적 ID 가 남지 않게 복사본에서 돈다
        get_complete_callback_pool().submit(contextvars.copy_context().run, deliver)

    max_wait = settings.POSE_RETRY_WINDOW_SEC - settings.POSE_RETRY_INTERVAL_SEC - max(0.0, time.time() - created)
    if not spring_client.pose_line.hold(request.session_id, send, max_wait=max_wait):
        send()


def finish_without_state(session_id: int, tail: Tail) -> None:
    """운동 중에 AI 가 재시작한 세션의 종료 요청 — 남은 파일의 마지막 회차를 총 횟수로 완료 통보를 만든다.

    «세션 없음» 으로 답하면 Spring 이 저장된 회차만으로 바로 완료하고, 뒤이어 간 좌표는 버린다. 싱크로율은 0 으로 둔다 —
    Spring 이 저장된 좌표로 직접 계산한다(#75).
    """
    request = spring_client.build_complete_request(session_id, total_reps=tail.rep_number, avg_sync_rate=0.0)
    cid = ensure_correlation_id()
    get_spool().save_complete(session_id, request, cid)
    hand_over_complete(request, cid, time.time())


