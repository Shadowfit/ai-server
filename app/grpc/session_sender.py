"""rep 마다의 AI → Spring 전송을 **응답 뒤로** 미루는 세션별 순서 보장 큐 (#676).

예전에는 rep 이 끝난 그 요청 안에서 `SavePoseDataBatch`·피드백 재전송·미인정 기록을 차례로 보내고, 다 끝나야
프레임 응답이 나갔다. 그 응답이 앱의 «한 번!» 소리·음성을 부르는 것이라, Spring 이 느리면 소리가 그만큼 늦었다 —
평소엔 수 ms(무부하 실측 p99 3.78ms, loadtest/results/grpc-single-request-2026-09-04)지만, 재시도가 끝까지 가면
3회 × 데드라인 5초 + 백오프 4초 = **19초** 동안 응답이 막힌다. 이 전송은 결과를 응답에 쓰지 않으므로 기다릴 이유가 없다.

지키는 것 셋:
1. **세션 안 순서** — 같은 세션의 작업은 넣은 순서대로 하나씩 돈다. rep 번호 순으로 저장되고(재부착 때 Spring 이
   MAX(rep_number) 로 횟수를 복원한다), 피드백 재전송 버퍼를 두 스레드가 동시에 비우지 않는다.
2. **완료 보고 전에 다 보냄** — `wait_idle()` 로 그 세션 큐가 빌 때까지 기다린 뒤 CompleteAnalysis 를 보낸다
   (`exercise_servicer._send_complete_analysis`). 안 그러면 리포트가 마지막 rep 을 빠뜨린 채 만들어질 수 있다.
   이 기다림은 상한이 있다. 그 안에 못 보낸 회차 좌표는 `pose_late_retry` 가 이어 받고 완료 보고도 거기서 기다린다.
3. **유실 규칙은 그대로** — 재시도·멱등·포기 규칙은 각 전송 함수(spring_client)가 그대로 가진다. 이 큐는 «언제» 만 바꾼다.

세션끼리는 서로 기다리지 않는다 — 한 세션 작업 하나를 돌리고 남은 게 있으면 풀 뒤에 다시 줄을 선다(한 세션이 Spring
장애 동안 워커를 독차지하지 않게). 스레드는 `CallbackPool`(데몬, 상한 있음)을 쓴다 — 같은 이유(#614)다.
AI 프로세스가 죽으면 큐에 남은 전송은 사라진다 — 예전에도 그 순간 진행 중이던 전송은 사라졌다(메모리 상태의 한계).
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from typing import Callable, Protocol

logger = logging.getLogger(__name__)


class _Pool(Protocol):
    def submit(self, fn: Callable[..., None], *args) -> None: ...


class SessionSendQueue:
    """세션별 FIFO. 같은 세션은 한 번에 하나씩, 넣은 순서대로 돈다."""

    def __init__(self, pool: _Pool) -> None:
        self._pool = pool
        self._lock = threading.RLock()  # submit 이 쥔 채 풀에 넘긴다 — 그 자리에서 도는 시험용 풀이 다시 들어온다
        self._queues: dict[int, deque[tuple[Callable[..., None], tuple]]] = {}
        # 세션 큐가 비면 set 되는 신호. 큐가 있는 동안만 들고 있다.
        self._idle: dict[int, threading.Event] = {}

    def submit(self, session_id: int, fn: Callable[..., None], *args) -> None:
        """작업을 그 세션 줄 끝에 세운다. 절대 기다리지 않는다 — 호출자는 프레임 요청 스레드다.

        풀에 넘기지 못하면(첫 스레드를 못 만들 때) 줄을 지우고 예외를 올린다 — 이 작업은 돌지 않는다. 줄을 남겨 두면 그 세션의
        다음 작업들이 아무도 안 도는 줄 뒤에 계속 쌓인다. 락을 쥔 채 넘기는 것은 그 사이 다른 작업이 뒤에 서지 못하게 하려는 것이다.
        """
        with self._lock:
            q = self._queues.get(session_id)
            if q is not None:
                # 이미 도는 중이다 — 줄 끝에 세우면 지금 도는 작업이 끝난 뒤 이어서 돈다.
                q.append((fn, args))
                return
            self._queues[session_id] = deque([(fn, args)])
            self._idle[session_id] = threading.Event()
            try:
                self._pool.submit(self._run_next, session_id)
            except Exception:
                del self._queues[session_id]
                self._idle.pop(session_id).set()
                raise

    def wait_idle(self, session_id: int, timeout: float) -> bool:
        """그 세션 줄이 다 돌 때까지 기다린다. 줄이 없으면 바로 True. 시간 안에 못 비우면 False."""
        with self._lock:
            ev = self._idle.get(session_id)
        return True if ev is None else ev.wait(timeout)

    def pending(self, session_id: int | None = None) -> int:
        """기다리는 작업 수(도는 중인 것 포함). 세션을 안 주면 전체."""
        with self._lock:
            if session_id is not None:
                q = self._queues.get(session_id)
                return len(q) if q else 0
            return sum(len(q) for q in self._queues.values())

    def _run_next(self, session_id: int) -> None:
        with self._lock:
            q = self._queues.get(session_id)
            if not q:
                return
            fn, args = q[0]
        try:
            fn(*args)
        except Exception:  # noqa: BLE001 — 전송 하나가 죽어도 그 세션 다음 전송은 돌아야 한다
            logger.exception("[session-send] 세션 %s 전송 중 예외 — 다음 작업으로 넘어간다", session_id)
        with self._lock:
            q.popleft()
            if q:
                more = True
            else:
                more = False
                del self._queues[session_id]
                self._idle.pop(session_id).set()
        if more:
            self._pool.submit(self._run_next, session_id)


_sender: SessionSendQueue | None = None
_sender_lock = threading.Lock()


def get_session_sender() -> SessionSendQueue:
    """프로세스당 하나. 스레드 수는 settings.rep_send_workers()."""
    global _sender
    if _sender is None:
        with _sender_lock:
            if _sender is None:
                from app.config import settings
                from app.grpc.callback_pool import CallbackPool

                _sender = SessionSendQueue(CallbackPool(settings.rep_send_workers(), name="rep-send"))
    return _sender


def set_session_sender(sender: SessionSendQueue | None) -> None:
    """시험용 — 큐를 바꿔 끼운다(None 이면 다음 호출 때 새로 만든다)."""
    global _sender
    _sender = sender
