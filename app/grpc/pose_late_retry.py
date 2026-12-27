"""즉시 재시도를 다 쓴 회차 좌표를 메모리에 두고 나중에 다시 보낸다. 완료 통보는 그 뒤로 미룬다.

결정과 비교한 안: docs/decisions/complete-callback-late-retry.md «좌표 묶음도 늦게 다시 보낸다».

왜 좌표만 다시 보내면 안 되는가: Spring 은 **완료된 세션에 온 좌표를 success=true 로 답하고 버린다**(PoseDataService). 리포트도
완료 순간에 저장돼 있던 회차로 만든다. 그래서 보낼 좌표가 남아 있는 동안에는 완료 통보를 여기 맡겨 둔다(`hold`).

지키는 것:
1. **세션 안 순서** — 한 회차가 밀리면 그 세션의 다음 회차도 시도하지 않고 뒤에 선다. 되는 순간 앞에서부터 이어서 보낸다.
2. **다른 세션을 막지 않는다** — 기다리는 동안 전송 풀·완료 풀의 스레드를 쥐지 않는다. 세션마다 타이머 하나가 이어 간다.
3. **메모리 상한** — 프로세스 전체 바이트 상한(POSE_RETRY_MAX_BYTES)을 넘으면 새 묶음을 받지 않는다(예전처럼 유실로 센다).
4. **완료 통보는 잃지 않는다** — 좌표가 끝내 안 가도 정한 시각이 되면 맡아 둔 완료 통보를 내보낸다. 그 순간 좌표를 보내는
   중이면 그 시도 하나(최대 BACKEND_GRPC_TIMEOUT_SECONDS)가 끝난 뒤다.

AI 프로세스가 죽으면 여기 있는 것은 사라진다(메모리). 파일로 남긴 것(app/grpc/result_spool.py)을 다음 프로세스가 `window` 를 줄여 다시 맡긴다.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

from app.config import settings
from app.observability import metrics

logger = logging.getLogger(__name__)

_RPC = "SavePoseDataBatch"

# 맡아 둔 완료 통보를 풀에 넘기다 실패하면(스레드를 못 만들 때) 다음 타이머에 다시 넘긴다. 이 횟수까지만.
# 2026-12-25 사용자 확정: 3번 — 즉시 재시도 횟수와 맞췄고 잰 값은 아니다.
_HANDOVER_MAX_ATTEMPTS = 3


@dataclass
class _Batch:
    request: object
    metadata: tuple
    size: int
    deadline: float
    on_done: Callable[[], None] | None = None  # 보냈든 버렸든 이 묶음이 끝나면 부른다(보관 파일 지우기)

    def done(self) -> None:
        if self.on_done is not None:
            self.on_done()


@dataclass(eq=False)
class _Held:
    send: Callable[[], None]
    until: float  # 좌표가 남았어도 더는 안 기다릴 시각
    attempts: int = 0
    not_before: float = 0.0  # 넘기다 실패했으면 이 시각 전에는 다시 넘기지 않는다

    def due(self, now: float, done: bool) -> bool:
        return now >= self.not_before and (done or now >= self.until)


@dataclass
class _Session:
    queued: int = 0  # 전송 큐에 서 있거나 지금 보내는 중인 묶음 수
    parked: deque[_Batch] = field(default_factory=deque)
    held: list[_Held] = field(default_factory=list)  # 맡아 둔 완료 통보
    timer_on: bool = False  # 타이머가 걸려 있거나 지금 돌고 있다 — 세션당 하나만 둔다

    def waiting(self) -> bool:
        return self.queued > 0 or bool(self.parked)


class PoseLateRetry:
    """`send_once(request, metadata)` 는 한 번만 던지고 "ok" · "rejected"(영구 실패) · "exhausted"(나중에 다시) 를 돌려준다."""

    def __init__(self, send_once: Callable[[object, tuple], str], start_timer: Callable[..., None]) -> None:
        self._send_once = send_once
        self._start_timer = start_timer
        self._lock = threading.Lock()
        self._sessions: dict[int, _Session] = {}
        self._bytes = 0

    # ── 전송 큐 쪽 ────────────────────────────────────────────────────────

    def expect(self, session_id: int) -> None:
        """묶음 하나를 전송 큐에 세우기 직전에 부른다. 끝나면 반드시 `settle` 을 부른다."""
        with self._lock:
            self._sessions.setdefault(session_id, _Session()).queued += 1

    def settle(self, session_id: int) -> None:
        """그 묶음의 처리가 끝났다(보냈든, 버렸든, 여기 맡겼든)."""
        with self._lock:
            s = self._sessions[session_id]
            s.queued -= 1
            ready = self._take_ready(session_id, s)
        self._run(session_id, ready)

    def is_parked(self, session_id: int) -> bool:
        """이 세션에 밀린 묶음이 있는가 — 있으면 새 묶음도 시도하지 말고 뒤에 세운다."""
        with self._lock:
            s = self._sessions.get(session_id)
            return s is not None and bool(s.parked)

    def park(
        self, session_id: int, request, metadata: tuple, on_done: Callable[[], None] | None = None,
        window: float | None = None, first_delay: float | None = None,
    ) -> bool:
        """묶음을 맡긴다. 못 맡으면 False — 호출자가 유실로 센다(`on_done` 은 부르지 않는다).

        `window` 와 `first_delay` 는 재시작 뒤 되살린 묶음용이다 — 남은 기한만큼만 맡고, 첫 시도는 간격을 다 기다리지 않는다.
        """
        if settings.POSE_RETRY_WINDOW_SEC <= settings.POSE_RETRY_INTERVAL_SEC:
            return False  # 꺼져 있거나(0), 다음 시도가 창 안에 못 든다
        if window is None:
            window = settings.POSE_RETRY_WINDOW_SEC
        size = request.ByteSize()
        with self._lock:
            if self._bytes + size > settings.POSE_RETRY_MAX_BYTES:
                logger.error(
                    "[AI → Spring] 좌표 대기 메모리 상한(%d바이트)을 넘어 묶음을 맡지 못한다 (session=%s, 지금 %d, 새 묶음 %d)",
                    settings.POSE_RETRY_MAX_BYTES, session_id, self._bytes, size,
                )
                return False
            s = self._sessions.setdefault(session_id, _Session())
            s.parked.append(_Batch(request, metadata, size, time.monotonic() + window, on_done))
            self._bytes += size
            if not self._arm(session_id, s, first_delay):
                s.parked.pop()
                self._bytes -= size
                if not s.waiting() and not s.held:
                    self._sessions.pop(session_id, None)
                return False
        return True

    # ── 완료 통보 쪽 ──────────────────────────────────────────────────────

    def hold(self, session_id: int, send: Callable[[], None], max_wait: float) -> bool:
        """보낼 좌표가 남아 있으면 완료 통보를 맡는다. 다 보내거나 `max_wait` 초가 지나면 `send()` 를 부른다.

        남은 것이 없거나 맡을 수 없으면 False — 호출자가 바로 보낸다. `send` 는 오래 걸리지 않아야 한다(풀에 제출만 할 것).
        """
        if settings.POSE_RETRY_WINDOW_SEC <= 0 or max_wait <= 0:
            return False
        with self._lock:
            s = self._sessions.get(session_id)
            if s is None or not s.waiting():
                return False
            held = _Held(send, time.monotonic() + max_wait)
            s.held.append(held)
            if not self._arm(session_id, s):
                s.held.remove(held)
                return False
        return True

    # ── 지표 ─────────────────────────────────────────────────────────────

    def parked_count(self) -> int:
        with self._lock:
            return sum(len(s.parked) for s in self._sessions.values())

    def parked_bytes(self) -> int:
        with self._lock:
            return self._bytes

    # ── 안쪽 ─────────────────────────────────────────────────────────────

    def _arm(self, session_id: int, s: _Session, first_delay: float | None = None) -> bool:
        """락을 쥔 채 부른다. 이미 타이머가 있으면 그대로 둔다. 완료 통보의 기한이 간격보다 가까우면 그때 울린다."""
        if s.timer_on:
            return True
        now = time.monotonic()
        interval = settings.POSE_RETRY_INTERVAL_SEC if first_delay is None else first_delay
        delay = min([interval, *(h.until - now for h in s.held if h.until > now)])
        try:
            self._start_timer(delay, self._tick, (session_id,))
        except Exception:
            logger.exception("[AI → Spring] 좌표 재시도 타이머를 만들지 못했다 (session=%s)", session_id)
            return False
        s.timer_on = True
        return True

    def _take_ready(self, session_id: int, s: _Session, force: bool = False) -> list[_Held]:
        """락을 쥔 채 부른다. 지금 내보낼 완료 통보를 꺼내고, 남은 일이 없으면 세션을 지운다."""
        now = time.monotonic()
        done = force or not s.waiting()
        ready = [h for h in s.held if force or h.due(now, done)]
        s.held = [h for h in s.held if h not in ready]
        if not s.waiting() and not s.held and not s.timer_on:
            self._sessions.pop(session_id, None)
        return ready

    def _run(self, session_id: int, ready: list[_Held]) -> None:
        """락 밖에서 부른다. 넘기지 못한 완료 통보는 다시 맡아 다음 타이머에 넘긴다."""
        for h in ready:
            try:
                h.send()
                continue
            except Exception:
                logger.exception("[AI → Spring] 맡아 둔 완료 통보를 내보내지 못했다 (session=%s)", session_id)
            h.attempts += 1
            h.not_before = time.monotonic() + settings.POSE_RETRY_INTERVAL_SEC
            with self._lock:
                s = self._sessions.setdefault(session_id, _Session())
                s.held.append(h)
                if h.attempts < _HANDOVER_MAX_ATTEMPTS and self._arm(session_id, s):
                    continue
                s.held.remove(h)
                if not s.waiting() and not s.held and not s.timer_on:
                    self._sessions.pop(session_id, None)
            logger.error("[AI → Spring] 완료 통보를 내보내지 못해 결과가 유실된다 (session=%s)", session_id)
            metrics.record_callback("CompleteAnalysis", "exhausted")

    def _tick(self, session_id: int) -> None:
        """타이머 스레드에서 돈다. 앞에서부터 보내고, 한 번 막히면 멈추고 다음 타이머를 건다."""
        try:
            self._drain(session_id)
        except Exception:
            logger.exception("[AI → Spring] 좌표 늦은 재시도 중 예외 (session=%s)", session_id)
        with self._lock:
            s = self._sessions[session_id]
            s.timer_on = False
            # 다음 시도가 창 안에 못 드는 묶음은 여기서 끝낸다.
            self._drop_expired(session_id, s, time.monotonic() + settings.POSE_RETRY_INTERVAL_SEC)
            ready = self._take_ready(session_id, s)
            if (s.parked or s.held) and not self._arm(session_id, s):
                while s.parked:
                    self._drop_head(session_id, s, "다음 타이머를 만들지 못했다")
                ready += self._take_ready(session_id, s, force=True)
        self._run(session_id, ready)

    def _drain(self, session_id: int) -> None:
        while True:
            # 시도마다 먼저 기한을 본다 — 좌표가 느리게 이어서 가는 동안에도 완료 통보가 기한을 넘기지 않게.
            with self._lock:
                s = self._sessions[session_id]
                self._drop_expired(session_id, s, time.monotonic())
                ready = self._take_ready(session_id, s)
                head = s.parked[0] if s.parked else None
            self._run(session_id, ready)
            if head is None:
                return
            outcome = self._send_once(head.request, head.metadata)  # 락 밖 — 최대 데드라인만큼 걸린다
            if outcome == "exhausted":
                metrics.record_callback(_RPC, "retried")
                return
            with self._lock:
                s.parked.popleft()  # 꺼내는 곳은 이 타이머뿐이라 맨 앞은 여전히 head 다
                self._bytes -= head.size
            head.done()

    def _drop_expired(self, session_id: int, s: _Session, at: float) -> None:
        """락을 쥔 채 부른다. `at` 시각에 창이 끝나 있을 묶음을 버린다."""
        while s.parked and at >= s.parked[0].deadline:
            self._drop_head(session_id, s, "늦은 재시도 창을 다 썼다")

    def _drop_head(self, session_id: int, s: _Session, why: str) -> None:
        batch = s.parked.popleft()
        self._bytes -= batch.size
        batch.done()
        logger.error("[AI → Spring] PoseData 배치 최종 실패 — 회차 기록이 유실된다 (session=%s): %s", session_id, why)
        metrics.record_callback(_RPC, "exhausted")
