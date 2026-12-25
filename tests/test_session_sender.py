"""rep 전송 큐 (#676) — 응답을 기다리게 하지 않고, 세션 안 순서를 지키고, 완료 보고 전에 다 보낸다."""
from __future__ import annotations

import threading
import time
from unittest import mock

from app.grpc.callback_pool import CallbackPool
from app.grpc.session_sender import SessionSendQueue


def _queue(workers: int = 4) -> SessionSendQueue:
    return SessionSendQueue(CallbackPool(workers, name="test-send"))


def test_넣는_쪽은_전송이_끝나기를_기다리지_않는다() -> None:
    q = _queue()
    gate = threading.Event()
    started = time.monotonic()
    q.submit(1, gate.wait, 5)
    assert time.monotonic() - started < 0.1
    assert q.pending(1) == 1
    gate.set()
    assert q.wait_idle(1, 2)
    assert q.pending(1) == 0


def test_같은_세션은_넣은_순서대로_하나씩_돈다() -> None:
    q = _queue(workers=4)
    seen: list[int] = []
    running = {"now": 0, "max": 0}
    lock = threading.Lock()

    def job(n: int) -> None:
        with lock:
            running["now"] += 1
            running["max"] = max(running["max"], running["now"])
        time.sleep(0.01)
        seen.append(n)
        with lock:
            running["now"] -= 1

    for n in range(20):
        q.submit(7, job, n)
    assert q.wait_idle(7, 5)
    assert seen == list(range(20))
    assert running["max"] == 1  # 워커가 넷이어도 한 세션은 동시에 둘이 안 돈다


def test_세션끼리는_서로_기다리지_않는다() -> None:
    q = _queue(workers=2)
    stuck = threading.Event()
    done = threading.Event()
    q.submit(1, stuck.wait, 5)          # 세션 1 은 Spring 이 안 답하는 중
    q.submit(2, done.set)               # 세션 2 는 그와 상관없이 나간다
    assert done.wait(1)
    stuck.set()
    assert q.wait_idle(1, 2)


def test_한_세션이_밀려도_다른_세션이_번갈아_돈다() -> None:
    """워커 하나여도 세션 1 의 긴 줄이 세션 2 를 끝까지 막지 않는다 — 작업 하나 돌고 다시 줄을 선다."""
    q = _queue(workers=1)
    order: list[str] = []
    for n in range(3):
        q.submit(1, order.append, f"a{n}")
    q.submit(2, order.append, "b0")
    assert q.wait_idle(1, 2) and q.wait_idle(2, 2)
    assert order.index("b0") < order.index("a2")


def test_작업_하나가_예외를_내도_그_세션_다음_작업은_돈다() -> None:
    q = _queue()
    seen: list[str] = []

    def boom() -> None:
        raise RuntimeError("spring 거절")

    q.submit(3, boom)
    q.submit(3, seen.append, "next")
    assert q.wait_idle(3, 2)
    assert seen == ["next"]


def test_줄이_없으면_wait_idle_은_바로_참() -> None:
    assert _queue().wait_idle(99, 0)


def test_시간_안에_못_비우면_거짓() -> None:
    q = _queue()
    gate = threading.Event()
    q.submit(4, gate.wait, 5)
    assert q.wait_idle(4, 0.05) is False
    gate.set()
    assert q.wait_idle(4, 2)


def test_rep_완성_응답은_Spring_이_느려도_기다리지_않는다() -> None:
    """pose.finish_rep — 묶음 전송이 오래 걸려도 함수는 바로 돌아온다(그 뒤에 응답이 나간다)."""
    from app.api.endpoints import frame_common as pose_endpoint
    from app.grpc import session_sender
    from app.grpc.session_state import SessionState

    q = _queue()
    session_sender.set_session_sender(q)
    gate = threading.Event()
    calls: list[str] = []

    def slow_batch(session_id, pose_data):
        gate.wait(5)
        calls.append("batch")

    def flush(_state):
        calls.append("flush")

    state = SessionState(session_id=11, exercise_id=1, exercise_type="squat")
    rep = mock.Mock(sync_rate=80.0, feedback_message="자세 양호", rep_number=1)
    with mock.patch.object(pose_endpoint.spring_client, "report_pose_data_batch", slow_batch), \
            mock.patch.object(pose_endpoint, "flush_pending_feedback", flush):
        started = time.monotonic()
        pose_endpoint.finish_rep(state, rep, [])
        assert time.monotonic() - started < 0.5
        assert calls == []                      # 아직 안 나갔다 — 응답이 먼저다
        gate.set()
        assert q.wait_idle(11, 2)
    assert calls == ["batch", "flush"]          # 묶음 다음에 피드백 재전송


def test_완료_보고는_남은_rep_전송이_끝난_뒤에_나간다() -> None:
    from app.grpc import exercise_servicer, session_sender
    from app.grpc.session_state import SessionState

    q = _queue()
    session_sender.set_session_sender(q)
    order: list[str] = []
    gate = threading.Event()

    def last_batch() -> None:
        gate.wait(5)
        order.append("batch")

    state = SessionState(session_id=12, exercise_id=1, exercise_type="squat")
    q.submit(12, last_batch)
    threading.Timer(0.2, gate.set).start()
    with mock.patch.object(exercise_servicer.spring_client, "report_complete_analysis",
                           lambda **_kw: order.append("complete")), \
            mock.patch("app.api.endpoints.frame_common.flush_pending_feedback", lambda _s: order.append("flush")):
        exercise_servicer._send_complete_analysis(state)
    assert order == ["batch", "flush", "complete"]


def test_완료_보고는_상한을_넘기면_기다리지_않고_나간다(monkeypatch) -> None:
    from app.config import settings
    from app.grpc import exercise_servicer, session_sender
    from app.grpc.session_state import SessionState

    q = _queue()
    session_sender.set_session_sender(q)
    monkeypatch.setattr(settings, "STOP_SEND_DRAIN_TIMEOUT_SEC", 0.1)
    gate = threading.Event()
    q.submit(13, gate.wait, 5)
    sent: list[str] = []
    state = SessionState(session_id=13, exercise_id=1, exercise_type="squat")
    with mock.patch.object(exercise_servicer.spring_client, "report_complete_analysis",
                           lambda **_kw: sent.append("complete")), \
            mock.patch("app.api.endpoints.frame_common.flush_pending_feedback", lambda _s: None):
        exercise_servicer._send_complete_analysis(state)
    assert sent == ["complete"]
    gate.set()


def _complete(session_id: int, flush) -> list[str]:
    from app.grpc import exercise_servicer
    from app.grpc.session_state import SessionState

    sent: list[str] = []
    state = SessionState(session_id=session_id, exercise_id=1, exercise_type="squat")
    with mock.patch.object(exercise_servicer.spring_client, "report_complete_analysis",
                           lambda **_kw: sent.append("complete")), \
            mock.patch("app.api.endpoints.frame_common.flush_pending_feedback", flush):
        exercise_servicer._send_complete_analysis(state)
    return sent


def test_전송_줄이_아직_돌면_피드백을_따로_비우지_않는다(monkeypatch) -> None:
    """줄에 남은 작업도 같은 버퍼를 비운다 — 두 스레드가 같이 꺼내면 한쪽이 빈 목록에서 터진다(2026-12-25)."""
    from app.config import settings
    from app.grpc import session_sender

    q = _queue()
    session_sender.set_session_sender(q)
    monkeypatch.setattr(settings, "STOP_SEND_DRAIN_TIMEOUT_SEC", 0.1)
    gate = threading.Event()
    q.submit(14, gate.wait, 5)
    flushed: list[int] = []
    assert _complete(14, lambda _s: flushed.append(1)) == ["complete"]
    assert flushed == []
    gate.set()


def test_피드백_비우기가_터져도_완료_보고는_나간다() -> None:
    from app.grpc import session_sender

    session_sender.set_session_sender(_queue())

    def boom(_state):
        raise IndexError("pop from empty list")

    assert _complete(15, boom) == ["complete"]
