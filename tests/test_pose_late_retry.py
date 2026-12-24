"""회차 좌표의 늦은 재시도(app/grpc/pose_late_retry.py) — 타이머를 손으로 울려 규칙만 본다. 실제 단절은 test_pose_outage.py."""
from __future__ import annotations

import pytest
from prometheus_client import REGISTRY

import exercise_pb2
from app.config import settings
from app.grpc import pose_late_retry
from app.grpc.pose_late_retry import PoseLateRetry


def _count(outcome: str) -> float:
    return REGISTRY.get_sample_value(
        "shadowfit_ai_spring_callback_total", {"rpc": "SavePoseDataBatch", "outcome": outcome}) or 0.0


class _Rig:
    def __init__(self, monkeypatch) -> None:
        self.now = 1000.0
        self.alive = False              # 백엔드가 답하는가
        self.sent: list[tuple[int, int]] = []
        self.timers: list[tuple[float, object, tuple]] = []
        self.timer_error = False
        monkeypatch.setattr(pose_late_retry.time, "monotonic", lambda: self.now)
        monkeypatch.setattr(settings, "POSE_RETRY_WINDOW_SEC", 600)
        monkeypatch.setattr(settings, "POSE_RETRY_INTERVAL_SEC", 30)
        monkeypatch.setattr(settings, "POSE_RETRY_MAX_BYTES", 10_000)
        self.line = PoseLateRetry(self._send, self._start)

    def _start(self, delay, fn, args) -> None:
        if self.timer_error:
            raise RuntimeError("can't start new thread")
        self.timers.append((self.now + delay, fn, args))

    def _send(self, request, _metadata) -> str:
        if not self.alive:
            return "exhausted"
        self.sent.append((request.session_id, request.pose_data[0].rep_number))
        return "ok"

    def park(self, session: int, rep: int, size: int = 0) -> bool:
        return self.line.park(session, exercise_pb2.PoseDataBatchRequest(
            session_id=session,
            pose_data=[exercise_pb2.PoseDataRequest(rep_number=rep, joint_coordinates="x" * size)]), ())

    def fire(self) -> None:
        """가장 이른 타이머 하나를 울린다."""
        self.timers.sort(key=lambda t: t[0])
        at, fn, args = self.timers.pop(0)
        self.now = max(self.now, at)
        fn(*args)


@pytest.fixture
def rig(monkeypatch):
    return _Rig(monkeypatch)


def test_돌아오면_회차_순서대로_한_번에_보내고_아무것도_남기지_않는다(rig) -> None:
    for rep in (4, 5, 6):
        assert rig.park(1, rep)
    assert len(rig.timers) == 1, "세션당 타이머는 하나"
    rig.fire()
    assert rig.sent == [] and rig.line.parked_count() == 3
    rig.alive = True
    rig.fire()
    assert rig.sent == [(1, 4), (1, 5), (1, 6)]
    assert rig.timers == [] and rig.line.parked_bytes() == 0 and rig.line._sessions == {}


def test_완료_통보는_좌표를_다_보낸_뒤에_나간다(rig) -> None:
    rig.park(1, 4)
    assert rig.line.hold(1, lambda: rig.sent.append((1, "완료")), 570)
    rig.fire()
    assert rig.sent == []
    rig.alive = True
    rig.fire()
    assert rig.sent == [(1, 4), (1, "완료")]


def test_전송_큐에_서_있는_묶음이_있어도_완료_통보는_기다린다(rig) -> None:
    """앞 회차는 다 보냈는데 다음 묶음이 아직 큐에 있으면, 완료가 그 묶음을 앞지르면 안 된다."""
    rig.line.expect(1)
    assert rig.line.hold(1, lambda: rig.sent.append((1, "완료")), 570)
    assert rig.sent == []
    rig.line.settle(1)
    assert rig.sent == [(1, "완료")]
    rig.fire()                             # 걸려 있던 타이머는 할 일 없이 끝난다
    assert rig.timers == [] and rig.line._sessions == {}


def test_남은_좌표가_없으면_완료_통보를_맡지_않는다(rig) -> None:
    assert rig.line.hold(1, lambda: None, 570) is False


def test_좌표가_끝내_안_가도_정한_시각에는_완료_통보를_내보낸다(rig) -> None:
    sent_at: list[float] = []
    start = rig.now
    rig.park(1, 4)
    rig.line.hold(1, lambda: sent_at.append(rig.now - start), 570)
    lost = _count("exhausted")
    while rig.timers:
        rig.fire()
    assert sent_at == [570]
    assert _count("exhausted") == lost + 1 and rig.line.parked_bytes() == 0


def test_완료_통보가_계속_터지면_세_번에서_멈추고_세션을_남기지_않는다(rig) -> None:
    calls: list[int] = []

    def boom() -> None:
        calls.append(1)
        raise RuntimeError("풀 없음")

    rig.park(1, 4)
    rig.line.hold(1, boom, 570)
    rig.alive = True
    while rig.timers:
        rig.fire()
    assert calls == [1, 1, 1] and rig.line._sessions == {}


def test_메모리_상한을_넘는_묶음은_맡지_않고_다른_세션의_것은_지킨다(rig) -> None:
    assert rig.park(1, 4, size=6_000)
    assert rig.park(2, 1, size=6_000) is False
    assert rig.line.parked_count() == 1 and rig.line.parked_bytes() < 10_000
    rig.alive = True
    rig.fire()
    assert rig.sent == [(1, 4)]
    assert rig.park(2, 1, size=6_000), "비면 다시 맡는다"


def test_타이머를_못_만들면_맡지_않는다(rig) -> None:
    rig.timer_error = True
    assert rig.park(1, 4) is False
    assert rig.line.parked_bytes() == 0 and rig.line._sessions == {}


def test_다음_타이머를_못_만들면_유실로_세고_완료_통보는_바로_내보낸다(rig) -> None:
    sent: list[str] = []
    rig.park(1, 4)
    rig.line.hold(1, lambda: sent.append("완료"), 570)
    rig.timer_error = True
    lost = _count("exhausted")
    rig.fire()
    assert sent == ["완료"] and _count("exhausted") == lost + 1
    assert rig.line.parked_bytes() == 0 and rig.line._sessions == {}


def test_창이_0_이면_맡지도_미루지도_않는다(rig, monkeypatch) -> None:
    monkeypatch.setattr(settings, "POSE_RETRY_WINDOW_SEC", 0)
    assert rig.park(1, 4) is False
    rig.line.expect(1)
    assert rig.line.hold(1, lambda: None, 570) is False


# ── PR #1257 리뷰에서 나온 것 ─────────────────────────────────────────────


def test_시도마다_5초씩_걸려도_완료_통보는_기한에서_한_번의_시도_이상_늦지_않는다(rig, monkeypatch) -> None:
    def slow(_request, _metadata) -> str:
        rig.now += 5
        return "exhausted"

    monkeypatch.setattr(rig.line, "_send_once", slow)
    sent_at: list[float] = []
    start = rig.now
    rig.park(1, 4)
    rig.line.hold(1, lambda: sent_at.append(rig.now - start), 570)
    while rig.timers:
        rig.fire()
    assert len(sent_at) == 1 and 570 <= sent_at[0] <= 575


def test_좌표가_느리게_이어서_가는_중에도_기한이_되면_완료_통보를_내보낸다(rig, monkeypatch) -> None:
    def slow_ok(request, _metadata) -> str:
        rig.now += 5
        rig.sent.append((1, request.pose_data[0].rep_number))
        return "ok"

    monkeypatch.setattr(rig.line, "_send_once", slow_ok)
    for rep in range(1, 7):
        rig.park(1, rep)
    rig.line.hold(1, lambda: rig.sent.append((1, "완료")), 40)
    rig.fire()          # 30초에 시작 → 두 묶음 뒤 40초
    assert rig.sent[:4] == [(1, 1), (1, 2), (1, "완료"), (1, 3)]


def test_창이_지난_묶음은_보내지_않고_유실로_센다(rig, monkeypatch) -> None:
    monkeypatch.setattr(settings, "POSE_RETRY_WINDOW_SEC", 31)
    rig.park(1, 4)
    rig.alive = True
    lost = _count("exhausted")
    rig.now += 32       # 타이머가 늦게 울렸다
    rig.fire()
    assert rig.sent == [] and _count("exhausted") == lost + 1
    assert rig.line.parked_bytes() == 0 and rig.line._sessions == {}


def test_완료_통보를_내보내다_실패하면_다음_타이머에_다시_내보낸다(rig) -> None:
    calls: list[int] = []

    def flaky() -> None:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("can't start new thread")

    rig.park(1, 4)
    rig.line.hold(1, flaky, 570)
    rig.alive = True
    rig.fire()
    assert calls == [1] and len(rig.timers) == 1
    rig.fire()
    assert calls == [1, 1] and rig.timers == [] and rig.line._sessions == {}


def test_전송_큐에_못_세우면_대기_수를_남기지_않고_다음_제출은_다시_돈다(monkeypatch) -> None:
    from app.api.endpoints import frame_common
    from app.grpc import session_sender

    class _BrokenOnce:
        broken = True

        def submit(self, fn, *args) -> None:
            if self.broken:
                self.broken = False
                raise RuntimeError("can't start new thread")
            fn(*args)

    q = session_sender.SessionSendQueue(_BrokenOnce())
    session_sender.set_session_sender(q)
    sent: list[int] = []
    monkeypatch.setattr(frame_common.spring_client, "report_pose_data_batch", lambda sid, _d: sent.append(sid))
    with pytest.raises(RuntimeError):
        frame_common._send_pose_batch_later(77, [])
    assert q.pending(77) == 0 and q.wait_idle(77, 0)
    assert 77 not in frame_common.pose_line._sessions
    frame_common._send_pose_batch_later(77, [])
    assert sent == [77] and 77 not in frame_common.pose_line._sessions


def test_완료_통보의_늦은_재시도를_꺼도_좌표가_먼저_간다(monkeypatch) -> None:
    from unittest import mock

    from app.grpc import exercise_servicer
    from app.grpc.session_state import SessionState

    monkeypatch.setattr(settings, "COMPLETE_RETRY_WINDOW_SEC", 0)
    monkeypatch.setattr(settings, "POSE_RETRY_WINDOW_SEC", 600)
    monkeypatch.setattr(settings, "POSE_RETRY_INTERVAL_SEC", 30)
    state = SessionState(session_id=78, exercise_id=1, exercise_type="squat")
    with mock.patch.object(exercise_servicer.pose_line, "hold", return_value=True) as hold, \
            mock.patch.object(exercise_servicer.spring_client, "report_complete_analysis") as report:
        exercise_servicer._send_complete_analysis(state)
    assert hold.call_args.kwargs["max_wait"] == 570
    report.assert_not_called()
