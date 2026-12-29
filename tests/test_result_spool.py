"""파일 보관(app/grpc/result_spool.py)과 되살리기(result_recovery.py)의 규칙. 프로세스를 정말 죽이는 시험은 test_result_spool_kill.py."""
from __future__ import annotations

import os
import time
from pathlib import Path
from unittest import mock

from app.grpc import transport as grpc
import pytest
from prometheus_client import REGISTRY

import exercise_pb2
from app.config import settings
from app.grpc import exercise_servicer, result_recovery, result_spool, spring_client
from app.grpc.pose_late_retry import PoseLateRetry
from app.grpc.result_spool import COMPLETE, POSE, ResultSpool, Tail
from app.grpc.session_state import get_registry
from tests.test_rejected_attempts import _REFERENCE_POSES


def _pose(session: int, rep: int, sec: float = 0.0, size: int = 0):
    return exercise_pb2.PoseDataBatchRequest(session_id=session, pose_data=[
        exercise_pb2.PoseDataRequest(rep_number=rep, timestamp_sec=sec, joint_coordinates="x" * size)])


def _complete(session: int, reps: int):
    return exercise_pb2.SessionCompleteRequest(session_id=session, total_reps=reps)


def _event(name: str) -> float:
    return REGISTRY.get_sample_value("shadowfit_ai_spool_events_total", {"event": name}) or 0.0


def _files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file())


@pytest.fixture
def spool(tmp_path):
    s = ResultSpool(tmp_path)
    s.load()
    return s


# ── 저장과 읽기 ───────────────────────────────────────────────────────────


def test_저장한_순서대로_같은_내용이_돌아온다(spool, tmp_path) -> None:
    for rep in (1, 2, 3):
        assert spool.save_pose(7, _pose(7, rep, rep * 4.0), f"cid-{rep}")
    spool.save_complete(7, _complete(7, 3), "cid-c")
    got = ResultSpool(tmp_path).load()
    assert [(g.kind, g.cid) for g in got] == [(POSE, "cid-1"), (POSE, "cid-2"), (POSE, "cid-3"), (COMPLETE, "cid-c")]
    assert got[1].request == _pose(7, 2, 8.0) and got[3].request == _complete(7, 3)
    assert abs(got[0].created - time.time()) < 5


def test_시계가_뒤로_가도_순서와_이름이_섞이지_않는다(spool, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(result_spool.time, "time_ns", mock.Mock(side_effect=[5000, 5000, 100]))
    for rep in (1, 2, 3):
        spool.save_pose(7, _pose(7, rep), "c")
    assert [g.request.pose_data[0].rep_number for g in ResultSpool(tmp_path).load()] == [1, 2, 3]


def test_완료_통보는_세션당_하나만_남고_처음_저장한_시각을_지킨다(spool, tmp_path) -> None:
    first = spool.save_complete(7, _complete(7, 3), "c")
    assert spool.save_complete(7, _complete(7, 5), "c") == first
    [got] = ResultSpool(tmp_path).load()
    assert got.request.total_reps == 5
    spool.remove_complete(7)
    assert _files(tmp_path) == [] and spool.file_count() == 0 and spool._bytes == 0


@pytest.mark.parametrize("breakage", ["empty", "cut", "flip", "tmp", "name"])
def test_깨진_파일은_버리고_나머지는_되살린다(spool, tmp_path, breakage) -> None:
    bad = spool.save_pose(7, _pose(7, 1, size=100), "c")
    spool.save_pose(7, _pose(7, 2), "c")
    data = bad.read_bytes()
    if breakage == "empty":
        bad.write_bytes(b"")           # protobuf 로는 «정상인 빈 메시지» 다
    elif breakage == "cut":
        bad.write_bytes(data[:-10])
    elif breakage == "flip":
        bad.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    elif breakage == "tmp":
        bad.rename(bad.with_name(bad.name + ".tmp"))
    else:
        bad.rename(bad.with_name("what"))
    before = _event("corrupt")
    got = ResultSpool(tmp_path).load()
    assert [g.request.pose_data[0].rep_number for g in got] == [2]
    assert _event("corrupt") == before + 1 and len(_files(tmp_path)) == 1


@pytest.mark.parametrize("fail_at", ["write_bytes", "replace"])
def test_저장이_실패해도_던지지_않고_찌꺼기를_남기지_않는다(spool, tmp_path, monkeypatch, fail_at) -> None:
    before = _event("save_failed")
    monkeypatch.setattr(Path, fail_at, mock.Mock(side_effect=OSError(28, "No space left on device")))
    assert spool.save_pose(7, _pose(7, 1), "c") is None
    monkeypatch.undo()
    assert _event("save_failed") == before + 1
    assert _files(tmp_path) == [] and spool.file_count() == 0 and spool._bytes == 0


def test_상한을_넘으면_저장하지_않고_지우면_다시_받는다(spool, monkeypatch) -> None:
    monkeypatch.setattr(settings, "POSE_RETRY_MAX_BYTES", 10_000)
    first = spool.save_pose(7, _pose(7, 1, size=6_000), "c")
    assert spool.save_pose(7, _pose(7, 2, size=6_000), "c") is None
    spool.remove(first)
    assert spool.save_pose(7, _pose(7, 2, size=6_000), "c")


def test_폴더를_쓸_수_없으면_오류를_세고_빈손으로_시작한다(tmp_path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("폴더가 아니다")
    before = _event("unavailable")
    s = ResultSpool(blocker)
    assert s.load() == [] and _event("unavailable") == before + 1
    assert s.save_pose(7, _pose(7, 1), "c") is None


def test_워커마다_제_폴더만_읽고_주인_없는_폴더는_나머지로_맡는다(tmp_path) -> None:
    for w in range(3):
        s = ResultSpool(tmp_path, w, 3)
        s.load()
        s.save_pose(w + 1, _pose(w + 1, 1), "c")
    assert [g.request.session_id for g in ResultSpool(tmp_path, 1, 3).load()] == [2]
    # 워커를 2개로 줄이면 2번 폴더는 0번이 맡는다
    assert [g.request.session_id for g in ResultSpool(tmp_path, 0, 2).load()] == [1, 3]


def test_꺼져_있으면_아무것도_하지_않는다() -> None:
    s = ResultSpool(None)
    assert not s.enabled and s.load() == [] and s.save_pose(7, _pose(7, 1), "c") is None and s.tail(7) is None
    s.remove(None)
    s.remove_complete(7)


def test_늦은_재시도가_꺼져_있으면_보관도_켜지지_않는다(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(settings, "AI_SPOOL_DIR", str(tmp_path))
    monkeypatch.setattr(settings, "POSE_RETRY_WINDOW_SEC", 0)
    assert not result_spool._from_settings().enabled
    monkeypatch.setattr(settings, "POSE_RETRY_WINDOW_SEC", 600)
    assert result_spool._from_settings().enabled


# ── 전송 연결 ─────────────────────────────────────────────────────────────


class _RpcError(grpc.RpcError):
    def __init__(self, code) -> None:
        self._code = code

    def code(self):
        return self._code

    def details(self) -> str:
        return ""


class _Rig:
    """Spring 스텁과 타이머를 손으로 쥔다."""

    def __init__(self, monkeypatch, root: Path) -> None:
        self.root = root
        self.error: grpc.RpcError | None = _RpcError(grpc.StatusCode.UNAVAILABLE)
        self.sent: list[tuple] = []          # (종류, 세션, 회차 또는 총 횟수, metadata)
        self.timers: list[tuple[float, object, tuple]] = []
        monkeypatch.setattr(settings, "POSE_RETRY_WINDOW_SEC", 600)
        monkeypatch.setattr(settings, "POSE_RETRY_INTERVAL_SEC", 30)
        monkeypatch.setattr(settings, "COMPLETE_RETRY_WINDOW_SEC", 600)
        monkeypatch.setattr(settings, "INTERNAL_API_TOKEN", "secret-token-value")
        monkeypatch.setattr(spring_client, "_POSE_BATCH_BACKOFF_SECONDS", (0, 0))
        monkeypatch.setattr(spring_client, "_COMPLETE_BACKOFF_SECONDS", (0, 0))
        stub = mock.Mock()
        stub.SavePoseDataBatch = lambda r, **kw: self._rpc(("pose", r.session_id, r.pose_data[0].rep_number, kw["metadata"]))
        stub.CompleteAnalysis = lambda r, **kw: self._rpc(("complete", r.session_id, r.total_reps, kw["metadata"]))
        monkeypatch.setattr(spring_client, "get_stub", lambda: stub)
        monkeypatch.setattr(spring_client, "_start_timer", self._start)
        monkeypatch.setattr(exercise_servicer, "_complete_callback_pool", mock.Mock(submit=lambda fn, *a: fn(*a)))
        self.monkeypatch = monkeypatch
        self.restart()

    def _rpc(self, what):
        if self.error is not None:
            raise self.error
        self.sent.append(what)
        return mock.Mock(success=True)

    def _start(self, delay, fn, args=()) -> None:
        self.timers.append((delay, fn, args))

    def restart(self) -> int:
        """프로세스가 죽고 다시 뜬 것처럼 — 메모리의 재시도 줄·타이머·세션 상태는 사라지고 파일만 남는다."""
        self.timers.clear()
        line = PoseLateRetry(spring_client._send_pose_once, lambda d, f, a=(): self._start(d, f, a))
        for module in (spring_client, exercise_servicer, exercise_servicer_frame_common()):
            self.monkeypatch.setattr(module, "pose_line", line)
        self.monkeypatch.setattr(result_spool, "_spool", ResultSpool(self.root))
        self.monkeypatch.setattr(get_registry(), "_recently_stopped", {})   # 다른 시험이 종료한 같은 번호도 여기 남아 있다
        return result_recovery.recover_saved_results()

    def fire(self) -> None:
        pending, self.timers[:] = list(self.timers), []
        for _delay, fn, args in pending:
            fn(*args)

    def order(self) -> list[tuple]:
        return [s[:3] for s in self.sent]


def exercise_servicer_frame_common():
    from app.api.endpoints import frame_common
    return frame_common


@pytest.fixture
def rig(monkeypatch, tmp_path):
    return _Rig(monkeypatch, tmp_path)


def _send(session: int, rep: int) -> None:
    exercise_servicer_frame_common()._send_pose_batch_later(
        session, [exercise_pb2.PoseDataRequest(rep_number=rep, timestamp_sec=rep * 4.0)])


def test_바로_받으면_파일이_남지_않는다(rig, tmp_path) -> None:
    rig.error = None
    _send(7, 1)
    assert rig.order() == [("pose", 7, 1)] and _files(tmp_path) == []


def test_영구_거절이면_파일을_지운다(rig, tmp_path) -> None:
    rig.error = _RpcError(grpc.StatusCode.NOT_FOUND)
    _send(7, 1)
    assert _files(tmp_path) == []


def test_재시작_뒤_회차_순서대로_보내고_파일을_지운다(rig, tmp_path) -> None:
    for rep in (1, 2, 3):
        _send(7, rep)
    assert len(_files(tmp_path)) == 3 and rig.sent == []
    assert rig.restart() == 3
    assert rig.timers[0][0] == result_recovery._FIRST_DELAY_SEC, "간격 30초를 다 기다리지 않는다"
    rig.error = None
    rig.fire()
    assert rig.order() == [("pose", 7, 1), ("pose", 7, 2), ("pose", 7, 3)] and _files(tmp_path) == []


def test_토큰은_파일에_없고_보낼_때_새로_붙이며_추적_ID_는_이어진다(rig, tmp_path) -> None:
    from app.grpc.correlation import set_correlation_id

    set_correlation_id("req-abc")
    _send(7, 1)
    [path] = _files(tmp_path)
    assert b"secret-token" not in path.read_bytes() and b"Bearer" not in path.read_bytes()
    rig.restart()
    rig.error = None
    rig.monkeypatch.setattr(settings, "INTERNAL_API_TOKEN", "rotated-value")
    rig.restart()
    rig.fire()
    metadata = dict(rig.sent[0][3])
    assert metadata["x-request-id"] == "req-abc" and "rotated-value" in metadata["authorization"]


def test_완료_통보는_되살린_좌표_뒤에_간다(rig, tmp_path) -> None:
    _send(7, 1)
    _send(7, 2)
    result_spool.get_spool().save_complete(7, _complete(7, 2), "c")
    rig.error = None
    rig.restart()
    assert rig.sent == [], "좌표가 남아 있는데 완료 통보가 먼저 갔다"
    rig.fire()
    assert rig.order() == [("pose", 7, 1), ("pose", 7, 2), ("complete", 7, 2)] and _files(tmp_path) == []


def _age(root: Path, sec: float) -> None:
    for p in _files(root):
        ns, rest = p.name.split("-", 1)
        os.rename(p, p.with_name(f"{int(ns) - int(sec * 1e9):020d}-{rest}"))


def test_기한은_처음_저장한_때부터_센다(rig, tmp_path) -> None:
    _send(7, 1)
    _age(tmp_path, 590)
    rig.restart()
    [batch] = spring_client.pose_line._sessions[7].parked
    assert 5 < batch.deadline - time.monotonic() <= 10


def test_기한이_지난_좌표는_버리고_완료_통보는_한_번_보낸다(rig, tmp_path) -> None:
    _send(7, 1)
    result_spool.get_spool().save_complete(7, _complete(7, 1), "c")
    _age(tmp_path, 700)
    before = _event("expired")
    rig.error = None
    assert rig.restart() == 1
    assert rig.order() == [("complete", 7, 1)] and _files(tmp_path) == [] and _event("expired") == before + 1


def test_기한이_지난_완료_통보가_실패하면_다시_걸지_않고_지운다(rig, tmp_path) -> None:
    result_spool.get_spool().save_complete(7, _complete(7, 1), "c")
    _age(tmp_path, 700)
    rig.restart()
    assert rig.sent == [] and rig.timers == [] and _files(tmp_path) == []


def test_저장이_안_돼도_메모리로는_그대로_보낸다(rig, monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(ResultSpool, "save_pose", lambda *a: None)
    _send(7, 1)
    rig.error = None
    rig.fire()
    assert rig.order() == [("pose", 7, 1)]


# ── 재시작 뒤에 온 이어하기와 종료 ────────────────────────────────────────


def _stop(session: int):
    return exercise_servicer.ExerciseServicer().StopAnalysis(exercise_pb2.StopRequest(session_id=session), mock.Mock())


def _reattach(session: int, reps: int, sec: float):
    return exercise_servicer.ExerciseServicer().ReattachAnalysis(exercise_pb2.ReattachRequest(
        session_id=session, exercise_id=1, reference_poses=_REFERENCE_POSES, initial_rep_count=reps, elapsed_sec=sec), mock.Mock())


def test_운동_중에_재시작한_세션의_종료는_남은_회차를_먼저_보내고_완료한다(rig, tmp_path) -> None:
    for rep in (4, 5):
        _send(9101, rep)
    rig.restart()
    rig.error = None
    assert _stop(9101).success
    assert rig.sent == []
    assert _stop(9101).success, "재송신도 성공으로 답한다"
    rig.fire()
    assert rig.order() == [("pose", 9101, 4), ("pose", 9101, 5), ("complete", 9101, 5)] and _files(tmp_path) == []


def test_남은_것이_없는_세션의_종료는_예전처럼_실패로_답한다(rig) -> None:
    assert not _stop(9102).success


def test_종료를_받은_뒤_재시작한_세션의_재송신은_성공으로_답한다(rig) -> None:
    result_spool.get_spool().save_complete(9103, _complete(9103, 3), "c")
    rig.restart()
    assert _stop(9103).success


@pytest.mark.parametrize("delivered", [False, True])
@pytest.mark.parametrize("spring_reps,expected", [(0, 5), (3, 5), (8, 8)])
def test_이어하기는_Spring_과_파일_중_더_나아간_쪽에서_잇는다(rig, spring_reps, expected, delivered) -> None:
    """Spring 은 3회까지만 안다. 3부터 다시 세면 다음 회차가 4번이 되어 파일의 4회째와 합쳐진다."""
    sid = 9110
    for rep in (4, 5):
        _send(sid, rep)
    rig.restart()
    if delivered:      # Spring 이 횟수를 읽은 뒤 이어하기가 오기 전에 좌표가 도착한 틈
        rig.error = None
        rig.fire()
    try:
        assert _reattach(sid, spring_reps, 1.0).success
        state = get_registry().get(sid)
        assert state.rep_count == expected and state.elapsed_offset_sec == 20.0
        assert not state.judged_by_one_rule   # Spring 이 0회로 알아도 파일의 회차는 앞 프로세스가 판정했다
        assert result_spool.get_spool().tail(sid) is None
    finally:
        get_registry().remove(sid)


def test_종료는_답하기_전에_완료_통보를_파일로_남긴다(rig, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(exercise_servicer, "_complete_callback_pool", mock.Mock())   # 답한 직후 죽어서 보내지 못한 상태
    state, _ = get_registry().create_if_absent(session_id=9120, exercise_id=1, reference_angles=[], exercise_type="squat")
    state.rep_count = 6
    assert _stop(9120).success
    [got] = ResultSpool(tmp_path).load()
    assert got.kind == COMPLETE and got.request.total_reps == 6


def test_tail_은_여러_묶음의_최댓값이다(spool, tmp_path) -> None:
    spool.save_pose(7, _pose(7, 2, 9.0), "c")
    spool.save_pose(7, _pose(7, 3, 8.0), "c")
    s = ResultSpool(tmp_path)
    s.load()
    assert s.tail(7) == Tail(3, 9.0)
