"""백엔드가 약 60초 끊겼다 돌아올 때 회차별 기록이 모두 도착하는가 — 진짜 gRPC 서버를 내렸다 올려서 본다.

가짜 Spring 은 결과를 좌우하는 규칙 셋만 흉내 낸다(실제 코드: `PoseDataService.savePoseDataBatch`, `SessionCompletionTx.applyComplete`):
  ① 좌표는 (session_id, rep_number, timestamp_sec) 유니크 키로 넣는다 — 같은 묶음이 두 번 와도 행이 안 는다(uk_pose_event).
  ② **완료된 세션에 온 좌표는 success=True 로 답하고 버린다.** 그래서 완료 통보가 좌표보다 먼저 가면 다시 보내도 소용없다.
  ③ 리포트는 완료 순간에 저장돼 있는 회차로 만든다. 두 번째 완료는 무시한다.

기본은 모든 시간을 1/20 로 줄여 돈다(단절 3초). `POSE_OUTAGE_SCALE=1` 을 주면 운영 값 그대로(단절 60초, 한 건에 2분 안팎) 돈다:
    POSE_OUTAGE_SCALE=1 python -m pytest tests/test_pose_outage.py -q -s
"""
from __future__ import annotations

import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from app.grpc import transport as grpc
import httpx
import pytest

import exercise_pb2
from app.api.endpoints import frame_common
from app.config import settings
from app.grpc import exercise_servicer, session_sender, spring_client
from app.grpc.callback_pool import CallbackPool
from app.grpc.session_state import PerRepFrame, SessionState

SCALE = float(os.environ.get("POSE_OUTAGE_SCALE", "0.05"))
OUTAGE_SEC = 60 * SCALE
REP_EVERY_SEC = 4 * SCALE
REPS_IN_OUTAGE = 12          # 4초마다 한 번 → 48초. 나머지 12초는 종료를 누른 뒤에도 끊겨 있다
FRAMES_PER_REP = 5


class _FakeSpring:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.rows: dict[tuple, bool] = {}
        self.received_rows = 0
        self.dropped_after_complete = 0
        self.completed: dict[int, tuple[int, set[int]]] = {}   # session → (total_reps, 완료 순간 저장돼 있던 회차)
        self.completed_at: dict[int, float] = {}
        self.hang = threading.Event()        # 켜면 받고도 답하지 않는다(호출자 데드라인 초과)
        self.save_before_hang = False        # 켜면 저장은 하고 답만 잃는다

    def reps(self, session_id: int) -> set[int]:
        with self.lock:
            return {rep for sid, rep, _t in self.rows if sid == session_id}

    def _save(self, request) -> None:
        with self.lock:
            self.received_rows += len(request.pose_data)
            if request.session_id in self.completed:
                self.dropped_after_complete += len(request.pose_data)
                return
            for p in request.pose_data:
                self.rows[(request.session_id, p.rep_number, p.timestamp_sec)] = True

    def _hang(self, context) -> None:
        while context.is_active():
            time.sleep(0.01)

    def SavePoseDataBatch(self, request, context):
        if self.hang.is_set():
            if self.save_before_hang:
                self._save(request)
            self._hang(context)
            return exercise_pb2.PoseDataResponse()
        self._save(request)
        return exercise_pb2.PoseDataResponse(success=True, session_id=request.session_id)

    def CompleteAnalysis(self, request, context):
        if self.hang.is_set():
            self._hang(context)
            return exercise_pb2.SessionCompleteResponse()
        reps = self.reps(request.session_id)
        with self.lock:
            if request.session_id not in self.completed:
                self.completed[request.session_id] = (request.total_reps, reps)
                self.completed_at[request.session_id] = time.monotonic()
        return exercise_pb2.SessionCompleteResponse()


_CALLS = {
    "/internal/ai/pose-batch": (exercise_pb2.PoseDataBatchRequest, "SavePoseDataBatch"),
    "/internal/ai/complete": (exercise_pb2.SessionCompleteRequest, "CompleteAnalysis"),
}


class _Context:
    """호출자가 아직 기다리는가 — 끊김(hang)이 풀리거나 서버가 내려가면 더 붙잡지 않는다."""

    def __init__(self, spring: _FakeSpring, down: threading.Event) -> None:
        self._spring, self._down = spring, down

    def is_active(self) -> bool:
        return self._spring.hang.is_set() and not self._down.is_set()


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128


class _Backend:
    """내렸다 올릴 수 있는 백엔드. 같은 포트로 다시 뜨고 저장된 내용은 남는다(DB 처럼)."""

    def __init__(self) -> None:
        self.spring = _FakeSpring()
        self.port = 0
        self._server = None
        self._down = threading.Event()
        self.up()

    def up(self) -> None:
        spring, down = self.spring, threading.Event()
        self._down = down

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                request_type, name = _CALLS[self.path]
                request = request_type.FromString(self.rfile.read(int(self.headers["Content-Length"])))
                body = getattr(spring, name)(request, _Context(spring, down)).SerializeToString()
                try:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except OSError:  # 호출자가 이미 끊었다
                    pass

            def log_message(self, *args) -> None:
                pass

        self._server = _Server(("127.0.0.1", self.port), Handler)
        self.port = self._server.server_address[1]
        threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def down(self) -> None:
        self._down.set()
        self._server.shutdown()
        self._server.server_close()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


@pytest.fixture
def backend(monkeypatch):
    b = _Backend()
    client = httpx.Client(base_url=b.url, trust_env=False)
    stub = grpc.BackendStub(client)
    monkeypatch.setattr(spring_client, "get_stub", lambda: stub)
    # 운영 값을 같은 비율로 줄인다
    monkeypatch.setattr(settings, "BACKEND_RPC_TIMEOUT_SECONDS", 5.0 * SCALE)
    monkeypatch.setattr(settings, "STOP_SEND_DRAIN_TIMEOUT_SEC", 30.0 * SCALE)
    monkeypatch.setattr(settings, "COMPLETE_RETRY_WINDOW_SEC", 600 * SCALE)
    monkeypatch.setattr(settings, "COMPLETE_RETRY_INTERVAL_SEC", 30 * SCALE)
    monkeypatch.setattr(spring_client, "_COMPLETE_BACKOFF_SECONDS", (1.0 * SCALE, 3.0 * SCALE))
    monkeypatch.setattr(spring_client, "_POSE_BATCH_BACKOFF_SECONDS", (1.0 * SCALE, 3.0 * SCALE))
    if hasattr(settings, "POSE_RETRY_WINDOW_SEC"):
        monkeypatch.setattr(settings, "POSE_RETRY_WINDOW_SEC", 600 * SCALE)
        monkeypatch.setattr(settings, "POSE_RETRY_INTERVAL_SEC", 30 * SCALE)
    # 전송 큐·완료 콜백 풀도 운영처럼 진짜 스레드로
    session_sender.set_session_sender(session_sender.SessionSendQueue(CallbackPool(10, name="t-rep-send")))
    monkeypatch.setattr(exercise_servicer, "_complete_callback_pool", CallbackPool(10, name="t-complete"))
    yield b
    b.spring.hang.clear()
    b.down()
    client.close()


def _rep(state: SessionState, n: int) -> None:
    """회차 하나 완성 — 운영과 같은 함수로 보낸다."""
    frames = [PerRepFrame(timestamp_sec=n * 4 + i * 0.1, angles={}, joint_coordinates="[]", smoothed_knee_angle=80.0)
              for i in range(FRAMES_PER_REP)]
    event = mock.Mock(sync_rate=80.0, feedback_message="자세 양호", rep_number=n, lead_leg="")
    state.rep_count = n
    frame_common.finish_rep(state, event, frames)


def _stop(state: SessionState) -> None:
    exercise_servicer.get_complete_callback_pool().submit(exercise_servicer._send_complete_analysis, state)


def _wait(cond, timeout: float) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return cond()


def _run_outage(b: _Backend, mode: str, session_id: int = 1) -> tuple[set[int], float]:
    """3회 정상 → 단절 60초(그 사이 12회 하고 종료) → 복구. (해야 할 회차, 복구 시각) 을 돌려준다."""
    state = SessionState(session_id=session_id, exercise_id=1, exercise_type="squat")
    for n in (1, 2, 3):
        _rep(state, n)
    assert _wait(lambda: b.spring.reps(session_id) == {1, 2, 3}, 5)

    t0 = time.monotonic()
    b.down() if mode == "refuse" else b.spring.hang.set()
    total = 3 + REPS_IN_OUTAGE
    for n in range(4, total + 1):
        _rep(state, n)
        time.sleep(REP_EVERY_SEC)
    _stop(state)
    time.sleep(max(0.0, OUTAGE_SEC - (time.monotonic() - t0)))
    b.up() if mode == "refuse" else b.spring.hang.clear()
    return set(range(1, total + 1)), time.monotonic()


@pytest.mark.parametrize("mode", ["refuse", "hang"])
def test_60초_단절_뒤_회차별_기록이_모두_도착하고_그_다음에_완료된다(backend, mode) -> None:
    done, back_at = _run_outage(backend, mode)
    spring = backend.spring
    assert _wait(lambda: 1 in spring.completed, 120 * SCALE + 10), "완료 통보가 안 왔다"
    total, in_report = spring.completed[1]
    print(f"\n[{mode}] 복구 뒤 완료까지 {spring.completed_at[1] - back_at:.1f}s (배율 {SCALE}) · 횟수 {total} · "
          f"리포트에 든 회차 {len(in_report)}/{len(done)} · 빠진 회차 {sorted(done - in_report)} · "
          f"완료 뒤 버려진 행 {spring.dropped_after_complete}")
    assert total == len(done)
    assert in_report == done, f"리포트에서 빠진 회차: {sorted(done - in_report)}"
    assert spring.dropped_after_complete == 0


def test_저장은_됐는데_답만_잃은_묶음을_다시_보내도_행이_늘지_않는다(backend) -> None:
    backend.spring.save_before_hang = True
    done, _ = _run_outage(backend, "hang")
    spring = backend.spring
    assert _wait(lambda: 1 in spring.completed, 120 * SCALE + 10)
    assert spring.completed[1] == (len(done), done)
    assert spring.received_rows > len(spring.rows), "중복 전송이 없었다면 이 시험은 아무것도 안 본 것이다"
    assert len(spring.rows) == len(done) * FRAMES_PER_REP


def test_늦은_재시도를_끄면_끊긴_동안의_회차가_빠진다(backend, monkeypatch) -> None:
    """고치기 전 동작의 재현 — 위 시험들이 정말 이 기능 덕분에 통과하는지 확인하는 대조군."""
    monkeypatch.setattr(settings, "POSE_RETRY_WINDOW_SEC", 0)
    done, _ = _run_outage(backend, "refuse")
    spring = backend.spring
    assert _wait(lambda: 1 in spring.completed, 120 * SCALE + 10)
    total, in_report = spring.completed[1]
    assert total == len(done)                 # 횟수는 맞는데
    assert {4, 5, 6}.isdisjoint(in_report)    # 회차별 기록이 없다


def test_여러_세션이_함께_끊겨도_모두_도착하고_타이머가_스레드를_늘리지_않는다(backend) -> None:
    ids = list(range(1, 21))      # 전송 풀(10)의 두 배
    states = [SessionState(session_id=i, exercise_id=1, exercise_type="squat") for i in ids]
    before = threading.active_count()
    backend.down()
    for n in range(1, 6):
        for s in states:
            _rep(s, n)
        time.sleep(REP_EVERY_SEC)
    for s in states:
        _stop(s)
    time.sleep(OUTAGE_SEC / 2)
    peak = threading.active_count() - before
    backend.up()
    assert _wait(lambda: len(backend.spring.completed) == len(ids), 180 * SCALE + 15)
    assert all(v == (5, {1, 2, 3, 4, 5}) for v in backend.spring.completed.values())
    # 풀 두 개(10 + 10) + 세션당 타이머 하나 + gRPC 내부 스레드 몇 개
    assert peak <= 10 + 10 + len(ids) + 10, f"스레드가 {peak}개 늘었다"
