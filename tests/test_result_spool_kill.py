"""AI 프로세스를 정말 SIGKILL(Windows 는 TerminateProcess)로 죽이고 다시 띄워, 백엔드가 못 받은 결과가 도착하는지 본다.

첫 프로세스는 운영 함수(finish_rep · StopAnalysis)로 회차를 끝내는 스크립트, 두 번째는 진짜 서버(uvicorn app.main:app)다.
가짜 Spring 의 규칙은 test_pose_outage.py 와 같다 — 완료된 세션에 온 좌표는 버린다.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

import exercise_pb2
from tests.test_pose_outage import FRAMES_PER_REP, _Backend, _wait
from tests.test_rejected_attempts import _REFERENCE_POSES

ROOT = Path(__file__).resolve().parents[1]
TOKEN = "test-token"  # 이 시험 안에서만 쓰는 값
DOOMED = """
import sys, time
from unittest import mock
import app.main
import exercise_pb2
from app.grpc.exercise_servicer import ExerciseServicer
from app.grpc.result_recovery import recover_saved_results
from app.grpc.session_state import get_registry
from tests.test_pose_outage import _rep
recover_saved_results()
state, _ = get_registry().create_if_absent(session_id=1, exercise_id=1, reference_angles=[], exercise_type="squat")
for n in range(1, 4):
    _rep(state, n)
time.sleep(1)
print("THREE", flush=True); sys.stdin.readline()
for n in range(4, 7):
    _rep(state, n)
if sys.argv[1] == "stop":
    assert ExerciseServicer().StopAnalysis(exercise_pb2.StopRequest(session_id=1), mock.Mock()).success
print("READY", flush=True); time.sleep(600)
"""


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _AiClient:
    """Spring 이 하는 것과 같은 방식으로 AI 의 내부 호출을 부른다."""

    def __init__(self, url: str) -> None:
        self._http = httpx.Client(base_url=url, trust_env=False)

    def healthy(self) -> bool:
        try:
            return self._http.get("/health", timeout=1).status_code == 200
        except httpx.HTTPError:
            return False

    def _post(self, path, request, response_type, metadata, timeout):
        res = self._http.post(f"/internal/analysis/{path}", content=request.SerializeToString(),
                              headers=dict(metadata), timeout=timeout)
        assert res.status_code == 200, res.text
        return response_type.FromString(res.content)

    def StopAnalysis(self, request, metadata, timeout):
        return self._post("stop", request, exercise_pb2.StopResponse, metadata, timeout)

    def ReattachAnalysis(self, request, metadata, timeout):
        return self._post("reattach", request, exercise_pb2.ReattachResponse, metadata, timeout)


class _Rig:
    def __init__(self, tmp_path: Path, spool: bool) -> None:
        self.backend = _Backend()
        self.ai_port = _free_port()
        self.root = tmp_path
        self.env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONIOENCODING": "utf-8", "INTERNAL_API_TOKEN": TOKEN,
                    "BACKEND_HTTP_URL": self.backend.url, "BACKEND_RPC_TIMEOUT_SECONDS": "1",
                    "POSE_RETRY_INTERVAL_SEC": "1",
                    "AI_SPOOL_DIR": str(tmp_path / "spool") if spool else ""}
        self.procs: list[subprocess.Popen] = []
        self.log = open(tmp_path / "ai.log", "w", encoding="utf-8")

    def _spawn(self, *args: str) -> subprocess.Popen:
        p = subprocess.Popen([sys.executable, *args], cwd=ROOT, env=self.env, text=True,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log)
        self.procs.append(p)
        return p

    def work_then_kill(self, mode: str) -> None:
        """3회는 도착, 백엔드가 끊긴 채로 3회 더 한 뒤 죽는다."""
        p = self._spawn("-c", DOOMED, mode)
        assert p.stdout.readline().strip() == "THREE", self.tail()
        assert _wait(lambda: self.backend.spring.reps(1) == {1, 2, 3}, 10), self.tail()
        self.backend.down()
        p.stdin.write("\n")
        p.stdin.flush()
        assert p.stdout.readline().strip() == "READY", self.tail()
        p.kill()
        p.wait()

    def restart(self) -> _AiClient:
        self._spawn("-m", "uvicorn", "app.main:app", "--port", str(self.ai_port))
        client = _AiClient(f"http://127.0.0.1:{self.ai_port}")
        assert _wait(client.healthy, 60), self.tail()
        return client

    def files(self) -> list[Path]:
        return [p for p in (self.root / "spool").rglob("*") if p.is_file()]

    def tail(self) -> str:
        self.log.flush()
        return (self.root / "ai.log").read_text(encoding="utf-8", errors="replace")[-3000:]

    def close(self) -> None:
        for p in self.procs:
            p.kill()
            p.wait()
        self.backend.down()
        self.log.close()


@pytest.fixture
def make(tmp_path):
    rigs: list[_Rig] = []

    def build(spool: bool = True) -> _Rig:
        rigs.append(_Rig(tmp_path, spool))
        return rigs[-1]

    yield build
    for r in rigs:
        r.close()


AUTH = (("authorization", f"Bearer {TOKEN}"),)
ALL = set(range(1, 7))


def _assert_all_arrived(rig: _Rig) -> None:
    spring = rig.backend.spring
    assert _wait(lambda: 1 in spring.completed, 30), rig.tail()
    assert spring.completed[1] == (6, ALL), "완료 순간의 리포트에 여섯 회가 다 있어야 한다"
    assert spring.dropped_after_complete == 0 and len(spring.rows) == 6 * FRAMES_PER_REP
    assert _wait(lambda: rig.files() == [], 5), "보낸 파일은 지워야 한다"


def test_종료를_받은_뒤_죽어도_회차와_완료_통보가_도착한다(make) -> None:
    rig = make()
    rig.work_then_kill("stop")
    rig.backend.up()
    rig.restart()
    _assert_all_arrived(rig)


def test_보관을_끄면_같은_상황에서_결과가_사라진다(make) -> None:
    """대조군 — 위 시험이 이 기능 덕분에 통과하는지 확인한다."""
    rig = make(spool=False)
    rig.work_then_kill("stop")
    rig.backend.up()
    rig.restart()
    time.sleep(6)
    assert rig.backend.spring.completed == {} and rig.backend.spring.reps(1) == {1, 2, 3}


def test_운동_중에_죽고_다시_뜬_AI_에_종료가_오면_남은_회차까지_넣어_완료한다(make) -> None:
    rig = make()
    rig.work_then_kill("work")
    stub = rig.restart()
    assert stub.StopAnalysis(exercise_pb2.StopRequest(session_id=1), metadata=AUTH, timeout=10).success
    time.sleep(1.5)
    rig.backend.up()
    _assert_all_arrived(rig)


def test_운동_중에_죽고_이어하면_횟수가_이어진다(make) -> None:
    """Spring 은 3회까지만 안다. 파일을 보지 않으면 3에서 이어져 총 횟수가 3이 된다."""
    rig = make()
    rig.work_then_kill("work")
    stub = rig.restart()
    assert stub.ReattachAnalysis(exercise_pb2.ReattachRequest(
        session_id=1, exercise_id=1, reference_poses=_REFERENCE_POSES, initial_rep_count=3, elapsed_sec=12), metadata=AUTH, timeout=10).success
    rig.backend.up()
    assert stub.StopAnalysis(exercise_pb2.StopRequest(session_id=1), metadata=AUTH, timeout=10).success
    _assert_all_arrived(rig)
