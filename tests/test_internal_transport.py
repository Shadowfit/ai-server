"""Spring ↔ AI 내부 호출의 전송 층 (ADR-0015): 인증, 실패 코드의 왕복, 상관 ID."""

from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

import exercise_pb2
from app.config import settings
from app.grpc import transport
from app.main import app

TOKEN = "test-token"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(settings, "INTERNAL_API_TOKEN", TOKEN)
    return TestClient(app)


def _post(client, path, message, token=TOKEN):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return client.post(f"/internal/analysis/{path}", content=message.SerializeToString(), headers=headers)


@pytest.mark.parametrize("token", [None, "wrong"])
def test_internal_path_requires_internal_token(client, token):
    assert _post(client, "stop", exercise_pb2.StopRequest(session_id=1), token).status_code == 401


def test_abort_becomes_status_header(client):
    res = _post(client, "start", exercise_pb2.AnalyzeRequest(session_id=987654, exercise_id=999999))
    assert res.status_code == 400
    assert res.headers[transport.STATUS_HEADER] == "INVALID_ARGUMENT"


def test_stop_round_trip(client):
    res = _post(client, "stop", exercise_pb2.StopRequest(session_id=987655))
    assert res.status_code == 200
    assert exercise_pb2.StopResponse.FromString(res.content).session_id == 987655


def test_unreadable_body_is_rejected(client):
    res = client.post("/internal/analysis/stop", content=b"\xff\xff\xff",
                      headers={"Authorization": f"Bearer {TOKEN}"})
    assert res.status_code == 400


@pytest.mark.parametrize(
    ("status", "header", "expected"),
    [
        (404, "NOT_FOUND", transport.StatusCode.NOT_FOUND),
        # 헤더 없는 404 는 «경로가 없다» 다 — 결과를 버리면 안 된다.
        (404, None, transport.StatusCode.UNAVAILABLE),
        (409, "ABORTED", transport.StatusCode.ABORTED),
        (502, None, transport.StatusCode.UNAVAILABLE),
        (500, None, transport.StatusCode.INTERNAL),
    ],
)
def test_backend_failure_classification(status, header, expected):
    headers = {transport.STATUS_HEADER: header} if header else {}
    http = httpx.Client(base_url="http://backend",
                        transport=httpx.MockTransport(lambda request: httpx.Response(status, headers=headers)))
    with pytest.raises(transport.RpcError) as error:
        transport.BackendStub(http).CompleteAnalysis(exercise_pb2.SessionCompleteRequest(session_id=1), timeout=1)
    assert error.value.code() == expected


def test_timeout_is_deadline_exceeded():
    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)

    http = httpx.Client(base_url="http://backend", transport=httpx.MockTransport(slow))
    with pytest.raises(transport.RpcError) as error:
        transport.BackendStub(http).CompleteAnalysis(exercise_pb2.SessionCompleteRequest(session_id=1), timeout=1)
    assert error.value.code() == transport.StatusCode.DEADLINE_EXCEEDED
