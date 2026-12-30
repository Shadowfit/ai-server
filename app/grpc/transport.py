"""Spring ↔ AI 내부 호출의 전송 층 — HTTP 위의 protobuf (ADR-0015).

메시지는 `proto/exercise.proto` 그대로이고 전송만 HTTP 다. 호출 결과의 분류(다시 보낼지·버릴지)는 gRPC 때의 상태 코드를
그대로 쓴다: 받는 쪽이 `X-Rpc-Status` 헤더에 코드 이름을 싣고, 헤더가 없으면(앞단 프록시가 낸 오류 등) HTTP 상태로 가른다.
"""

from __future__ import annotations

import enum
import threading

import httpx

import exercise_pb2
from app.config import settings

CONTENT_TYPE = "application/x-protobuf"
STATUS_HEADER = "X-Rpc-Status"
# 호출자가 기다리는 시간(ms). 받는 쪽이 «이미 포기한 호출» 의 저장을 그만두는 데 쓴다.
DEADLINE_HEADER = "X-Rpc-Deadline-Ms"


class StatusCode(enum.Enum):
    OK = "OK"
    CANCELLED = "CANCELLED"
    UNKNOWN = "UNKNOWN"
    INVALID_ARGUMENT = "INVALID_ARGUMENT"
    DEADLINE_EXCEEDED = "DEADLINE_EXCEEDED"
    NOT_FOUND = "NOT_FOUND"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    RESOURCE_EXHAUSTED = "RESOURCE_EXHAUSTED"
    FAILED_PRECONDITION = "FAILED_PRECONDITION"
    ABORTED = "ABORTED"
    UNIMPLEMENTED = "UNIMPLEMENTED"
    INTERNAL = "INTERNAL"
    UNAVAILABLE = "UNAVAILABLE"
    UNAUTHENTICATED = "UNAUTHENTICATED"


HTTP_STATUS_OF = {
    StatusCode.INVALID_ARGUMENT: 400,
    StatusCode.UNAUTHENTICATED: 401,
    StatusCode.PERMISSION_DENIED: 403,
    StatusCode.NOT_FOUND: 404,
    StatusCode.ABORTED: 409,
    StatusCode.FAILED_PRECONDITION: 412,
    StatusCode.RESOURCE_EXHAUSTED: 429,
    StatusCode.CANCELLED: 499,
    StatusCode.INTERNAL: 500,
    StatusCode.UNKNOWN: 500,
    StatusCode.UNIMPLEMENTED: 501,
    StatusCode.UNAVAILABLE: 503,
    StatusCode.DEADLINE_EXCEEDED: 504,
}

# 헤더 없는 응답의 분류. 404 는 «세션 없음» 이 아니라 «그 경로가 없다» 다 — 세션 없음은 Spring 이 헤더를 싣는다.
# 헤더 없는 404 를 NOT_FOUND 로 읽으면 앞단 설정 실수가 결과를 조용히 버리게 만든다.
_FALLBACK = {
    400: StatusCode.INVALID_ARGUMENT,
    401: StatusCode.UNAUTHENTICATED,
    403: StatusCode.PERMISSION_DENIED,
    404: StatusCode.UNAVAILABLE,
    429: StatusCode.RESOURCE_EXHAUSTED,
    501: StatusCode.UNIMPLEMENTED,
    502: StatusCode.UNAVAILABLE,
    503: StatusCode.UNAVAILABLE,
    504: StatusCode.DEADLINE_EXCEEDED,
}


class RpcError(Exception):
    """내부 호출 실패. `code()`·`details()` 모양은 호출부의 재시도 판단이 쓰는 그대로다."""

    def __init__(self, code: StatusCode | None = None, details: str = "", answered: bool = False) -> None:
        super().__init__(f"{code.value if code else '?'}: {details}")
        # Spring 이 직접 낸 답인가. 시간 초과·연결 실패·앞단 프록시의 오류는 False 다.
        self.answered = answered
        self._code = code
        self._details = details

    def code(self) -> StatusCode | None:
        return self._code

    def details(self) -> str:
        return self._details


class BackendStub:
    """AI → Spring 호출. 메서드 이름은 proto 의 호출 이름과 같다."""

    def __init__(self, client: httpx.Client) -> None:
        self._client = client

    def _call(self, path, request, response_type, metadata, timeout):
        headers = {key: value for key, value in (metadata or ())}
        headers["Content-Type"] = CONTENT_TYPE
        if timeout is not None:
            headers[DEADLINE_HEADER] = str(int(timeout * 1000))
        try:
            res = self._client.post(
                f"/internal/ai/{path}", content=request.SerializeToString(), headers=headers, timeout=timeout
            )
        except httpx.TimeoutException as e:
            raise RpcError(StatusCode.DEADLINE_EXCEEDED, f"{type(e).__name__}: {e}") from e
        except httpx.HTTPError as e:
            raise RpcError(StatusCode.UNAVAILABLE, f"{type(e).__name__}: {e}") from e

        if res.status_code != 200:
            name = res.headers.get(STATUS_HEADER)
            code = StatusCode.__members__.get(name or "") or _FALLBACK.get(res.status_code, StatusCode.INTERNAL)
            raise RpcError(code, res.text[:300], answered=name is not None)
        return response_type.FromString(res.content)

    def SavePoseDataBatch(self, request, metadata=None, timeout=None):
        return self._call("pose-batch", request, exercise_pb2.PoseDataResponse, metadata, timeout)

    def CompleteAnalysis(self, request, metadata=None, timeout=None):
        return self._call("complete", request, exercise_pb2.SessionCompleteResponse, metadata, timeout)

    def ReportFeedbackBatch(self, request, metadata=None, timeout=None):
        return self._call("feedback-batch", request, exercise_pb2.FeedbackBatchResponse, metadata, timeout)

    def SaveRejectedAttempt(self, request, metadata=None, timeout=None):
        return self._call("rejected-attempt", request, exercise_pb2.RejectedAttemptResponse, metadata, timeout)

    def ExtractReferenceData(self, request, metadata=None, timeout=None):
        return self._call("reference-poses", request, exercise_pb2.ExtractResponse, metadata, timeout)


_lock = threading.Lock()
_stub: BackendStub | None = None


def backend_stub() -> BackendStub:
    global _stub
    with _lock:
        if _stub is None:
            # trust_env=False — 내부 호출이 호스트의 HTTP_PROXY 를 타지 않게.
            _stub = BackendStub(httpx.Client(base_url=settings.BACKEND_HTTP_URL, trust_env=False))
        return _stub
