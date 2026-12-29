"""Spring → AI 내부 호출 — `POST /internal/analysis/*` (ADR-0015).

본문은 `proto/exercise.proto` 메시지이고, 처리는 `ExerciseServicer` 가 그대로 한다. 인증은 `InternalAuthMiddleware` 의
내부 토큰 갈래다. 외부 도메인에서는 앞단(infra/edge/Caddyfile)이 `/internal` 을 막는다.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter, Request, Response
from google.protobuf.message import DecodeError

import exercise_pb2
from app.config import settings
from app.grpc.exercise_servicer import ExerciseServicer
from app.grpc.transport import CONTENT_TYPE, HTTP_STATUS_OF, STATUS_HEADER, RpcError, StatusCode

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/internal/analysis", include_in_schema=False)

_servicer = ExerciseServicer()
# 프레임 경로가 쓰는 기본 스레드풀과 나눈다 — 시작·재부착·중단이 프레임에 밀리거나 프레임을 밀지 않게.
# 상한은 예전 gRPC 서버의 것(RPC_MAX_WORKERS)을 그대로 쓴다.
_executor = ThreadPoolExecutor(max_workers=settings.RPC_MAX_WORKERS, thread_name_prefix="internal-rpc")


class _Context:
    def abort(self, code: StatusCode, details: str):
        raise RpcError(code, details)


def _error(code: StatusCode, details: str) -> Response:
    return Response(
        content=details.encode("utf-8"),
        status_code=HTTP_STATUS_OF[code],
        headers={STATUS_HEADER: code.value},
        media_type="text/plain; charset=utf-8",
    )


async def _handle(request: Request, request_type, method) -> Response:
    try:
        message = request_type.FromString(await request.body())
    except DecodeError:
        return _error(StatusCode.INVALID_ARGUMENT, "본문을 읽지 못했습니다")
    context = contextvars.copy_context()  # 상관 ID 가 작업 스레드까지 따라가게
    try:
        response = await asyncio.get_running_loop().run_in_executor(
            _executor, context.run, method, message, _Context()
        )
    except RpcError as e:
        return _error(e.code() or StatusCode.INTERNAL, e.details())
    except Exception:
        logger.exception("[Spring → AI] 처리 실패 - %s", request.url.path)
        return _error(StatusCode.INTERNAL, "internal_error")
    return Response(content=response.SerializeToString(), media_type=CONTENT_TYPE)


@router.post("/start")
async def start(request: Request) -> Response:
    return await _handle(request, exercise_pb2.AnalyzeRequest, _servicer.StartAnalysis)


@router.post("/reattach")
async def reattach(request: Request) -> Response:
    return await _handle(request, exercise_pb2.ReattachRequest, _servicer.ReattachAnalysis)


@router.post("/stop")
async def stop(request: Request) -> Response:
    return await _handle(request, exercise_pb2.StopRequest, _servicer.StopAnalysis)


@router.post("/extract-reference")
async def extract_reference(request: Request) -> Response:
    return await _handle(request, exercise_pb2.ExtractRequest, _servicer.ExtractReferenceData)
