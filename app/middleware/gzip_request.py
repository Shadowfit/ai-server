"""좌표 묶음(`POST /pose/frames`)의 gzip 본문을 풀어 핸들러에 넘긴다 (#1547).

이 경로는 로그인 없이 열려 있다. 그래서 받는 크기와 **푼 크기를 모두** 같은 상한(FRAMES_BODY_LIMIT_BYTES)으로 막는다 —
64KB 를 보내 수십 MB 로 부풀리는 요청을 끝까지 풀지 않는다. 압축하지 않은 요청은 그대로 지나간다(웹, 옛 앱).
"""

import zlib

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.middleware.auth import SESSION_PATHS
from app.models.pose import FRAMES_BODY_LIMIT_BYTES


class GzipRequestMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (scope["type"] != "http" or scope["path"] not in SESSION_PATHS
                or Headers(scope=scope).get("content-encoding", "").strip().lower() != "gzip"):
            await self.app(scope, receive, send)
            return

        packed = bytearray()
        more = True
        while more:
            message = await receive()
            if message["type"] != "http.request":
                return  # 보내다가 끊겼다
            packed += message.get("body", b"")
            more = message.get("more_body", False)
            if len(packed) > FRAMES_BODY_LIMIT_BYTES:
                await JSONResponse({"detail": "본문이 너무 큽니다"}, status_code=413)(scope, receive, send)
                return

        unpacker = zlib.decompressobj(wbits=31)  # 31 = gzip 머리말만 받는다
        try:
            body = unpacker.decompress(bytes(packed), FRAMES_BODY_LIMIT_BYTES + 1)
        except zlib.error:
            body = None
        if body is not None and len(body) > FRAMES_BODY_LIMIT_BYTES:
            await JSONResponse({"detail": "본문이 너무 큽니다"}, status_code=413)(scope, receive, send)
            return
        if body is None or not unpacker.eof:
            await JSONResponse({"detail": "압축을 풀 수 없습니다"}, status_code=400)(scope, receive, send)
            return

        scope = {**scope, "headers": list(scope["headers"])}
        headers = MutableHeaders(scope=scope)
        del headers["content-encoding"]
        headers["content-length"] = str(len(body))
        given = False

        async def unpacked_receive() -> Message:
            nonlocal given
            if given:
                return await receive()
            given = True
            return {"type": "http.request", "body": body, "more_body": False}

        await self.app(scope, unpacked_receive, send)
