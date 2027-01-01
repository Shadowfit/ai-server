"""압축해서 보낸 좌표 묶음 (#1547) — 푼 결과는 그대로여야 하고, 크게 부푸는 본문은 풀지 않아야 한다."""
import asyncio
import gzip
import json
import unittest

from starlette.requests import Request
from starlette.responses import JSONResponse

from app.middleware.gzip_request import GzipRequestMiddleware
from app.models.pose import FRAMES_BODY_LIMIT_BYTES

_PATH = "/api/v1/pose/frames"


async def _echo(scope, receive, send):
    request = Request(scope, receive)
    body = await request.body()
    await JSONResponse({"body": body.decode(), "length": request.headers.get("content-length"),
                        "encoding": request.headers.get("content-encoding")})(scope, receive, send)


def _post(chunks: list[bytes], encoding: str | None = "gzip", path: str = _PATH) -> tuple[int, dict]:
    headers = [(b"content-length", str(sum(map(len, chunks))).encode())]
    if encoding:
        headers.append((b"content-encoding", encoding.encode()))
    queue = [{"type": "http.request", "body": c, "more_body": i < len(chunks) - 1} for i, c in enumerate(chunks)]
    sent: list[dict] = []

    async def receive():
        return queue.pop(0) if queue else {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": path, "headers": headers, "query_string": b""}
    asyncio.run(GzipRequestMiddleware(_echo)(scope, receive, send))
    return sent[0]["status"], json.loads(b"".join(m.get("body", b"") for m in sent[1:]))


class GzipRequestTest(unittest.TestCase):
    def test_unpacks_even_when_split(self) -> None:
        packed = gzip.compress("{\"말\": 1}".encode())
        for chunks in ([packed], [packed[:7], packed[7:]]):
            status, got = _post(chunks)
            self.assertEqual(status, 200)
            self.assertEqual(got, {"body": "{\"말\": 1}", "length": str(len("{\"말\": 1}".encode())), "encoding": None})

    def test_plain_body_and_other_paths_pass_through(self) -> None:
        self.assertEqual(_post([b"{}"], encoding=None)[1]["body"], "{}")
        self.assertEqual(_post([b"{}"], path="/health")[1], {"body": "{}", "length": "2", "encoding": "gzip"})

    def test_limits_unpacked_size(self) -> None:
        self.assertEqual(_post([gzip.compress(b" " * FRAMES_BODY_LIMIT_BYTES)])[0], 200)
        self.assertEqual(_post([gzip.compress(b" " * (FRAMES_BODY_LIMIT_BYTES + 1))])[0], 413)
        bomb = gzip.compress(b" " * 30_000_000)
        self.assertLess(len(bomb), FRAMES_BODY_LIMIT_BYTES)
        self.assertEqual(_post([bomb])[0], 413)

    def test_limits_packed_size(self) -> None:
        self.assertEqual(_post([b"x" * FRAMES_BODY_LIMIT_BYTES, b"x"])[0], 413)

    def test_broken_body(self) -> None:
        for body in (b"{}", b"", gzip.compress(b"{}")[:-4]):
            with self.subTest(body=body):
                self.assertEqual(_post([body])[0], 400)


if __name__ == "__main__":
    unittest.main()
