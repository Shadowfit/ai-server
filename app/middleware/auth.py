"""HTTP 인증 미들웨어 — 프레임 경로는 세션으로, 나머지는 내부 토큰으로.

분기 H2 (프론트 → AI 직결) 채택으로 `POST /api/v1/pose` 가 외부에 노출된다.

🗑 **정적 공개 토큰(AI_PUBLIC_TOKEN)을 없앴다** (B-4, 2026-12, docs/tasks/39 B-4 · 이슈 #187).
예전에는 모든 요청에 `Authorization: Bearer <AI_PUBLIC_TOKEN>` 을 강제했는데, 그 값은 앱 번들
(`EXPO_PUBLIC_`)에 인라인돼 배포되므로 누구나 꺼낼 수 있었다 — 코드 스스로 «누구나 /pose 를
호출할 수 있다» 고 적어 두었다. 비밀이 아닌 값으로 거는 검사는 막는 척만 한다.

지금 경로별로 무엇이 지키는가:

| 경로 | 인증 | 근거 |
|---|---|---|
| `/health` `/metrics` `/docs` `/redoc` `/openapi.json` | 없음 | 네트워크 경계(prod 는 AI 포트를 호스트에 안 연다) |
| `POST /api/v1/pose` | **세션** — `session_id` + `session_nonce` (pose.py `_authorize_frame`) | nonce 는 Spring 이 세션마다 발급하는 무작위 값이라 추측되지 않는다. 디코딩·추론 전에 대조한다 |
| `POST /api/v1/pose/frames` | **세션** — 위와 같은 대조(pose_frames.py 첫 줄 `_owns_session`) | 앱의 좌표 경로(2026-12-10). 처음엔 이 목록에서 빠져 컨테이너로 띄운 서버에서 전부 401 이었다 — 핸들러를 직접 부르는 시험은 미들웨어를 안 거쳐 못 봤고, E1 좌표 모드(#266)가 잡았다 |
| 그 밖(`/api/v1/sync` · `/api/v1/diag/*`) | `Authorization: Bearer <INTERNAL_API_TOKEN>` | 앱이 부르지 않는 경로다. 서버 밖으로 나가지 않는 토큰으로만 연다 |

프레임 경로의 남용(과부하)은 인증이 아니라 nginx `limit_req`(#943)와 세션당 유입 상한이 막는다.

⚠️ `POSE_ALLOW_STATELESS=true`(측정 rig 전용)이면 세션 없는 `/pose` 가 열리고, 그때는 대조할 nonce 가
없으므로 `/pose` 도 내부 토큰을 요구한다. 기본값(false)에서는 세션 없는 요청을 pose.py 가 거절한다.
`/pose/frames` 에는 세션 없는 모드가 없다 — 이 설정과 무관하게 언제나 세션으로 연다.

⚠️ `INTERNAL_API_TOKEN` 이 비어 있으면 내부 토큰 경로는 전부 401 이다(fail-closed).
"""

from __future__ import annotations

import hmac

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp

from app.config import settings

# 인증 우회 경로 — 헬스체크, Swagger 문서, OpenAPI 스펙, 그리고 지표(#151)
#
# 🔴 /metrics 를 안 열면 Prometheus 가 401 을 받고, 그러면 **영원히 DOWN 인 타깃**이 생긴다 —
#    prometheus.yml 이 «타깃만 적으면 관측 스택이 고장난 것처럼 보인다» 고 경고한 그 상태다.
#    지표가 안 새는 근거는 인증이 아니라 **네트워크 경계**다: prod compose 는 AI 포트를 호스트에
#    매핑하지 않고, 스크레이프는 같은 도커 네트워크 안에서만 풀린다(Spring 의 9090 과 같은 방식).
PUBLIC_PATHS: frozenset[str] = frozenset(
    {"/health", "/metrics", "/docs", "/redoc", "/openapi.json"}
)

# 세션(session_id + session_nonce)으로 여는 경로 — 앱이 부르는 AI HTTP 경로 둘(사진·좌표)이다.
SESSION_PATHS: frozenset[str] = frozenset({"/api/v1/pose", "/api/v1/pose/frames"})
# 그중 세션 없는 측정 모드(POSE_ALLOW_STATELESS)가 있는 것 — 그 모드에선 대조할 nonce 가 없어 내부 토큰을 요구한다.
STATELESS_CAPABLE_PATHS: frozenset[str] = frozenset({"/api/v1/pose"})


def token_matches(given: str | None, expected: str | None) -> bool:
    """토큰 비교 — `==` 대신 `hmac.compare_digest`(상수 시간).

    `==` 는 처음 다른 글자에서 끝나서 응답 시간 차이로 토큰을 한 글자씩 맞혀 볼 여지가 생긴다.
    str 그대로 넘기면 비ASCII 값에서 TypeError 가 나므로 UTF-8 바이트로 비교한다.
    기대값이 비어 있으면 무조건 거부한다 — 빈 값끼리 같다고 통과시키지 않는다.
    """
    if not given or not expected:
        return False
    return hmac.compare_digest(given.encode("utf-8"), expected.encode("utf-8"))


class InternalAuthMiddleware(BaseHTTPMiddleware):
    def __init__(
        self,
        app: ASGIApp,
        public_paths: frozenset[str] = PUBLIC_PATHS,
        session_paths: frozenset[str] = SESSION_PATHS,
    ):
        super().__init__(app)
        self._public_paths = public_paths
        self._session_paths = session_paths

    async def dispatch(self, request: Request, call_next) -> Response:
        # CORS preflight (OPTIONS) 와 공개 경로는 인증 우회
        # CORSMiddleware 가 먼저 처리해 여기까지 안 오는 게 정상이지만 방어적으로 둠
        path = request.url.path
        if request.method == "OPTIONS" or path in self._public_paths:
            return await call_next(request)

        # 프레임 경로는 핸들러가 세션 소유권(nonce)으로 판정한다. 헤더는 보지 않는다 —
        # 옛 앱이 보내는 Authorization 헤더가 있어도 무시한다(호환).
        stateless = settings.POSE_ALLOW_STATELESS and path in STATELESS_CAPABLE_PATHS
        if path in self._session_paths and not stateless:
            return await call_next(request)

        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return JSONResponse(
                status_code=401, content={"detail": "Missing bearer token"}
            )

        token = auth_header[len("Bearer ") :]
        if not token_matches(token, settings.INTERNAL_API_TOKEN):
            return JSONResponse(
                status_code=401, content={"detail": "Invalid token"}
            )

        return await call_next(request)
