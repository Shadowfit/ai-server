"""InternalAuthMiddleware 단위 테스트.

전체 FastAPI 앱(`app.main`)을 띄우는 대신, MediaPipe 등 무거운 의존성을 피하기 위해
검증 대상 미들웨어만 단독 앱에 부착하고 라우트 몇 개로 검증한다.

B-4(2026-12) 이후 계약:
  - `/api/v1/pose` 는 헤더를 보지 않는다 — 세션(session_id + session_nonce)으로 핸들러가 판정한다.
    (그 판정은 test_session_nonce_ownership.py 가 고정한다)
  - 그 밖의 비공개 경로(`/api/v1/sync`·`/api/v1/diag/*`)는 `Bearer <INTERNAL_API_TOKEN>` 만 통과
  - `POSE_ALLOW_STATELESS=true`(측정 rig) 이면 `/pose` 도 내부 토큰을 요구한다
  - 공개 경로·CORS preflight 는 통과
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient

from app.config import settings
from app.middleware.auth import InternalAuthMiddleware

INTERNAL_TOKEN = "test-internal-grpc-token"

# 예전 앱 번들에 들어가던 공개 토큰 자리의 값. 이제 어디서도 통과 근거가 아니다.
OLD_PUBLIC_TOKEN = "test-ai-public-token"


def _make_client() -> TestClient:
    settings.INTERNAL_API_TOKEN = INTERNAL_TOKEN
    settings.POSE_ALLOW_STATELESS = False

    app = FastAPI()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:8081"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(InternalAuthMiddleware)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/api/v1/pose")
    async def pose():
        return {"ok": True}

    @app.post("/api/v1/pose/frames")
    async def pose_frames():
        return {"ok": True}

    @app.get("/api/v1/diag/frame-path")
    async def diag():
        return {"enabled": False}

    @app.post("/api/v1/sync")
    async def sync():
        return {"ok": True}

    return TestClient(app)


# ── /pose: 헤더가 아니라 세션이 지킨다 ─────────────────────────────────────────


def test_pose_needs_no_bearer_header():
    """앱 번들에 비밀이 없어야 한다 — 헤더 없이도 미들웨어는 통과시키고 판정은 핸들러(세션)가 한다."""
    client = _make_client()
    res = client.post("/api/v1/pose")
    assert res.status_code == 200
    assert res.json() == {"ok": True}


def test_pose_ignores_old_public_token_header():
    """옛 앱이 보내는 Authorization 헤더가 있어도 막지 않는다(호환). 맞든 틀리든 같다."""
    client = _make_client()
    for value in (f"Bearer {OLD_PUBLIC_TOKEN}", "Bearer wrong", "NotBearer x"):
        res = client.post("/api/v1/pose", headers={"Authorization": value})
        assert res.status_code == 200, value


def test_pose_requires_internal_token_when_stateless_is_on():
    """세션 없는 /pose(측정 rig 전용)를 켜면 대조할 nonce 가 없으므로 내부 토큰으로 연다."""
    client = _make_client()
    settings.POSE_ALLOW_STATELESS = True
    try:
        assert client.post("/api/v1/pose").status_code == 401
        assert client.post("/api/v1/pose", headers={"Authorization": f"Bearer {OLD_PUBLIC_TOKEN}"}).status_code == 401
        ok = client.post("/api/v1/pose", headers={"Authorization": f"Bearer {INTERNAL_TOKEN}"})
        assert ok.status_code == 200
    finally:
        settings.POSE_ALLOW_STATELESS = False


# ── 그 밖의 비공개 경로: 내부 토큰만 ─────────────────────────────────────────


def test_pose_frames_needs_no_bearer_header():
    """앱의 좌표 경로도 세션으로 연다 — 처음엔 목록에서 빠져 실제 서버에서 전부 401 이었다(#266 E1 좌표 모드가 잡음)."""
    client = _make_client()
    res = client.post("/api/v1/pose/frames")
    assert res.status_code == 200, res.text


def test_pose_frames_stays_session_gated_when_stateless_is_on():
    """세션 없는 측정 모드는 사진 경로에만 있다 — 그 설정이 좌표 경로를 내부 토큰 뒤로 숨기면 안 된다."""
    client = _make_client()
    settings.POSE_ALLOW_STATELESS = True
    try:
        assert client.post("/api/v1/pose/frames").status_code == 200
    finally:
        settings.POSE_ALLOW_STATELESS = False


def test_other_paths_accept_internal_token():
    client = _make_client()
    headers = {"Authorization": f"Bearer {INTERNAL_TOKEN}"}
    assert client.get("/api/v1/diag/frame-path", headers=headers).status_code == 200
    assert client.post("/api/v1/sync", headers=headers).status_code == 200


def test_other_paths_reject_old_public_token():
    """번들에서 꺼낼 수 있던 옛 공개 토큰으로는 진단·sync 경로를 못 연다."""
    client = _make_client()
    res = client.get("/api/v1/diag/frame-path", headers={"Authorization": f"Bearer {OLD_PUBLIC_TOKEN}"})
    assert res.status_code == 401
    assert res.json()["detail"] == "Invalid token"


def test_other_paths_reject_missing_or_malformed_header():
    client = _make_client()
    for headers in ({}, {"Authorization": "NotBearer abc"}):
        res = client.post("/api/v1/sync", headers=headers)
        assert res.status_code == 401
        assert res.json()["detail"] == "Missing bearer token"


def test_empty_configured_internal_token_does_not_accept_empty_bearer():
    """INTERNAL_API_TOKEN 미설정(빈 문자열)이면 빈 Bearer 로 통과하면 안 된다(fail-closed)."""
    client = _make_client()
    settings.INTERNAL_API_TOKEN = ""
    try:
        res = client.get("/api/v1/diag/frame-path", headers={"Authorization": "Bearer "})
        assert res.status_code == 401
    finally:
        settings.INTERNAL_API_TOKEN = INTERNAL_TOKEN


# ── 공개 경로·preflight ─────────────────────────────────────────────────────


def test_public_path_bypasses_auth():
    client = _make_client()
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_cors_preflight_bypasses_auth():
    client = _make_client()
    res = client.options(
        "/api/v1/diag/frame-path",
        headers={
            "Origin": "http://localhost:8081",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "Authorization",
        },
    )
    assert res.status_code == 200
    # CORS 미들웨어가 응답 헤더를 채워야 한다 (인증에서 안 잘리고 통과한 증거)
    assert res.headers.get("access-control-allow-origin") == "http://localhost:8081"


# ── token_matches: 상수 시간 비교 (보안 점검 2026-12-02) ──────────────────────────


def test_token_matches_accepts_only_exact_value():
    from app.middleware.auth import token_matches

    assert token_matches("abc-123", "abc-123")
    assert not token_matches("abc-124", "abc-123")
    assert not token_matches("abc-12", "abc-123")
    assert not token_matches(None, "abc-123")


def test_token_matches_rejects_when_expected_is_empty():
    from app.middleware.auth import token_matches

    # 서버 토큰이 비어 있을 때 빈 값끼리 «같다» 로 통과하면 안 된다.
    assert not token_matches("", "")
    assert not token_matches("anything", "")


def test_token_matches_non_ascii_does_not_raise():
    from app.middleware.auth import token_matches

    # hmac.compare_digest 에 str 을 그대로 넘기면 비ASCII 에서 TypeError 가 난다 → 500 이 아니라 거부여야 한다.
    assert not token_matches("토큰", "abc-123")
