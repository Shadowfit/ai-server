"""시험용 좌표 경로 드라이버 — 관절 목록을 한 장씩 `POST /pose/frames` 핸들러로 보낸다.

2026-12-20 사진 경로(`POST /pose`)를 걷어내면서, 그 핸들러로 분석기를 돌리던 시험들(BACK_BENT·미인정·대상 연속성·런지·응답
계약)이 같은 판정을 좌표 경로로 보게 옮겼다. 사진 경로 시험은 «검출기가 이 관절을 냈다» 고 흉내 냈는데, 좌표 경로에서는 그
관절이 곧 요청 본문이다 — 흉내 낼 것이 줄었다.

시각: 사진 경로는 서버 도착 시각으로 판정했고, 좌표 경로는 **촬영 시각(t_ms)** 으로 판정한다. 그래서 가짜 벽시계 대신
`t_ms` 를 3fps 간격으로 준다. 도착 기준 초당 수락 장수 상한(남용 방어)에 걸리지 않게 `time.monotonic` 도 같은 간격으로 민다.
"""
from __future__ import annotations

from collections.abc import Iterable
from unittest import mock

from starlette.requests import Request

from app.api.endpoints import pose_frames
from app.models.pose import Landmark, PoseFramesRequest, PoseFramesResponse

NONCE = "test-nonce"
FRAME_INTERVAL_MS = 333  # 3fps — 사진 경로 시험이 쓰던 간격 그대로


def _request() -> Request:
    return Request({"type": "http", "method": "POST", "path": "/api/v1/pose/frames", "headers": []})


def rows(landmarks: list[Landmark] | None) -> list[list[float]] | None:
    """Landmark 목록 → 요청의 `lm`(33 × [x, y, z, visibility]). 빈 목록·None 은 «사람 없음».

    시험 자료 중에는 필요한 관절만 든 것(런지 12개)이 있다 — 앱은 늘 33개를 보내므로 빈 자리는 «안 보이는 점»
    (visibility 0)으로 채운다. 분석기는 가시성 낮은 관절을 안 쓰므로 판정은 같다.
    """
    if not landmarks:
        return None
    out = [[0.5, 0.5, 0.0, 0.0] for _ in range(33)]
    for lm in landmarks:
        out[lm.index] = [lm.x, lm.y, lm.z, lm.visibility]
    return out


def send(session_id: int, landmarks: list[Landmark] | None, t_ms: int, *, nonce: str | None = NONCE,
         aspect: float = 1.0) -> PoseFramesResponse:
    """한 장을 보낸다. 도착 시각도 촬영 시각과 같이 민다."""
    req = PoseFramesRequest(session_id=session_id, session_nonce=nonce, pose_model="blazepose_full",
                            image_aspect_ratio=aspect, frames=[{"t_ms": t_ms, "lm": rows(landmarks)}])
    with mock.patch.object(pose_frames.time, "monotonic", return_value=1000.0 + t_ms / 1000):
        return pose_frames.detect_pose_frames(req, _request())


def replay(session_id: int, frames: Iterable[list[Landmark] | None], *, start_ms: int = 0,
           interval_ms: int = FRAME_INTERVAL_MS, nonce: str | None = NONCE,
           aspect: float = 1.0) -> list[PoseFramesResponse]:
    """여러 장을 한 장씩 차례로 보낸다(묶음 1장 = 사진 경로의 요청 1번과 같은 단위)."""
    return [send(session_id, lms, start_ms + i * interval_ms, nonce=nonce, aspect=aspect)
            for i, lms in enumerate(frames)]


def events(responses: Iterable[PoseFramesResponse], kind: str | None = None) -> list:
    """응답들의 사건을 순서대로 모은다. kind 를 주면 그 종류만."""
    out = [e for r in responses for e in r.events]
    return [e for e in out if kind is None or e.type == kind]
