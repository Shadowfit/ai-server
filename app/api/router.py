"""API 라우터 통합."""

from fastapi import APIRouter

from app.api.endpoints import pose_frames, sync
from app.observability import frame_path

api_router = APIRouter(prefix="/api/v1")
# 좌표 입력(온디바이스, 2026-12-10). 2026-12-20 사진 경로(`/pose`)를 걷어낸 뒤로 유일한 프레임 경로다.
# 세션 인증(nonce)과 워커 고정 라우팅(X-AI-Worker)을 탄다.
api_router.include_router(pose_frames.router)
api_router.include_router(sync.router)
# /video/analyze 는 제거했다(2026-11): 호출자 0건(#293)인데 크기 제한 없는 업로드를 받고 async 핸들러에서
# 블로킹 추론을 돌려 이벤트 루프를 막았다. 기준 좌표 추출의 정본은 gRPC ExtractReferenceData 다.
# 프레임 경로 계측 읽기(§12). 계측이 꺼져 있어도 라우트는 산다 — «꺼져 있음» 을 확인하는
# 것도 측정 절차의 일부다. 내부 토큰으로 연다.
api_router.include_router(frame_path.router)
