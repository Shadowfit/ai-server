"""ShadowFit AI Server — FastAPI 진입점."""

import asyncio
import logging
import sys
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from app.api.router import api_router
from app.config import settings
from app.grpc.correlation import CorrelationHttpMiddleware, install_log_record_factory
from app.grpc.result_recovery import recover_saved_results
from app.grpc.result_spool import get_spool
from app.grpc.server import grpc_status, run_grpc_server, stop_grpc_server
from app.middleware.auth import InternalAuthMiddleware
from app.middleware.gzip_request import GzipRequestMiddleware
from app.observability import frame_path, metrics
from app.observability.json_logging import use_json_logs

# basicConfig 보다 먼저 — 포맷의 %(cid)s 를 채울 속성을 LogRecord 에 주입하는 팩토리를 건다.
# Spring 로그의 [cid|sessionId] 와 같은 id 라서 두 서비스 로그를 한 줄기로 이어 읽을 수 있다.
install_log_record_factory()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(cid)s] %(name)s: %(message)s",
)
if settings.LOG_FORMAT == "json":
    use_json_logs()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # MediaPipe 는 여기서 올리지 않는다 — 쓰는 곳은 기준 영상 추출뿐이고, 그건 별도 프로세스가 한다
    # (app/core/reference_extraction.py). 실시간 프레임의 관절은 앱이 찾는다.

    # 앞 프로세스가 못 보낸 결과를 되살린다. gRPC 를 열기 전이어야 한다(result_recovery.recover_saved_results).
    try:
        recover_saved_results()
    except Exception:  # 되살리기가 실패해도 새 운동은 받아야 한다. 파일은 남아 다음 시작 때 다시 읽는다
        logger.exception("[보관] 남은 결과를 되살리지 못했다")

    # gRPC 서버를 백그라운드 스레드로 함께 실행
    grpc_thread = threading.Thread(
        target=run_grpc_server, name="grpc-server", daemon=True
    )
    grpc_thread.start()
    logger.info("gRPC 서버 백그라운드 스레드 시작")

    # 스레드풀 상한·이벤트 루프 지체 샘플러. 🔴 limiter 는 RunVar 라 **루프 안에서** 띄워야
    # 같은 객체를 본다 — 그래서 여기다(모듈 최상단이 아니라).
    _pool_task = None
    if settings.FRAME_PATH_METRICS:
        _pool_task = asyncio.create_task(
            frame_path.sample_pool(frame_path.get_recorder()),  # type: ignore[arg-type]
            name="frame-path-pool-sampler",
        )
        logger.warning("🔬 스레드풀·루프 샘플러 ON — 20ms 주기")

    # GIL 지연 프로브(축 5). 🔴 **평범한 스레드**여야 한다 — 루프 태스크로 띄우면 루프
    # 지체와 같은 것을 재게 되어 둘의 차가 사라진다. 그 차가 이 프로브의 전부다.
    _gil_stop = None
    if settings.FRAME_PATH_METRICS and settings.GIL_PROBE_INTERVAL > 0:
        _gil_stop = threading.Event()
        threading.Thread(
            target=frame_path.probe_gil,
            args=(frame_path.get_recorder(), settings.GIL_PROBE_INTERVAL, _gil_stop),
            name="gil-probe",
            daemon=True,
        ).start()
    elif settings.GIL_PROBE_INTERVAL > 0:
        # 담을 자리가 없다. 조용히 넘어가면 「GIL 대기 0」 으로 읽힌다.
        logger.warning(
            "🔴 GIL_PROBE_INTERVAL 이 켜졌는데 FRAME_PATH_METRICS 가 꺼져 있다 — 프로브 안 뜬다"
        )

    # 방치된 세션 정리. 워커 프로세스마다 자기 레지스트리를 정리한다(세션 상태가 프로세스 안에만 있다).
    _reaper_stop = None
    if settings.SESSION_IDLE_TTL_SEC > 0:
        from app.grpc.session_reaper import run_reaper

        _reaper_stop = threading.Event()
        threading.Thread(
            target=run_reaper,
            args=(_reaper_stop, settings.SESSION_REAP_INTERVAL_SEC, settings.SESSION_IDLE_TTL_SEC),
            name="session-reaper",
            daemon=True,
        ).start()
    else:
        logger.warning("방치 세션 정리 OFF (SESSION_IDLE_TTL_SEC=0) — StopAnalysis 가 안 오면 상태가 재기동까지 남는다")

    yield

    if _reaper_stop is not None:
        _reaper_stop.set()
    if _pool_task is not None:
        _pool_task.cancel()
    if _gil_stop is not None:
        _gil_stop.set()

    # 종료 시 gRPC 서버 graceful stop
    stop_grpc_server()

    # 몇 세션이 남아 있었는지 남긴다 — 무중단 배포가 없는 지금 그 숫자가 곧 「배포 때 몇 명이 끊겼나」 다.
    # 세션 상태는 메모리에만 있어 복구되지 않는다(outbox §3-2). (예전에는 검출기 풀 shutdown 이 이 숫자를 냈다 — 2026-12-20 풀 삭제.)
    left = _get_registry().active_count()
    if left:
        logger.warning("종료 시 활성 세션 %d 개가 끊겼다", left)
    else:
        logger.info("종료 — 활성 세션 없음")


# DEBUG=false 는 두 compose 파일(dev·prod) 모두의 기본값이다 — 즉 컨테이너로 뜨는 이상
# 항상 꺼진다. venv로 직접 띄우는 로컬 개발(.env, DEBUG=true)에서만 열린다.
app = FastAPI(
    title=settings.APP_NAME,
    version="1.0.0",
    description="관절 좌표 실시간 판정, DTW 동기화율 계산, 기준 영상 좌표 추출 API",
    lifespan=lifespan,
    docs_url="/docs" if settings.DEBUG else None,
    redoc_url="/redoc" if settings.DEBUG else None,
    openapi_url="/openapi.json" if settings.DEBUG else None,
)

# 좌표 묶음의 gzip 본문을 푼다. 가장 먼저 add = 가장 안쪽이라, 여기서 낸 400·413 에도 CORS 헤더가 붙는다.
app.add_middleware(GzipRequestMiddleware)

# allow_credentials 는 쿠키/TLS 클라이언트 인증서 전용이다 — 인증은 Bearer 토큰
# (InternalAuthMiddleware) 하나뿐이고 이 코드베이스 어디도 쿠키를 안 쓴다. True로 두면
# allow_origins=["*"] 와 조합될 때 Starlette이 요청의 Origin을 그대로 반사(reflect)해
# "자격증명 포함 요청을 아무 오리진에서나 허용"이 된다 — 필요 없는 값이라 뺀다.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)
# 분기 H2 (프론트 → AI 직결) 대응 Bearer 토큰 검증.
# Starlette 는 나중에 add 한 미들웨어를 바깥쪽에 두므로 이 줄이 가장 바깥(요청 진입 시 첫 통과 지점)이 된다.
# OPTIONS preflight 와 /health 등 공개 경로는 미들웨어 내부에서 우회한다.
app.add_middleware(InternalAuthMiddleware)

# 상시 게이지 바인딩. 🔴 예전에는 아래 `FRAME_PATH_METRICS` 블록 **안**에 있어서, 계측이 꺼진
# 기본 구성에서는 `shadowfit_ai_active_sessions` · `..._complete_callback_pending` ·
# `..._in_flight` 가 바인딩 없이 **0 으로 고정**됐다 — 「세션 0 · 큐 0」 으로 읽히는 거짓 값이다.
# 이 게이지들은 스크레이프 시점에 읽는 값뿐이라 핫 경로 비용이 없고, 프레임 경로 계측과 무관하다.
#
# 살아 있는 세션 수를 «스크레이프 시점에» 읽게 붙인다 (#151). 생성/삭제 자리마다 inc/dec 를
# 심는 방식은 한 자리만 빠져도 조용히 어긋난다 — 레지스트리가 진실이다.
from app.grpc.session_state import get_registry as _get_registry

metrics.bind_active_sessions(lambda: _get_registry().active_count())

# CompleteAnalysis 콜백 풀 큐 깊이 (#614) — 스레드 상한의 반대편, «쌓임» 은 여기서만 보인다.
from app.grpc.exercise_servicer import get_complete_callback_pool as _get_callback_pool

metrics.bind_complete_callback_pool(_get_callback_pool())

# rep 전송 큐 깊이 (#676) — 응답 뒤로 미룬 Spring 전송이 쌓이는지.
from app.grpc.session_sender import get_session_sender as _get_session_sender

metrics.bind_rep_send_queue(lambda: _get_session_sender().pending())

# 회차 좌표의 늦은 재시도 대기 — Spring 이 끊긴 동안 메모리에 쌓이는 양.
from app.grpc.spring_client import pose_line as _pose_line

metrics.bind_pose_late_retry(_pose_line)

# 파일로 남겨 둔 결과 — 평소 0 이고, 오래된 것이 남으면 Spring 이 받지 못하고 있다.
metrics.bind_spool(lambda: get_spool().file_count(), lambda: get_spool().oldest_age_sec())

# 프레임 경로 계측 (decisions/ai-receive-path-scaling.md §12). 기본은 꺼져 있다.
#
# 인증 미들웨어보다 **뒤에** add 한다 = 가장 바깥이다. 재려는 것이 «요청이 도착한 순간부터
# 워커에 실릴 때까지» 라, 인증·CORS 가 무는 시간도 그 구간 안에 들어와야 한다.
if settings.FRAME_PATH_METRICS:
    _recorder = frame_path.install(settings.FRAME_PATH_SAMPLES)
    app.add_middleware(
        frame_path.FramePathMiddleware,
        recorder=_recorder,
        # Claude 선택(사용자 미확정): 사진 경로(`/pose`)를 걷어내 대상을 좌표 경로로 옮겼다. 좌표 핸들러에는 구간 표지
        # (mark_decoded·mark_inferred 등)가 없어 도착·반환 구간만 잡힌다 — 이 계측은 기본 꺼짐이라 그대로 둔다.
        path=f"{api_router.prefix}/pose/frames",
    )
    logger.warning(
        "🔬 프레임 경로 계측 ON — 표본 %d. 이 계측 자체가 GIL 을 잡는다. "
        "절대값을 인용하려면 계측 OFF 판과의 대조가 선행이다",
        settings.FRAME_PATH_SAMPLES,
    )

# 가장 바깥(모든 미들웨어 앞) — 이 뒤로 도는 모든 로그가 cid 를 갖게 하려면 그중 가장
# 먼저 실행돼야 한다. 프론트 → AI 직결(H2)이라 Spring 이 물려줄 id 가 없어 여기서 새로
# 발급한다 (gRPC 쪽은 CorrelationServerInterceptor 가 같은 역할).
app.add_middleware(CorrelationHttpMiddleware)

# GIL 스위치 간격을 바꾼다(후보 1순위 §10-1 을 흔드는 손잡이). 0 이면 안 건드린다.
if settings.GIL_SWITCH_INTERVAL > 0:
    sys.setswitchinterval(settings.GIL_SWITCH_INTERVAL)
    logger.warning(
        "🔬 sys.setswitchinterval(%.6f) — 기본값(0.005)이 아니다. 이 판의 조건에 적을 것",
        settings.GIL_SWITCH_INTERVAL,
    )

app.include_router(api_router)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """미처리 예외(버그) 전용 — 도메인 스킵 사유(프레임 응답의 `skip_reason`)와 다른 부류다.

    이게 없으면 FastAPI 기본 500 핸들러로 떨어져 이 저장소의 correlation id 로깅 규약
    (`install_log_record_factory`, `%(cid)s`) 밖으로 샌다 — 정상·의도된 스킵 경로는 전부
    이 규약을 지키는데 «진짜 버그» 경로만 추적이 안 되는 셈이었다.

    프레임 응답 모양으로 감싸지 않는다 — `skip_reason` enum(#267)은 «요청·세션이 이상하다»는
    정상 분류이지 «서버가 죽었다»가 아니다. 같은 모양에 욱여넣으면 그 구분이 무너진다.
    """
    logger.exception("미처리 예외 - %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"success": False, "error": "internal_error"})


@app.get("/metrics", include_in_schema=False)
async def prometheus_metrics() -> Response:
    """Prometheus 스크레이프 엔드포인트 (#151).

    🔴 **`/api/v1` 아래가 아니라 루트에 둔다.** 스크레이프 설정은 인프라가 쥐는 것이라
    앱의 버전 프리픽스를 따라다니면 안 된다 — Spring 의 관리 포트(`/actuator/prometheus`)와 같은 규약이다.

    인증은 안 건다(`PUBLIC_PATHS`). 안 그러면 Prometheus 가 401 을 받아 **영원히 DOWN 인 타깃**이
    되는데, 그건 prometheus.yml 이 «관측 스택이 고장난 것처럼 보인다» 고 경고한 바로 그 상태다.
    지표가 안 새는 근거는 인증이 아니라 **네트워크 경계**다(prod compose 가 이 포트를 호스트에 안 연다).
    """
    return Response(content=metrics.render(), media_type=metrics.CONTENT_TYPE)


@app.get("/health")
async def health_check():
    """gRPC 서버까지 살아 있어야 ok 다 (#430).

    🔴 **예전에는 무조건 ok 였다.** 그런데 gRPC 는 데몬 스레드에서 돌아 **스레드만 죽어도
    프로세스는 산다** — 그때 컨테이너는 `healthy`, HTTP 는 200, 그런데 Spring 은
    `Connection refused` 를 받고 세션이 전부 FAILED 로 떨어진다. 겉으로 드러나는 얼굴이
    원인과 안 닮아서 진단이 오래 걸린다(2026-08-23 에 세 판을 태웠다).

    compose 의 healthcheck 가 이 엔드포인트를 보므로, 503 을 내면 컨테이너가 `unhealthy` 로
    보인다 — 그게 이 변경이 노리는 전부다.

    ⚠️ **프로세스를 죽이지는 않는다.** `config.py` 의 `_assert_tokens_separated` 가
    *"로컬·테스트가 토큰 없이 도는 경로가 있다"* 고 적어둔 대로, 그 경로를 깨지 않는다.
    없애는 것은 «거짓 healthy» 뿐이다.

    ⚠️ 이 검사는 여전히 **얕다** — gRPC 스레드만 본다(#214, `loadtest/aws/bootstrap.sh`).
    """
    serving, error = grpc_status()
    body = {
        "status": "ok" if serving else "degraded",
        "service": settings.APP_NAME,
        "grpc": {"serving": serving, "error": error},
    }
    if not serving:
        return JSONResponse(status_code=503, content=body)
    return body
