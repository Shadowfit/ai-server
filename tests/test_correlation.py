"""correlation id 전파 단위 테스트.

무거운 의존성(MediaPipe·전체 앱) 없이 미들웨어/유틸만 단독 검증한다.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import threading

from app.grpc.correlation import (
    METADATA_KEY,
    CorrelationHttpMiddleware,
    correlation_metadata,
    get_correlation_id,
    install_log_record_factory,
    sanitize,
    wrap,
)


def _run_request(headers, fn):
    """내부 호출 하나를 미들웨어에 태우고, 그 요청의 컨텍스트 안에서 fn 을 실행한 값을 돌려준다."""
    result = []

    async def app(scope, receive, send):
        result.append(fn())

    scope = {"type": "http", "path": "/internal/analysis/stop",
             "headers": [(k.encode(), v.encode("latin-1")) for k, v in headers]}
    # 빈 컨텍스트에서 돌려 다른 시험이 남긴 id 와 섞이지 않게 한다.
    contextvars.Context().run(asyncio.run, CorrelationHttpMiddleware(app)(scope, None, None))
    return result[0]


def test_sanitize_rejects_log_injection():
    assert sanitize("plain-id_1") == "plain-id_1"
    assert sanitize("  spaced-id  ") == "spaced-id"
    assert sanitize("evil\n2026-07-27 INFO 가짜 로그") is None
    assert sanitize("") is None
    assert sanitize("x" * 65) is None


def test_middleware_exposes_inbound_id_during_handler():
    assert _run_request([(METADATA_KEY, "cid-from-spring")], get_correlation_id) == "cid-from-spring"


def test_middleware_generates_id_when_absent():
    assert _run_request([], get_correlation_id).startswith("ai-in-")


def test_middleware_rejects_unsafe_inbound_id():
    seen = _run_request([(METADATA_KEY, "bad\nid")], get_correlation_id)
    assert "\n" not in seen
    assert seen.startswith("ai-in-")


def test_outgoing_metadata_always_carries_an_id():
    metadata = dict(correlation_metadata())
    assert metadata[METADATA_KEY]  # 컨텍스트가 비어도 새로 발급


def test_outgoing_metadata_reuses_inbound_id():
    """Spring → AI → (콜백) Spring 이 같은 id 로 이어지는지 — 두 서비스 로그를 잇는 핵심."""
    seen = _run_request([(METADATA_KEY, "end-to-end-1")], lambda: dict(correlation_metadata())[METADATA_KEY])
    assert seen == "end-to-end-1"


def test_log_record_factory_injects_cid():
    # 전역 팩토리를 갈아끼우므로 반드시 원복한다 — pytest 없이 한 프로세스에서
    # 함수를 직접 호출해 돌리는 방식이라, 안 되돌리면 뒤에 실행되는 테스트가 영향받는다.
    original_factory = logging.getLogRecordFactory()
    try:
        install_log_record_factory()
        record = logging.getLogRecordFactory()("t", logging.INFO, "p", 1, "msg", None, None)
        assert hasattr(record, "cid")
    finally:
        logging.setLogRecordFactory(original_factory)


def _in_thread(target):
    thread = threading.Thread(target=target)
    thread.start()
    thread.join()


def test_wrap_carries_id_across_thread_boundary():
    """threading.Thread 는 ContextVar 를 상속하지 않는다 — wrap 이 그 구멍을 메우는지."""
    seen: list[str] = []
    # 핸들러 안에서 백그라운드 콜백을 띄우는 실제 StopAnalysis 패턴 그대로
    _run_request([(METADATA_KEY, "across-thread-1")],
                 lambda: _in_thread(wrap(lambda: seen.append(get_correlation_id()))))
    assert seen == ["across-thread-1"]


def test_unwrapped_thread_loses_id():
    """wrap 이 없으면 실제로 끊긴다는 것 — 위 테스트가 무엇을 막고 있는지 고정한다."""
    seen: list[str] = []
    _run_request([(METADATA_KEY, "across-thread-2")],
                 lambda: _in_thread(lambda: seen.append(get_correlation_id())))
    assert seen == [""]


def test_metadata_is_stable_across_retries_in_background_thread():
    """컨텍스트가 빈 스레드에서도 한 작업의 재시도들이 같은 id 로 묶이는지.

    ensure_correlation_id 가 fallback id 를 컨텍스트에 심어두기 때문에 성립한다.
    """
    ids: list[str] = []

    def background():
        for _ in range(3):  # CompleteAnalysis 재시도 3회를 흉내
            ids.append(dict(correlation_metadata())[METADATA_KEY])

    thread = threading.Thread(target=background)
    thread.start()
    thread.join()

    assert ids[0].startswith("ai-")
    assert len(set(ids)) == 1
