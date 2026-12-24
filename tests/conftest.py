"""전 테스트 공통 설정."""
import pytest

from app.config import settings


@pytest.fixture(autouse=True)
def _no_late_complete_retry_by_default(monkeypatch):
    """CompleteAnalysis «느린 재시도»(#799)를 기본으로 끈다.

    켜 두면 즉시 재시도를 다 쓰는 시험이 30초 뒤에 울리는 **실제 타이머**를 남기고, 그 타이머가 다른 시험이 도는 중에 진짜 gRPC
    연결을 시도한다 — 시험 사이로 새는 비결정적 소음이다. 느린 재시도를 보는 시험(`test_complete_late_retry.py`)만 이 값을 올려 쓴다.
    """
    monkeypatch.setattr(settings, "COMPLETE_RETRY_WINDOW_SEC", 0)
    monkeypatch.setattr(settings, "POSE_RETRY_WINDOW_SEC", 0)     # 회차 좌표의 늦은 재시도도 같은 이유로 끈다


class _InlinePool:
    """제출하자마자 그 자리에서 돈다 — 전송 큐(#676)를 동기로 만들어, 요청이 끝난 뒤 바로 Spring 호출을 확인하는 시험이 그대로 돈다."""

    def submit(self, fn, *args) -> None:
        fn(*args)


@pytest.fixture(autouse=True)
def _inline_session_sender():
    """rep 전송 큐를 기본으로 동기로 돌린다. 큐가 «응답을 기다리게 하지 않는다» 는 것 자체는 `test_session_sender.py` 가 본다."""
    from app.grpc import session_sender

    session_sender.set_session_sender(session_sender.SessionSendQueue(_InlinePool()))
    yield
    session_sender.set_session_sender(None)
