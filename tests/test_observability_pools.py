"""세션 지속시간·rep 전송 큐 지표 (#674·#676). (검출기 풀 지표 #678 은 풀과 함께 2026-12-20 삭제.)"""
from __future__ import annotations

from app.observability import metrics


def _value(name: str, labels: dict | None = None) -> float:
    v = metrics.REGISTRY.get_sample_value(name, labels or {})
    return 0.0 if v is None else v


def test_rep_전송_큐_깊이를_읽는다() -> None:
    metrics.bind_rep_send_queue(lambda: 4)
    assert _value("shadowfit_ai_rep_send_pending") == 4


def test_방치_정리된_세션의_지속시간을_reaped_로_센다() -> None:
    from app.grpc.session_state import SessionStateRegistry

    reg = SessionStateRegistry()
    st = reg.create(session_id=501, exercise_id=1, reference_angles=[])
    before = _value("shadowfit_ai_session_duration_seconds_count", {"outcome": "reaped"})
    reg.reap_idle(10, now=st.created_mono + 100)
    assert _value("shadowfit_ai_session_duration_seconds_count", {"outcome": "reaped"}) == before + 1
