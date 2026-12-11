"""검출기 풀·세션 지속시간·rep 전송 큐 지표 (#678·#674·#676)."""
from __future__ import annotations

import math
import threading
import time
from unittest import mock

from app.observability import metrics


def _value(name: str, labels: dict | None = None) -> float:
    v = metrics.REGISTRY.get_sample_value(name, labels or {})
    return 0.0 if v is None else v


def test_풀_자리가_없으면_거절을_센다() -> None:
    from app.core import mediapipe_detector as md

    pool = md.DetectorPool(1)
    with mock.patch.object(md, "PoseDetector", lambda: object()):
        before = _value("shadowfit_ai_detector_pool_rejected_total")
        assert pool.acquire(1) is True
        assert pool.acquire(2) is False
        assert _value("shadowfit_ai_detector_pool_rejected_total") == before + 1


def test_같은_세션_생성을_기다린_시간을_잰다() -> None:
    from app.core import mediapipe_detector as md

    gate = threading.Event()

    def slow_detector():
        gate.wait(5)
        return object()

    pool = md.DetectorPool(2)
    before = _value("shadowfit_ai_detector_pool_build_wait_seconds_count")
    with mock.patch.object(md, "PoseDetector", slow_detector):
        t = threading.Thread(target=pool.acquire, args=(7,))
        t.start()
        time.sleep(0.05)                        # 첫 스레드가 예약을 딴 뒤
        threading.Timer(0.1, gate.set).start()
        assert pool.acquire(7) is True          # 두 번째는 기다린다
        t.join(2)
    assert _value("shadowfit_ai_detector_pool_build_wait_seconds_count") == before + 1


def test_풀_게이지는_스크레이프_시점에_읽고_풀이_없으면_NaN() -> None:
    state = {"st": None}
    metrics.bind_detector_pool(lambda: state["st"])
    assert math.isnan(metrics.REGISTRY.get_sample_value("shadowfit_ai_detector_pool_in_use"))
    state["st"] = (3, 10)
    assert _value("shadowfit_ai_detector_pool_in_use") == 3
    assert _value("shadowfit_ai_detector_pool_capacity") == 10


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
