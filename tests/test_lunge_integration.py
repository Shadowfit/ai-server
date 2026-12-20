"""런지 세션을 프레임 경로로 돌린다 — 좌표 경로(`/pose/frames`). 2026-12-20 사진 경로 삭제 때 옮겼다."""
from unittest.mock import Mock

import pytest

import exercise_pb2
from app.api.endpoints import frame_common
from app.grpc import exercise_servicer
from app.grpc.session_state import PerRepFrame, get_registry
from app.models.pose import PoseSkipReason
from tests import frames_driver
from tests.test_lunge_analyzer import frame


@pytest.fixture
def session():
    sid = 92501
    get_registry().remove(sid)
    request = exercise_pb2.AnalyzeRequest(exercise_id=2, session_id=sid, session_nonce="owner")
    assert exercise_servicer.ExerciseServicer().StartAnalysis(request, Mock()).success
    state = get_registry().get(sid)
    yield state
    get_registry().remove(sid)


def test_lunge_frames_emit_one_persistable_rep_and_no_squat_feedback(session, monkeypatch):
    report = Mock(return_value=True)
    concurrent_frame = PerRepFrame(99, "[]", [175, 175])
    def accept_next_frame_during_callback(*_):
        with session.state_lock:
            session.current_rep_frames.append(concurrent_frame)
        return True
    report.side_effect = accept_next_frame_during_callback
    feedback = Mock(return_value=True)
    monkeypatch.setattr(frame_common.spring_client, "report_pose_data_batch", report)
    monkeypatch.setattr(frame_common, "flush_pending_feedback", feedback)
    frames = [frame(**kwargs)
              for kwargs in ({}, {"left_step": .3, "left": 145, "right": 145},
                             {"left_step": .3, "left": 90, "right": 85}, {"left_step": .3}, {})
              for _ in range(3)]
    responses = frames_driver.replay(session.session_id, frames, interval_ms=340, nonce="owner")
    for response in responses:
        assert response.success
        assert response.lunge is not None
        assert response.sync_rate is None
    response = responses[-1]
    assert response.rep_count == 1
    assert response.lunge.left_reps == 1
    report.assert_called_once()
    sent = report.call_args.args[1]
    assert sent and all(f.rep_number == 1 for f in sent)
    # 2026-09-27: 좌우별 깊이 채점을 백엔드에서 하려면 어느 다리인지가 프레임 단위로
    # pose_data까지 내려가야 한다 — left_step을 준 이 rep은 "left"가 나가야 한다.
    assert all(f.lead_leg == "left" for f in sent)
    assert not session.pending_feedback_events
    assert concurrent_frame in session.current_rep_frames


def test_no_pose_from_nonowner_cannot_reset_lunge(session):
    from app.core.lunge_analyzer import LungeState
    session.lunge_state = LungeState(phase="returning", lead_leg="left")
    response = frames_driver.send(session.session_id, None, 0, nonce="wrong")
    # 소유권 대조가 첫 줄이라 판정까지 가지 않는다 — «세션 없음» 과 같은 모양이다(#187 안 (d)).
    assert response.skip_reason == PoseSkipReason.SESSION_NOT_FOUND
    assert session.lunge_state.phase == "returning"
    frames_driver.send(session.session_id, None, 0, nonce="owner")
    assert session.lunge_state.phase == "ready"


def test_lunge_reattach_without_reference_restores_total_and_preserves_live_state(session):
    servicer = exercise_servicer.ExerciseServicer()
    req = exercise_pb2.ReattachRequest(exercise_id=2, session_id=session.session_id,
                                      initial_rep_count=7, session_nonce="owner")
    live = servicer.ReattachAnalysis(req, Mock())
    assert live.success and live.already_active and live.rep_count == 0
    get_registry().remove(session.session_id)
    restored = servicer.ReattachAnalysis(req, Mock())
    assert restored.success and not restored.already_active and restored.rep_count == 7
