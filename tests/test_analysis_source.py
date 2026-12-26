"""완료 통보의 프레임 입력 방식·관절 모델 (2026-12-10, 온디바이스 설계 §6).

세션 입력은 첫 프레임이 정한다(SessionState.input_source: "server" 사진 · "device" 좌표 · None 모름). 완료 통보가 그 값을
proto `AnalysisSource` 로 옮겨 Spring 에 보내고, Spring 이 세션 행에 남긴다 — 리포트·정확도 비교·운영 지표가 이 값으로 갈린다.
"""
import contextvars
from unittest import mock

import pytest

import exercise_pb2
from app.grpc import exercise_servicer as servicer_mod
from app.grpc import spring_client
from app.grpc.session_state import SessionState


def _sent(**kwargs):
    sent = []
    stub = mock.MagicMock()
    stub.CompleteAnalysis.side_effect = lambda request, **_k: (sent.append(request), mock.MagicMock())[1]
    with mock.patch.object(spring_client, "get_stub", return_value=stub):
        # 복사한 컨텍스트 안에서 부른다 — 완료 통보가 상관 ID 를 컨텍스트에 남겨 뒤 시험(test_correlation)에 새지 않게
        # (test_complete_late_retry 와 같은 방식).
        contextvars.copy_context().run(spring_client.report_complete_analysis, 1, 5, 80.0, **kwargs)
    assert len(sent) == 1
    return sent[0]


@pytest.mark.parametrize("source,expected", [
    ("server", exercise_pb2.ANALYSIS_SOURCE_SERVER),
    ("device", exercise_pb2.ANALYSIS_SOURCE_DEVICE),
    (None, exercise_pb2.ANALYSIS_SOURCE_UNSPECIFIED),
    ("something-new", exercise_pb2.ANALYSIS_SOURCE_UNSPECIFIED),
])
def test_입력_방식을_proto_enum_으로_싣는다(source, expected):
    assert _sent(analysis_source=source).analysis_source == expected


def test_관절_모델을_싣고_없으면_빈_문자열이다():
    assert _sent(analysis_source="device", pose_model="blazepose_full").pose_model == "blazepose_full"
    assert _sent(analysis_source="server").pose_model == ""


def test_인자를_안_주면_모름이다():
    """이 인자를 모르는 기존 호출부가 어느 쪽으로도 잘못 넣지 않는다."""
    request = _sent()
    assert request.analysis_source == exercise_pb2.ANALYSIS_SOURCE_UNSPECIFIED
    assert request.pose_model == ""


def test_proto_기본값_0_이_모름이다():
    """배포 순서가 어느 쪽이든 안 깨지는 근거 — 이 필드를 모르는 구버전 AI 의 메시지는 0(모름)으로 읽힌다."""
    assert exercise_pb2.SessionCompleteRequest().analysis_source == exercise_pb2.ANALYSIS_SOURCE_UNSPECIFIED == 0


@pytest.mark.parametrize("source,model", [("device", "blazepose_lite"), ("server", None), (None, None)])
def test_완료_통보가_세션의_입력_방식을_넘긴다(source, model):
    state = SessionState(session_id=1, exercise_id=1)
    state.input_source, state.pose_model = source, model
    with mock.patch.object(servicer_mod, "spring_client") as client, \
            mock.patch("app.api.endpoints.frame_common.flush_pending_feedback"):
        contextvars.copy_context().run(servicer_mod._send_complete_analysis, state)
    kwargs = client.report_complete_analysis.call_args.kwargs
    assert kwargs["analysis_source"] == source
    assert kwargs["pose_model"] == model


def test_판정_규칙을_싣고_안_주면_빈_문자열이다():
    assert _sent(judgement_rule="r1-80-60").judgement_rule == "r1-80-60"
    assert _sent().judgement_rule == ""
