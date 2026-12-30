"""단계별 숫자(#1454) — AI 가 받은 프레임 수, 못 보낸 회차와 그 이유를 완료 통보에 싣는다."""
import contextvars
from unittest import mock

import httpx
import pytest

import exercise_pb2
from app.api.endpoints import pose_frames
from app.grpc import spring_client, transport
from app.grpc.rep_delivery import RepDelivery, rep_delivery
from app.grpc.session_state import get_registry
from tests import frames_driver
from tests.test_pose_frames import _standing_lm

SID = 145_401


@pytest.fixture(autouse=True)
def _clean():
    yield
    rep_delivery.forget(SID)
    get_registry().remove(SID)


def _stub(handler) -> transport.BackendStub:
    return transport.BackendStub(httpx.Client(base_url="http://spring", transport=httpx.MockTransport(handler)))


def _batch(rep: int) -> list:
    return [exercise_pb2.PoseDataRequest(rep_number=rep, timestamp_sec=rep, joint_coordinates="[]")]


def _send(rep: int, handler) -> None:
    rep_delivery.made(SID, rep)
    with mock.patch.object(spring_client, "get_stub", return_value=_stub(handler)), \
            mock.patch.object(spring_client.time, "sleep"), \
            mock.patch.object(spring_client.pose_line, "park", return_value=False):
        contextvars.copy_context().run(spring_client.report_pose_data_batch, SID, _batch(rep))


def _ok(_req):
    return httpx.Response(200, content=exercise_pb2.PoseDataResponse(success=True).SerializeToString())


def _refused(_req):
    return httpx.Response(500, headers={"X-Rpc-Status": "INTERNAL"}, text="저장 못 함")


def _proxy_error(_req):
    return httpx.Response(502, text="bad gateway")


def _down(_req):
    raise httpx.ConnectError("refused")


def test_회차마다_보냄_답없음_거절을_가른다():
    _send(1, _ok)
    _send(2, _down)
    _send(3, _refused)
    _send(4, _proxy_error)  # 앞단 프록시의 오류는 Spring 의 답이 아니다
    d = spring_client.build_complete_request(SID, 4, 80.0, frames=(100, 90, True)).delivery
    assert list(d.reps_no_answer) == [2, 4]
    assert (d.frames_received, d.frames_judged, d.frames_whole, d.first_rep_number) == (100, 90, True, 1)


def test_늦게라도_보내면_빠진다():
    _send(1, _down)
    request = exercise_pb2.PoseDataBatchRequest(session_id=SID, pose_data=_batch(1))
    with mock.patch.object(spring_client, "get_stub", return_value=_stub(_refused)):
        spring_client._send_pose_once(request, ())
    assert rep_delivery.no_answer(SID) == []  # 답은 왔다
    with mock.patch.object(spring_client, "get_stub", return_value=_stub(_ok)):
        spring_client._send_pose_once(request, ())
    assert SID in rep_delivery._sessions and not rep_delivery._sessions[SID]


def test_숫자를_모르면_싣지_않는다():
    """재시작으로 상태를 잃은 세션(finish_without_state). 0 으로 적으면 «하나도 못 받았다» 로 읽힌다."""
    assert not spring_client.build_complete_request(SID, 4, 0.0).HasField("delivery")


def test_완료_통보를_보내면_기록을_지운다():
    rep_delivery.made(SID, 1)
    with mock.patch.object(spring_client, "deliver_complete") as deliver:
        spring_client.report_complete_analysis(SID, 1, 80.0, frames=(1, 1, True))
    assert list(deliver.call_args.args[0].delivery.reps_no_answer) == [1]
    assert rep_delivery.no_answer(SID) == []


def test_끝나지_않은_세션이_쌓여도_상한을_넘지_않는다():
    line = RepDelivery(max_sessions=2)
    for sid in (1, 2, 3):
        line.made(sid, 1)
    assert line.no_answer(1) == []
    assert line.no_answer(3) == [1]


def test_다시_보낸_프레임은_한_번만_세고_버린_프레임도_센다():
    state = get_registry().create(session_id=SID, exercise_id=1, reference_angles=[[1.0] * 6],
                                  session_nonce=frames_driver.NONCE)
    req = pose_frames.PoseFramesRequest(
        session_id=SID, session_nonce=frames_driver.NONCE, pose_model="blazepose_full", image_aspect_ratio=1.0,
        frames=[{"t_ms": 0, "lm": _standing_lm()}, {"t_ms": 67, "lm": None}, {"t_ms": 70, "lm": _standing_lm()}])
    for _ in range(2):  # 답을 잃어 같은 묶음을 다시 보냈다
        pose_frames.detect_pose_frames(req, frames_driver._request())
    assert state.received_frame_count == 3
