"""BACK_BENT 감지기 배선 (#193·#228) — rep 완성 뒷처리(`frame_common.finish_rep`)의 `report_feedback_batch` 호출 조건.

절대 임계값(35°, `squat_analyzer.analyze_squat_frames:228` 재사용)을 기존 3종 심각도 게이트와
결합해 "무슨 결함인지"를 정한다. 판정 자체(각도 계산)는 `_torso_tilt_degrees` 재사용이라 여기서
다시 재지 않는다 — 이 파일이 고정하는 것은 **그 결과로 호출하느냐 마느냐**뿐이다.

2026-12-20 사진 경로를 걷어내면서 좌표 경로(`/pose/frames`)로 옮겼다(tests/frames_driver.py).
"""

import unittest
from unittest import mock

from app.api.endpoints import frame_common
from app.grpc import spring_client
from app.grpc.session_state import get_registry

from tests import frames_driver
from tests.test_squat_analyzer import _frame

# waiting_for_standing → ready → bottom → standing 전이가 StreamingSquatAnalyzer 의 3프레임
# rolling smoothing 을 확실히 수렴시키도록 넉넉히 반복한다 (정확한 최소 프레임 수를 세지 않고
# 여유를 둔다 — 이 테스트의 관심사는 감지기 튜닝이 아니라 콜백 배선이다).
_STANDING = 172.0
_BOTTOM = 90.0
_REP_SEQUENCE = [_STANDING] * 4 + [_BOTTOM] * 8 + [_STANDING] * 4


def _session(test: unittest.TestCase, session_id: int):
    # reference_angles=[] → _summarize_rep 이 sync_rate=0.0 을 내므로, 게이트("자세 양호"
    # 아님)가 항상 트리거된다 — "무슨 유형인지"만 기울기 값에 따라 갈리게 만드는 장치다.
    get_registry().remove(session_id)
    state = get_registry().create(session_nonce=frames_driver.NONCE, session_id=session_id, exercise_id=1,
                                  reference_angles=[])
    test.addCleanup(get_registry().remove, session_id)
    return state


class BackBentFeedbackCallbackTest(unittest.TestCase):
    def _run_rep(self, session_id: int, torso_tilt: float):
        # torso_tilt 는 bottom 프레임에서만 준다 — squat_counter.SquatCounter 는 standing 판정에
        # hip_angle 도 보므로, 서 있는 프레임까지 기울이면 standing 에 도달하지 못해 rep 자체가
        # 완성되지 않는다(이 테스트의 관심사는 등 굽음 감지이지 자세 판정이 아니다).
        frames = [_frame(angle, torso_tilt=torso_tilt if angle == _BOTTOM else 5.0) for angle in _REP_SEQUENCE]
        with mock.patch.object(frame_common.spring_client, "report_pose_data_batch"), \
            mock.patch.object(frame_common.spring_client, "report_feedback_batch") as mock_fb:
            # flush_pending_feedback 이 outcome 을 언패킹한다 — 기본 반환을 성공으로 둬서
            # 버퍼가 정상적으로 비워지는 경로를 태운다(그래야 무한루프 없이 한 번에 끝난다).
            mock_fb.return_value = (spring_client.FeedbackBatchOutcome.OK, 1)
            responses = frames_driver.replay(session_id, frames)
        return responses, mock_fb

    def test_기울기가_35도를_넘고_게이트도_실패하면_BACK_BENT_를_보낸다(self) -> None:
        _session(self, 9301)
        responses, mock_fb = self._run_rep(9301, torso_tilt=60.0)

        self.assertTrue(frames_driver.events(responses, "REP_COMPLETED"), "테스트 전제: rep 이 완성돼야 한다")
        self.assertEqual(
            [e.message for e in frames_driver.events(responses, "COACHING")],
            ["스쿼트 깊이를 확인하고 1회 기록했어요."],
        )
        mock_fb.assert_called_once()
        session_id, set_no, is_final, events = mock_fb.call_args.args
        self.assertEqual(session_id, 9301)
        self.assertEqual(set_no, 1)
        self.assertFalse(is_final)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].feedback_type, "BACK_BENT")
        # 같은 판정이 앱 응답에도 실린다 — 운동 중 음성·화면 안내의 재료다.
        self.assertEqual([e.feedback_type for e in frames_driver.events(responses, "REP_COMPLETED")], ["BACK_BENT"])

    def test_상체가_접히면_자세_양호여도_TRUNK_FOLD_하나만_보낸다(self) -> None:
        for good in (False, True):
            with self.subTest(good=good):
                state = _session(self, 9303)
                if good:  # 기준 0점이면 어떤 점수든 «자세 양호»
                    state.sync_good_threshold, state.sync_warn_threshold = 0.0, 0.0
                responses, mock_fb = self._run_rep(9303, torso_tilt=75.0)
                self.assertEqual([e.feedback_type for e in frames_driver.events(responses, "REP_COMPLETED")],
                                 ["TRUNK_FOLD"])
                self.assertEqual([e.feedback_type for c in mock_fb.call_args_list for e in c.args[3]], ["TRUNK_FOLD"])

    def test_기울기가_35도_밑이면_유형을_안_보낸다(self) -> None:
        _session(self, 9302)
        responses, mock_fb = self._run_rep(9302, torso_tilt=5.0)

        self.assertEqual([e.feedback_type for e in frames_driver.events(responses, "REP_COMPLETED")], [None])
        mock_fb.assert_not_called()

    def test_얕은_동작은_카운트하지_않고_화면용_안내를_한번_보낸다(self) -> None:
        _session(self, 9303)
        sequence = [172.0] * 4 + [120.0] * 4 + [172.0] * 4
        with mock.patch.object(frame_common.spring_client, "report_pose_data_batch") as mock_pose, \
            mock.patch.object(frame_common.spring_client, "send_rejected_attempt") as mock_rejected:
            responses = frames_driver.replay(9303, [_frame(angle) for angle in sequence])
        self.assertFalse(frames_driver.events(responses, "REP_COMPLETED"))
        self.assertEqual([e.message for e in frames_driver.events(responses, "COACHING")],
                         ["이번 동작에서 충분히 내려간 장면을 확인하지 못했어요."])
        mock_pose.assert_not_called()
        # 세지 않은 시도는 «미인정» 1건으로 남는다(2026-10-21) — 자세한 계약은 test_rejected_attempts.py
        mock_rejected.assert_called_once()


class SquatProgressInResponseTest(unittest.TestCase):
    """앱이 «준비됐는지/지금 뭘 해야 하는지»를 화면에 보여주려면 응답에 스쿼트 단계가 실려야 한다."""

    def test_응답에_스쿼트_단계가_실리고_서면_준비_완료가_된다(self) -> None:
        _session(self, 9304)
        sequence = [172.0] * 4 + [90.0] * 6 + [172.0] * 4
        with mock.patch.object(frame_common.spring_client, "report_pose_data_batch"), \
            mock.patch.object(frame_common.spring_client, "report_feedback_batch") as mock_fb:
            mock_fb.return_value = (spring_client.FeedbackBatchOutcome.OK, 1)
            responses = frames_driver.replay(9304, [_frame(angle) for angle in sequence])
        stages = [r.squat.stage for r in responses if r.squat is not None]
        self.assertTrue(stages, "스쿼트 응답에 squat 진행 상태가 없다")
        self.assertIn("ready", stages)
        self.assertTrue(all(r.squat.guidance for r in responses if r.squat is not None))


if __name__ == "__main__":
    unittest.main()
