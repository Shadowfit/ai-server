"""실시간 프레임 경로의 대상 연속성 (2026-12-10, docs/decisions/on-device-landmarks-input-design.md §11).

MediaPipe(지금은 앱이 돌린다)는 한 사람만 내고, 추적을 놓치면 다른 사람·거울 속 모습으로 넘어갈 수 있다. 몸통이 순간이동하면
그 프레임을 버리고 진행 중 시도를 무효화한다 — «잘못 세느니 안 센다».
"""
import unittest

from app.core.pose_filter import (
    LIVE_MAX_TORSO_SCALE_RATIO,
    LIVE_MAX_TORSO_SHIFT_X,
    LiveTargetContinuity,
)
from app.grpc.session_state import get_registry
from app.models.pose import Landmark, PoseSkipReason
from tests import frames_driver
from tests.test_squat_analyzer import _frame


def _moved(landmarks: list[Landmark], dx: float = 0.0, scale: float = 1.0) -> list[Landmark]:
    """몸 전체를 가로로 dx 옮기고, 발목 기준으로 scale 배 키운다(다른 사람·다른 거리 흉내)."""
    ox, oy = 0.5, 0.88
    return [
        Landmark(index=lm.index, x=ox + (lm.x - ox) * scale + dx, y=oy + (lm.y - oy) * scale,
                 z=lm.z, visibility=lm.visibility)
        for lm in landmarks
    ]


class LiveTargetContinuityTest(unittest.TestCase):
    def test_squat_motion_in_place_is_continuous(self) -> None:
        """선 자세 ↔ 깊이 앉기 ↔ 상체 크게 숙이기 — 제자리 동작은 한 번도 튀지 않는다."""
        cont = LiveTargetContinuity()
        for knee, tilt in [(172, 5), (85, 5), (70, 45), (172, 5), (60, 60), (172, 0)]:
            self.assertTrue(cont.check(_frame(knee, torso_tilt=tilt), 1.0), (knee, tilt))

    def test_lunge_sized_horizontal_step_is_continuous(self) -> None:
        cont = LiveTargetContinuity()
        self.assertTrue(cont.check(_frame(172), 1.0))
        self.assertTrue(cont.check(_moved(_frame(100), dx=0.2), 1.0))

    def test_jump_to_other_side_is_a_target_change(self) -> None:
        cont = LiveTargetContinuity()
        self.assertTrue(cont.check(_frame(172), 1.0))
        self.assertFalse(cont.check(_moved(_frame(172), dx=LIVE_MAX_TORSO_SHIFT_X + 0.05), 1.0))

    def test_much_smaller_person_is_a_target_change(self) -> None:
        cont = LiveTargetContinuity()
        self.assertTrue(cont.check(_frame(172), 1.0))
        self.assertFalse(cont.check(_moved(_frame(172), scale=1 / (LIVE_MAX_TORSO_SCALE_RATIO + 0.3)), 1.0))

    def test_rebases_on_new_position(self) -> None:
        """튄 뒤에는 새 위치가 기준이다 — 자리를 옮긴 사용자가 세션 끝까지 막히지 않는다."""
        cont = LiveTargetContinuity()
        far = _moved(_frame(172), dx=0.4)
        self.assertTrue(cont.check(_frame(172), 1.0))
        self.assertFalse(cont.check(far, 1.0))
        self.assertTrue(cont.check(far, 1.0))

    def test_alternating_people_never_settle(self) -> None:
        """두 사람이 번갈아 잡히면 매 프레임 튄다 — 아무것도 안 센다가 의도다."""
        cont = LiveTargetContinuity()
        a, b = _frame(172), _moved(_frame(172), dx=0.4)
        cont.check(a, 1.0)
        self.assertEqual([cont.check(x, 1.0) for x in (b, a, b, a)], [False] * 4)

    def test_invisible_torso_defers_judgement(self) -> None:
        cont = LiveTargetContinuity()
        self.assertTrue(cont.check(_frame(172), 1.0))
        hidden = [Landmark(index=lm.index, x=lm.x + 0.4, y=lm.y, z=lm.z, visibility=0.1) for lm in _frame(172)]
        self.assertTrue(cont.check(hidden, 1.0))
        # 판단을 미뤘으니 기준도 그대로다
        self.assertFalse(cont.check(_moved(_frame(172), dx=0.4), 1.0))

    def test_reset_accepts_next_person_as_new_baseline(self) -> None:
        cont = LiveTargetContinuity()
        cont.check(_frame(172), 1.0)
        cont.reset()
        self.assertTrue(cont.check(_moved(_frame(172), dx=0.4), 1.0))


class LivePoseTargetChangeTest(unittest.TestCase):
    """좌표 경로(`/pose/frames`)로 본다 — 2026-12-20 사진 경로 삭제 뒤 유일한 프레임 경로다."""

    def setUp(self) -> None:
        self._t_ms = 0

    def _run(self, session_id, landmarks):
        res = frames_driver.send(session_id, landmarks, self._t_ms)
        self._t_ms += frames_driver.FRAME_INTERVAL_MS
        return res

    def _reasons(self, res):
        return [s.reason for s in res.skipped]

    def _session(self, session_id):
        get_registry().remove(session_id)
        state = get_registry().create(session_nonce=frames_driver.NONCE, session_id=session_id,
                                      exercise_id=1, reference_angles=[])
        self.addCleanup(get_registry().remove, session_id)
        return state

    def test_target_change_skips_frame_and_invalidates_attempt(self) -> None:
        state = self._session(9301)
        first = self._run(9301, _frame(172))
        self.assertEqual(first.accepted, 1)

        res = self._run(9301, _moved(_frame(172), dx=0.4))

        self.assertEqual(res.accepted, 0)
        self.assertEqual(self._reasons(res), [PoseSkipReason.TARGET_CHANGED])
        self.assertEqual(state.target_change_count, 1)
        self.assertEqual(state.squat_counter.stage, "waiting_for_standing", "진행 중 시도가 무효화되지 않았다")
        self.assertEqual(len(state.current_rep_frames), 0)
        self.assertEqual(state.judged_frame_count, state.accepted_frame_count - 1)
        self.assertTrue(state.needs_intake_warning)

    def test_other_person_after_a_short_loss_is_a_target_change(self) -> None:
        """잠깐 놓친 사이 다른 사람이 잡히면 회차를 이어 세지 않는다 — 놓치는 동안에도 비교 기준을 남긴다."""
        state = self._session(9303)
        self._run(9303, _frame(172))
        self.assertEqual(self._reasons(self._run(9303, None)), [PoseSkipReason.NO_POSE])
        res = self._run(9303, _moved(_frame(172), dx=0.4))
        self.assertEqual(self._reasons(res), [PoseSkipReason.TARGET_CHANGED])
        self.assertEqual(state.squat_counter.stage, "waiting_for_standing")

    def test_next_frame_at_new_position_is_judged(self) -> None:
        """새 위치를 기준으로 다시 잡는다. 화면 가장자리면 가시성 갈래가 먼저라 왼쪽·오른쪽 0.2 씩만 옮긴다."""
        self._session(9302)
        left, right = _moved(_frame(172), dx=-0.2), _moved(_frame(172), dx=0.2)
        self.assertEqual(self._run(9302, left).accepted, 1)
        self.assertEqual(self._reasons(self._run(9302, right)), [PoseSkipReason.TARGET_CHANGED])
        res = self._run(9302, right)
        self.assertEqual(res.accepted, 1, res.skipped)


if __name__ == "__main__":
    unittest.main()
