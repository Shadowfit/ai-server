"""자세 결함 계산(app/core/form_checks.py)과 미인정 때의 «상체 접힘» 안내."""

import unittest

from app.core.form_checks import HEEL_LIFT_RATIO, heel_lift, is_heel_lifted
from app.core.squat_counter import TRUNK_FOLD_MESSAGE, SquatCounter
from app.grpc.session_state import PerRepFrame
from app.models.pose import Landmark

from tests.test_squat_analyzer import _frame


def _rep(left: float, right: float, *, visibility: float = 0.9, frames: int = 9) -> list[PerRepFrame]:
    """정강이 길이 0.2 인 사람. 바닥에서 두 뒤꿈치가 정강이의 left·right 배만큼 올라간다."""
    out = []
    for i in range(frames):
        down = 2 <= i < frames - 2
        points = []
        for knee, ankle, heel, toe, lift in ((25, 27, 29, 31, left), (26, 28, 30, 32, right)):
            for index, y in ((knee, 0.7), (ankle, 0.9), (heel, 0.92 - (0.2 * lift if down else 0)), (toe, 0.95)):
                points.append(Landmark(index=index, x=0.5, y=y, z=0, visibility=visibility))
        out.append(PerRepFrame(timestamp_sec=i / 5, joint_coordinates="[]", angles=[],
                               smoothed_knee_angle=80.0 if down else 160.0, landmarks=points))
    return out


class HeelLiftTest(unittest.TestCase):
    def test_두_발이_함께_들릴_때만_결함이다(self) -> None:
        self.assertAlmostEqual(heel_lift(_rep(0.2, 0.3), 0.5625), 0.2)
        self.assertTrue(is_heel_lifted(_rep(HEEL_LIFT_RATIO + 0.01, 0.3), 1.0))
        self.assertFalse(is_heel_lifted(_rep(HEEL_LIFT_RATIO - 0.01, 0.3), 1.0))
        self.assertFalse(is_heel_lifted(_rep(0.0, 0.3), 1.0))

    def test_발이_흐리거나_장면이_모자라면_판정하지_않는다(self) -> None:
        self.assertIsNone(heel_lift(_rep(0.3, 0.3, visibility=0.4), 1.0))
        self.assertIsNone(heel_lift(_rep(0.3, 0.3, frames=9)[:4], 1.0))
        self.assertIsNone(heel_lift([], 1.0))
        missing = _rep(0.3, 0.3)
        missing[4].landmarks = [p for p in missing[4].landmarks if p.index != 30]
        self.assertIsNone(heel_lift(missing, 1.0))


class TrunkFoldRejectedTest(unittest.TestCase):
    def _messages(self, tilt: float) -> list[str]:
        # 무릎 125도는 바닥 기준(115도)에 못 미쳐 미인정이 된다.
        counter, out = SquatCounter(), []
        for i, (knee, lean) in enumerate([(172.0, 5.0)] * 5 + [(125.0, tilt)] * 6 + [(172.0, 5.0)] * 5):
            counter.update(_frame(knee, torso_tilt=lean), i / 5)
            if counter.rejected_event:
                out.append(counter.coaching_event)
        return out

    def test_상체만_접은_시도는_이유를_알려_준다(self) -> None:
        self.assertEqual(self._messages(80.0), [TRUNK_FOLD_MESSAGE])
        self.assertEqual(self._messages(30.0), ["이번 동작에서 충분히 내려간 장면을 확인하지 못했어요."])


if __name__ == "__main__":
    unittest.main()
