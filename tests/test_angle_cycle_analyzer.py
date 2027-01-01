"""규칙(값)만으로 도는 공통 횟수 분석기 — 새 종목을 코드 없이 더할 수 있는가."""
import json
import math
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from app.core import analyzer_registry
from app.core.analyzer_registry import ExerciseRule, get_rule
from app.core.angle_cycle_analyzer import AngleCycle, StreamingAngleCycleAnalyzer
from app.grpc.session_state import SessionState, get_registry
from app.models.pose import Landmark, PoseFramesRequest
from tests.test_pose_frames import _SpringMocks, _request
from app.api.endpoints import pose_frames

_FIXTURES = Path(__file__).resolve().parents[2] / "frontend" / "lib" / "motion" / "fixtures"
_ELBOW = AngleCycle(joints=(("LEFT_SHOULDER", "LEFT_ELBOW", "LEFT_WRIST"),
                            ("RIGHT_SHOULDER", "RIGHT_ELBOW", "RIGHT_WRIST")),
                    flexed_angle=90, extended_angle=150)
_KNEE = AngleCycle(joints=(("LEFT_HIP", "LEFT_KNEE", "LEFT_ANKLE"), ("RIGHT_HIP", "RIGHT_KNEE", "RIGHT_ANKLE")),
                   flexed_angle=100, extended_angle=150)


def _arm(angle: float, *, right_visibility: float = 0.9) -> list[Landmark]:
    """팔꿈치 각도가 angle 인 33점. 오른팔의 가시도만 따로 준다."""
    pts = {i: (0.5, 0.5, 0.0) for i in range(33)}
    rad = math.radians(angle)
    for shoulder, elbow, wrist, vis in ((11, 13, 15, 0.9), (12, 14, 16, right_visibility)):
        pts[shoulder], pts[elbow] = (0.5, 0.3, vis), (0.5, 0.5, vis)
        pts[wrist] = (0.5 + 0.2 * math.sin(rad), 0.5 - 0.2 * math.cos(rad), vis)
    return [Landmark(index=i, x=x, y=y, z=0.0, visibility=v) for i, (x, y, v) in pts.items()]


def _count(angles: list[float], *, step: float = 0.2, rule: AngleCycle = _ELBOW, **kw) -> int:
    state, analyzer = SessionState(1, 99), StreamingAngleCycleAnalyzer(rule)
    for i, a in enumerate(angles):
        analyzer.process_frame(state, _arm(a, **kw), timestamp_sec=i * step)
    return state.rep_count


_REP = [170, 130, 85, 70, 70, 110, 160, 170]


class AngleCycleTest(unittest.TestCase):
    def test_counts_full_cycles(self) -> None:
        self.assertEqual(_count(_REP * 3), 3)

    def test_shallow_and_half_way_do_not_count(self) -> None:
        self.assertEqual(_count([170, 130, 110, 110, 130, 170] * 3), 0)
        self.assertEqual(_count([170, 130, 80, 70, 110, 130, 130]), 0)

    def test_jitter_shorter_than_min_rep_does_not_count(self) -> None:
        self.assertEqual(_count([170, 60, 60, 60, 175, 175, 175], step=0.1), 0)

    def test_hidden_far_side_is_ignored(self) -> None:
        self.assertEqual(_count(_REP * 2, right_visibility=0.1), 2)

    def test_lost_pose_drops_the_attempt_but_keeps_the_count(self) -> None:
        state, analyzer = SessionState(1, 99, rep_count=4), StreamingAngleCycleAnalyzer(_ELBOW)
        for i, a in enumerate([170, 85, 70, 70]):
            analyzer.process_frame(state, _arm(a), timestamp_sec=i * 0.2)
        hidden = [replace(lm, visibility=0.0) for lm in _arm(70)]
        self.assertEqual(analyzer.process_frame(state, hidden, timestamp_sec=0.8), (None,) * 5)
        for i in range(5):
            analyzer.process_frame(state, _arm(170), timestamp_sec=1.0 + i * 0.2)
        self.assertEqual(state.rep_count, 4)

    def test_bad_rule_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            AngleCycle(joints=_ELBOW.joints, flexed_angle=150, extended_angle=90)

    def test_recorded_squats_match_the_squat_analyzer(self) -> None:
        """실촬영 스쿼트를 무릎 규칙 하나로 세도 전용 분석기와 횟수가 같다."""
        for name in ("squat_normal_01.json", "squat_normal_02.json"):
            rec = json.loads((_FIXTURES / name).read_text(encoding="utf-8"))
            counts = []
            for analyzer in (get_rule("squat").analyzer, StreamingAngleCycleAnalyzer(_KNEE)):
                state = SessionState(1, 1)
                for f in rec["frames"]:
                    lms = [Landmark(index=i, x=x, y=y, z=z, visibility=v) for i, (x, y, z, v) in enumerate(f["lm"])]
                    analyzer.process_frame(state, lms, timestamp_sec=f["t"], image_aspect_ratio=rec["aspect"])
                counts.append(state.rep_count)
            with self.subTest(recording=name):
                self.assertGreater(counts[0], 0)
                self.assertEqual(counts[0], counts[1])


class NewExerciseByRuleOnlyTest(unittest.TestCase):
    """규칙표에 한 줄을 넣는 것만으로 `/pose/frames` 까지 이어지는가."""

    def test_end_to_end(self) -> None:
        rule = ExerciseRule(StreamingAngleCycleAnalyzer(_ELBOW))
        with mock.patch.dict(analyzer_registry.RULES, {"pushup": rule}):
            self.assertEqual(analyzer_registry.resolve_exercise_type(12, "PUSHUP"), "pushup")
            state = get_registry().create(session_id=98765, exercise_id=12, reference_angles=[],
                                          exercise_type="pushup", session_nonce="n")
            self.addCleanup(get_registry().remove, 98765)
            spring = _SpringMocks(self)
            frames = [{"t_ms": i * 200, "lm": [[p.x, p.y, 0.0, p.visibility] for p in _arm(a)]}
                      for i, a in enumerate(_REP)]
            res = pose_frames.detect_pose_frames(
                PoseFramesRequest(session_id=98765, session_nonce="n", pose_model="blazepose_full",
                                  image_aspect_ratio=1.0, frames=frames), _request())

            self.assertEqual((res.rep_count, state.rep_count, len(spring.batches)), (1, 1, 1))
            self.assertIsNone(res.sync_rate)
            self.assertIsNone(res.squat)
            self.assertIsNone(res.lunge)


if __name__ == "__main__":
    unittest.main()
