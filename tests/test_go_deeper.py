"""운동 중 «조금 더 앉아보세요» 판정 (#256) — 언제 켜지고 언제 안 켜지는가.

각도 열 배치는 EXERCISE_ANGLES['squat'] 순서(무릎 L·R, 고관절 L·R). 기준은 운영과 같은 최저 무릎 71°·고관절 63° 로 둔다.
"""
import unittest
from unittest import mock

from app.api.endpoints import pose_frames
from app.core.dtw_calculator import compute_sync_rate, knee_depth_is_main_gap
from app.core.squat_analyzer import StreamingSquatAnalyzer
from app.grpc.session_state import PerRepFrame, SessionState
from tests.test_pose_frames import _Base, _load, _SpringMocks


def _rep(knee_min: float, hip_min: float, n: int = 11) -> list[list[float]]:
    """170° 로 서 있다가 최저점까지 갔다 돌아오는 반복."""
    out = []
    for i in range(n):
        d = 1 - abs(2 * i / (n - 1) - 1)
        knee, hip = 170 - (170 - knee_min) * d, 170 - (170 - hip_min) * d
        out.append([knee, knee, hip, hip])
    return out


_REF = _rep(71, 63)


class MainGapTest(unittest.TestCase):
    def test_shallow_knee_is_main_gap(self) -> None:
        self.assertTrue(knee_depth_is_main_gap(_REF, _rep(95, 63)))

    def test_within_tolerance_or_deeper_is_not(self) -> None:
        for knee in (76, 71, 55):  # 허용 오차 5° 끝 · 기준과 같음 · 기준보다 깊음
            with self.subTest(knee=knee):
                self.assertFalse(knee_depth_is_main_gap(_REF, _rep(knee, 63)))

    def test_hip_gap_does_not_blame_the_knee(self) -> None:
        """무릎은 1° 남짓 모자라고 고관절이 크게 모자란 반복 — 점수는 낮지만 이유는 깊이가 아니다."""
        user = _rep(77, 120)
        self.assertLess(compute_sync_rate(_REF, user), 80)
        self.assertFalse(knee_depth_is_main_gap(_REF, user))


class RepEventTest(unittest.TestCase):
    def _event(self, knee_min: float, **over):
        state = SessionState(session_id=1, exercise_id=1)
        state.reference_angles = over.pop("reference", _REF)
        for k, v in over.items():
            setattr(state, k, v)
        *frames, last = _rep(knee_min, 63)
        for i, a in enumerate(frames):
            state.current_rep_frames.append(PerRepFrame(timestamp_sec=i * 0.3, joint_coordinates="{}", angles=a))
        return StreamingSquatAnalyzer()._summarize_rep(state, last)

    def test_shallow_counted_rep(self) -> None:
        ev = self._event(95)
        self.assertNotEqual(ev.feedback_message, "자세 양호")
        self.assertTrue(ev.go_deeper)

    def test_good_rep_is_never_told(self) -> None:
        """«양호» 를 받은 반복은 무릎이 조금 모자라도 말하지 않는다."""
        ev = self._event(78)
        self.assertEqual(ev.feedback_message, "자세 양호")
        self.assertFalse(ev.go_deeper)

    def test_half_mode_rehab_and_missing_reference_are_silent(self) -> None:
        for over in ({"depth_mode": "HALF"}, {"persona": "REHAB"}, {"reference": []}):
            with self.subTest(**over):
                self.assertFalse(self._event(95, **over).go_deeper)


class FramesResponseTest(_Base):
    """실촬영 녹화를 `/pose/frames` 로 흘려 사건까지 실리는지."""

    def _reps(self, name: str, reference: list[list[float]], exercise: str = "squat"):
        rec, state = _load(name), self._session(exercise)
        state.reference_angles = reference
        _SpringMocks(self)
        events = []
        frames = [{"t_ms": round(f["t"] * 1000), "lm": f["lm"]} for f in rec["frames"]]
        for i in range(0, len(frames), 3):
            chunk = frames[i:i + 3]
            with mock.patch.object(pose_frames.time, "monotonic", return_value=1000 + chunk[-1]["t_ms"] / 1000):
                events.extend(self._send(state, chunk, aspect=rec["aspect"]).events)
        reps = [e for e in events if e.type == "REP_COMPLETED"]
        self.assertTrue(reps, "녹화가 0회면 아무것도 시험하지 않는다")
        self.assertFalse([e for e in events if e.type != "REP_COMPLETED" and e.go_deeper])
        return reps

    def test_event_carries_flag(self) -> None:
        deeper_reference = _rep(20, 20)  # 녹화의 누구보다 깊은 기준 — 모든 회차가 얕다
        self.assertTrue(all(e.go_deeper for e in self._reps("squat_normal_01.json", deeper_reference)))

    def test_lunge_never_carries_flag(self) -> None:
        self.assertFalse(any(e.go_deeper for e in self._reps("lunge_normal_01.json", _REF, "lunge")))
