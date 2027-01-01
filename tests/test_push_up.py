"""푸시업 규칙(analyzer_registry 의 push_up). 실제 푸시업 영상은 아직 없다 — 여기서 확인하는 것은 «합성 좌표로 세는가» 와
«실제 사람의 스쿼트·런지 좌표를 푸시업으로 세지 않는가» 까지다(docs/decisions/push-up-repetition-counting.md)."""
import gzip
import json
import math
import unittest
from dataclasses import replace
from pathlib import Path

from app.core.analyzer_registry import get_rule, resolve_exercise_type
from app.grpc.session_state import SessionState
from app.models.pose import Landmark
from tests.rep_accuracy import DATA

_FIXTURES = Path(__file__).resolve().parents[2] / "frontend" / "lib" / "motion" / "fixtures"
_ELBOWS = [170, 140, 105, 85, 85, 110, 140, 165, 170]


def _body(elbow: float, slope: float, *, aspect: float = 0.75, far_side: float = 0.9) -> list[Landmark]:
    """옆에서 본 몸. slope 는 어깨→골반 선이 바닥과 이루는 각, elbow 는 팔꿈치 각도."""
    s, e = math.radians(slope), math.radians(180 - elbow)
    shoulder, elbow_pt = (0.3, 0.5), (0.3, 0.6)
    wrist = (0.3 + 0.1 * math.sin(e), 0.6 + 0.1 * math.cos(e))
    hip = (0.3 + 0.25 * math.cos(s), 0.5 + 0.25 * math.sin(s))
    pts = {11: shoulder, 13: elbow_pt, 15: wrist, 23: hip}
    out = []
    for i in range(33):
        near = pts.get(i if i % 2 else i - 1, (0.5, 0.5))
        out.append(Landmark(index=i, x=near[0] / aspect, y=near[1], z=0.0, visibility=0.9 if i % 2 else far_side))
    return out


def _run(frames, *, aspect: float = 0.75):
    state, out = SessionState(1, 4, exercise_type="push_up"), []
    for t, lms in frames:
        out.append(get_rule("push_up").analyzer.process_frame(state, lms, timestamp_sec=t, image_aspect_ratio=aspect))
    return state.rep_count, out


def _reps(n: int, slope: float, *, step: float = 0.2, **kw):
    return [(i * step, _body(a, slope, **kw)) for i, a in enumerate(_ELBOWS * n)]


def _recordings():
    """실제 사람의 스쿼트·런지 관절 좌표."""
    for path in sorted(_FIXTURES.glob("*_0*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        yield path.name, rec
    for path in sorted(DATA.glob("*.json.gz")):
        yield path.name, json.loads(gzip.decompress(path.read_bytes()))


class PushUpTest(unittest.TestCase):
    def test_code_from_the_database_reaches_the_rule(self) -> None:
        self.assertEqual(resolve_exercise_type(4, "PUSH_UP"), "push_up")

    def test_counts_in_plank(self) -> None:
        for slope in (0, 15, 30):
            with self.subTest(slope=slope):
                self.assertEqual(_run(_reps(5, slope))[0], 5)

    def test_far_arm_hidden(self) -> None:
        self.assertEqual(_run(_reps(3, 15, far_side=0.1))[0], 3)

    def test_bending_arms_while_standing_does_not_count(self) -> None:
        count, out = _run(_reps(5, 90))
        self.assertEqual(count, 0)
        self.assertTrue(all(r[0] is not None for r in out), "선 자세를 «관절이 안 보임» 으로 알리면 안 된다")

    def test_standing_up_midway_drops_only_that_attempt(self) -> None:
        plank = [_body(a, 15) for a in _ELBOWS] + [_body(85, 15)] * 2
        frames = [(i * 0.2, b) for i, b in enumerate(plank + [_body(170, 90)] * 5 + [_body(170, 15)] * 5)]
        self.assertEqual(_run(frames)[0], 1)

    def test_hidden_hips_are_reported_as_low_visibility(self) -> None:
        lms = [replace(lm, visibility=0.1) if lm.index in (23, 24) else lm for lm in _body(170, 15)]
        self.assertEqual(_run([(0.0, lms)])[1], [(None,) * 5])

    def test_real_squats_and_lunges_are_not_push_ups(self) -> None:
        seen = 0
        for name, rec in _recordings():
            frames = [(f["t"], [Landmark(index=i, x=p[0], y=p[1], z=p[2], visibility=p[3]) for i, p in enumerate(f["lm"])])
                      for f in rec["frames"] if f["lm"]]
            seen += 1
            with self.subTest(recording=name):
                self.assertEqual(_run(frames, aspect=rec["aspect"])[0], 0)
        self.assertGreater(seen, 15)


if __name__ == "__main__":
    unittest.main()
