"""실제 영상에서 뽑은 33관절 좌표 기록(`analysis_data/*.json`)을 실시간 분석기에 넣는 회귀 시험 (2026-12-10).

두 가지를 고정한다.
1. **대상 연속성 검사(§11)가 횟수를 바꾸지 않는다** — 검사를 켜고 끈 rep 수가 표본 속도 15·3·0.5fps 모두에서 같다.
   검사는 진행 중 시도만 무효화하므로 정상 세션의 완성 횟수를 깎으면 안 된다. 헬스장 바벨 영상은 걸어 나오기·재거치
   때문에 몸통이 크게 움직여 드물게 발동한다(2026-12-10 측정: 세션당 0~2회) — 발동 자체가 아니라 «횟수 불변» 을 본다.
2. **지금 분석기의 횟수** — 정답이 아니라 **현재 동작의 기록**이다(이 기록들은 영상 정답이 따로 없고, 일부는 카운터가 못 센다).
   온디바이스 좌표 경로(설계 §8 «사진 경로와 같은 판정»)와 판정 상수 변경이 이 값을 움직이면 여기서 드러난다.
   값이 바뀌는 것이 의도라면 아래 표를 고치고 커밋 메시지에 이유를 적는다.

화면비는 기록에 없어 세로 영상(9:16)으로 둔다.
"""
import json
import unittest
from functools import lru_cache
from pathlib import Path

from app.core.pose_filter import LiveTargetContinuity
from app.core.squat_analyzer import StreamingSquatAnalyzer
from app.grpc.session_state import SessionState
from app.models.pose import Landmark

_DATA = Path(__file__).resolve().parents[1] / "analysis_data"
_ASPECT = 9 / 16

# (기록, 표본 fps) → 지금 분석기의 rep 수. 2026-12-10 main 기준.
_EXPECTED_REPS = {
    ("kkw_front_squat_analysis.json", 15): 0,
    ("kkw_front_squat_analysis.json", 3): 0,
    ("kkw_front_squat_analysis.json", 0.5): 0,
    ("kkw_45-degree_frontview_squat_analysis.json", 15): 1,
    ("kkw_45-degree_frontview_squat_analysis.json", 3): 1,
    ("kkw_45-degree_frontview_squat_analysis.json", 0.5): 0,
    ("kkw_45-degree_backview_squat_analysis.json", 15): 0,
    ("kkw_45-degree_backview_squat_analysis.json", 3): 0,
    ("kkw_45-degree_backview_squat_analysis.json", 0.5): 0,
    # 15장 2 → 8, 3장 1 → 2 (2026-12-30, #1643): 246장 중 41장에서 두 다리가 흐려 회차가 버려졌다. 잠깐 놓친 것은 봐주면서 늘었다.
    # 사람이 센 정답은 없고, 무릎 각도는 약 9번 오르내린다.
    ("squat_analysis.json", 15): 8,
    ("squat_analysis.json", 3): 2,
    ("squat_analysis.json", 0.5): 0,
}


@lru_cache(maxsize=None)
def _frames(name: str) -> tuple[tuple[float, tuple[Landmark, ...]], ...]:
    data = json.loads((_DATA / name).read_text(encoding="utf-8"))
    return tuple(
        (f["timestamp"], tuple(Landmark(**lm) for lm in f["landmarks"]))
        for f in data["frames"] if f.get("landmarks")
    )


def _replay(name: str, fps: float, *, continuity: bool) -> tuple[int, int]:
    """`/pose` 의 순서(연속성 → 분석기)를 흉내 내 (rep 수, 연속성 발동 수)를 낸다."""
    state = SessionState(session_id=1, exercise_id=1)
    state.exercise_type = "squat"
    analyzer = StreamingSquatAnalyzer("squat")
    tracker = LiveTargetContinuity()
    step, last, triggered = 1 / fps, float("-inf"), 0
    for t, landmarks in _frames(name):
        if t - last < step - 1e-6:
            continue
        last = t
        lms = list(landmarks)
        if continuity and not tracker.check(lms, _ASPECT):
            triggered += 1
            if state.squat_counter is not None:
                state.squat_counter.invalidate()
            state.current_rep_frames.clear()
            continue
        analyzer.process_frame(state, lms, timestamp_sec=t, image_aspect_ratio=_ASPECT)
    return state.rep_count, triggered


class RecordedLandmarksRegressionTest(unittest.TestCase):
    def test_continuity_check_never_changes_rep_count(self) -> None:
        for (name, fps) in _EXPECTED_REPS:
            with self.subTest(record=name, fps=fps):
                without, _ = _replay(name, fps, continuity=False)
                with_check, _ = _replay(name, fps, continuity=True)
                self.assertEqual(with_check, without, "연속성 검사가 정상 세션의 완성 횟수를 깎았다")

    def test_home_recordings_never_trigger(self) -> None:
        """집에서 찍은 맨몸 스쿼트(kkw_*) — 한 사람만 나오고 제자리라 한 번도 발동하면 안 된다."""
        for (name, fps) in _EXPECTED_REPS:
            if not name.startswith("kkw_"):
                continue
            with self.subTest(record=name, fps=fps):
                _, triggered = _replay(name, fps, continuity=True)
                self.assertEqual(triggered, 0)

    def test_current_rep_counts_are_pinned(self) -> None:
        for (name, fps), expected in _EXPECTED_REPS.items():
            with self.subTest(record=name, fps=fps):
                reps, _ = _replay(name, fps, continuity=True)
                self.assertEqual(reps, expected, "분석기 횟수가 바뀌었다 — 의도라면 표를 고치고 이유를 남긴다")


if __name__ == "__main__":
    unittest.main()
