"""스쿼트 판정이 입력 fps 와 무관하게 같은 동작을 같은 횟수로 세는가 (이슈 #143).

#143 의 결함: rep 판정 상수가 «프레임 개수» 로 시간을 인코딩해서 **10fps 에서 바닥 체류 0.5초짜리 정상 스쿼트가 rep 0
으로 사라졌다.** 그때는 사진 경로에 도착 간격 상한(`accept_frame`, 0.3초)을 걸어 막았고, 이후 판정 상수가 초 단위로
바뀌었다. 2026-12-20 사진 경로와 그 상한을 걷어내면서 이 파일은 «상한 없이도 fps 와 무관하게 센다» 만 남겼다 —
좌표 경로는 초당 ~15장을 보내므로 이 성질이 곧 판정의 전제다.

⚠️ 궤적은 **합성**이다 (하강 1.2s 선형 · 상승 1.2s 선형). 실제 스쿼트 각도 로그로 재확인한 것이 아니다.
"""
import unittest

from app.core.squat_analyzer import StreamingSquatAnalyzer
from app.grpc.session_state import PerRepFrame, SessionState

from tests.test_squat_analyzer import _frame

# #143 코멘트가 쓴 «시간으로 정의한 스쿼트 1회». fps 는 이 궤적을 샘플링하는 간격일 뿐이고,
# 사람의 동작 자체는 fps 와 무관하게 같다 — 그게 이 재현의 핵심이다.
_STAND_LEAD_SEC = 1.0
_DESCENT_SEC = 1.2
_ASCENT_SEC = 1.2
_STAND_TAIL_SEC = 1.5

_STANDING_ANGLE = 170.0
_BOTTOM_ANGLE = 85.0


def _knee_angle_at(t: float, hold_sec: float) -> float:
    """서있기 → 하강 → 바닥 체류 → 상승 → 서있기 궤적의 시각 t 에서의 무릎각."""
    descent_start = _STAND_LEAD_SEC
    hold_start = descent_start + _DESCENT_SEC
    ascent_start = hold_start + hold_sec
    ascent_end = ascent_start + _ASCENT_SEC

    if t < descent_start:
        return _STANDING_ANGLE
    if t < hold_start:
        ratio = (t - descent_start) / _DESCENT_SEC
        return _STANDING_ANGLE + (_BOTTOM_ANGLE - _STANDING_ANGLE) * ratio
    if t < ascent_start:
        return _BOTTOM_ANGLE
    if t < ascent_end:
        ratio = (t - ascent_start) / _ASCENT_SEC
        return _BOTTOM_ANGLE + (_STANDING_ANGLE - _BOTTOM_ANGLE) * ratio
    return _STANDING_ANGLE


def _total_sec(hold_sec: float) -> float:
    return _STAND_LEAD_SEC + _DESCENT_SEC + hold_sec + _ASCENT_SEC + _STAND_TAIL_SEC


def _count_reps(fps: float, hold_sec: float) -> int:
    """궤적을 fps 로 샘플링해 흘려보내고 집계된 rep 수를 돌려준다."""
    state = SessionState(session_id=1, exercise_id=1)
    analyzer = StreamingSquatAnalyzer("squat")
    reps = 0

    sample_count = int(_total_sec(hold_sec) * fps) + 1
    for k in range(sample_count):
        now = k / fps
        angles, _, rep_event, _, _ = analyzer.process_frame(
            state, _frame(_knee_angle_at(now, hold_sec)), timestamp_sec=now
        )
        if angles is not None:
            state.current_rep_frames.append(
                PerRepFrame(timestamp_sec=now, joint_coordinates="{}", angles=angles)
            )
        if rep_event is not None:
            reps += 1
            state.current_rep_frames.clear()

    return reps


class FpsIndependenceTests(unittest.TestCase):
    # #143 코멘트의 표 그대로 — 기대값은 전부 1 이고, 프레임 개수 판정 시절에는 10·30fps 에서 0 이었다.
    FPS_CASES = (3.0, 10.0, 15.0, 30.0)
    HOLD_CASES = (0.5, 1.0, 1.5, 2.0, 3.0)

    def test_counts_one_rep_at_every_fps(self) -> None:
        """초 단위 상태 판정은 프레임 수와 무관하게 같은 동작을 센다."""
        for fps in self.FPS_CASES:
            for hold in self.HOLD_CASES:
                with self.subTest(fps=fps, hold_sec=hold):
                    self.assertEqual(_count_reps(fps, hold), 1)

    def test_sitting_rest_is_still_rejected(self) -> None:
        """«앉아서 쉬는 것» 은 fps 와 무관하게 rep 이 아니다 (#93 가 지키던 판별)."""
        for fps in self.FPS_CASES:
            with self.subTest(fps=fps):
                self.assertEqual(_count_reps(fps, 30.0), 0)


if __name__ == "__main__":
    unittest.main()
