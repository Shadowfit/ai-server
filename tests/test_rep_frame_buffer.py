"""rep 버퍼가 장수가 아니라 시간(REP_BUFFER_WINDOW_SEC)으로 잘리는지 (2026-12-10).

예전 상한은 60장이었다 — 3.33fps 에서는 18초지만 온디바이스 좌표(초당 ~15장)면 4초라, 느린 rep 의 하강
구간이 잘린다(docs/decisions/on-device-landmarks-input-design.md §4).
"""
import unittest

from app.grpc.session_state import (
    REP_BUFFER_MAX_FRAMES,
    REP_BUFFER_WINDOW_SEC,
    PerRepFrame,
    RepFrameBuffer,
    SessionState,
)


def _frame(t: float) -> PerRepFrame:
    return PerRepFrame(timestamp_sec=t, joint_coordinates="[]", angles=[170.0] * 4)


class RepFrameBufferTest(unittest.TestCase):
    def test_fast_input_keeps_window_not_sixty_frames(self) -> None:
        """15fps 로 20초를 넣으면 마지막 18초가 남는다 — 예전 60장 상한이면 4초만 남았다."""
        buf = RepFrameBuffer()
        for i in range(15 * 20 + 1):
            buf.append(_frame(i / 15))
        span = buf[-1].timestamp_sec - buf[0].timestamp_sec
        self.assertLessEqual(span, REP_BUFFER_WINDOW_SEC)
        self.assertGreater(span, REP_BUFFER_WINDOW_SEC - 0.1)
        self.assertGreater(len(buf), 60)

    def test_photo_path_rate_behaves_like_old_sixty(self) -> None:
        """지금 사진 경로의 유입 상한(3.33fps)에서는 예전과 같은 60장 남짓이다 — 동작을 바꾸지 않는다."""
        buf = RepFrameBuffer()
        for i in range(200):
            buf.append(_frame(i * 0.3))
        self.assertIn(len(buf), (60, 61))

    def test_frame_cap_when_timestamps_do_not_advance(self) -> None:
        """시각이 안 늘면(비정상 입력) 시간 상한이 안 걸린다 — 장수 안전판이 막는다."""
        buf = RepFrameBuffer()
        for _ in range(REP_BUFFER_MAX_FRAMES + 100):
            buf.append(_frame(5.0))
        self.assertEqual(len(buf), REP_BUFFER_MAX_FRAMES)

    def test_session_state_uses_the_buffer(self) -> None:
        state = SessionState(session_id=1, exercise_id=1)
        self.assertIsInstance(state.current_rep_frames, RepFrameBuffer)
        state.current_rep_frames.append(_frame(0.0))
        state.current_rep_frames.clear()
        self.assertEqual(len(state.current_rep_frames), 0)


if __name__ == "__main__":
    unittest.main()
