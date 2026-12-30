"""오류 주입 도구(landmark_noise.py)가 실제 판정과 어긋나지 않는지 본다 — 판정 코드를 고치면 여기서 먼저 드러난다."""
from __future__ import annotations

import unittest

import numpy as np

from tests import landmark_noise as ln
from tests import rep_accuracy as ra


class LandmarkNoiseTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cases = [c for c in ra.load_cases() if c.clip in ("normal_01", "side_01", "stock_07")]

    def test_fast_path_matches_api(self) -> None:
        n, wrong = ln.check(self.cases, "15")
        self.assertGreater(n, len(self.cases))
        self.assertEqual(wrong, [])

    def test_zero_size_leaves_landmarks_alone(self) -> None:
        clip = ln.load(self.cases[0], "원본")
        for fault in ln.FAULTS:
            same = ln.damaged(clip, "normal_01", fault, 0.0, 0)
            np.testing.assert_allclose(same.xy, clip.xy, err_msg=fault)
            np.testing.assert_array_equal(same.vis, clip.vis, err_msg=fault)
            np.testing.assert_allclose(same.t, clip.t, err_msg=fault)

    def test_damage_is_repeatable_and_differs_by_trial(self) -> None:
        clip = ln.load(self.cases[0], "원본")
        first, again, other = (ln.damaged(clip, "normal_01", "jitter", 0.05, t).xy for t in (0, 0, 1))
        np.testing.assert_array_equal(first, again)
        self.assertFalse(np.array_equal(first, other))

    def test_swap_exchanges_left_and_right(self) -> None:
        clip = ln.load(self.cases[0], "원본")
        swapped = ln.damaged(clip, "normal_01", "swap", 1.0, 0)
        np.testing.assert_array_equal(swapped.xy[:, 25], clip.xy[:, 26])
        np.testing.assert_array_equal(swapped.vis[:, 32], clip.vis[:, 31])


if __name__ == "__main__":
    unittest.main()
