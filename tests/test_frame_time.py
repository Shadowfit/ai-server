"""frame_time.py 의 판정과, 지금 코드로 측정이 실제로 도는지."""
import unittest
from unittest import mock

from tests import frame_time as ft
from tests import rep_accuracy as ra


def _pairs(ratio: float, noise: float = 0.0) -> list[tuple[float, float]]:
    return [(1.0, ratio + (noise if i % 5 == 0 else 0.0)) for i in range(15)]


class FrameTimeTest(unittest.TestCase):
    def test_warns_only_the_exercise_over_limit(self) -> None:
        text, slow = ft.report(1000, {"squat": _pairs(1.5), "lunge": _pairs(1.1)})
        self.assertEqual(len(slow), 1)
        self.assertIn("스쿼트", slow[0])
        self.assertIn("**1.50배**", text)

    def test_a_few_spikes_do_not_warn(self) -> None:
        self.assertEqual(ft.report(1000, {"squat": _pairs(1.0, noise=5.0)})[1], [])

    def test_order_alternates_so_slowing_runner_is_fair(self) -> None:
        """부를 때마다 느려지는 러너에서도 같은 코드의 비율은 1 이어야 한다."""
        calls = iter(range(1000))

        class Fake:
            def __init__(self, root) -> None:
                pass

            def ready(self) -> int:
                return 10

            def run(self, exercise: str) -> float:
                return 100.0 + next(calls)

            def close(self) -> None:
                pass

        with mock.patch.object(ft, "_Version", Fake):
            _, pairs = ft.measure(None, None, 16)
        self.assertAlmostEqual(ft.ratio(pairs["squat"]), 1.0, places=2)

    def test_measured_path_really_scores(self) -> None:
        """측정이 빈 길을 재고 있지 않은가 — 기준 궤적이 있으면 싱크로율 계산까지 불려야 한다."""
        case = next(c for c in ra.load_cases() if ra.rates(c) != ("원본",) and c.truth > 0)
        reference = ra.reference_from(case)
        self.assertGreater(len(reference), 20)
        from app.core import squat_analyzer
        with mock.patch.object(squat_analyzer, "compute_sync_rate", wraps=squat_analyzer.compute_sync_rate) as scored:
            reps = ra.count_reps(case, "15", "squat", reference)
        self.assertGreater(reps, 0)
        self.assertGreaterEqual(scored.call_count, reps)


if __name__ == "__main__":
    unittest.main()
