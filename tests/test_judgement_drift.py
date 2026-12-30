"""판정 이상을 알리는 규칙 (#1429). 같은 예를 백엔드 `JudgementDriftMonitorTest` 도 본다 — 한쪽만 고치면 그쪽이 실패한다."""
import json
import unittest
from pathlib import Path

import numpy as np

from tests import judgement_drift as jd

CASES = Path(__file__).parent / "fixtures" / "judgement_drift_cases.json"


class JudgementDriftTest(unittest.TestCase):
    def test_shared_examples(self) -> None:
        cases = json.loads(CASES.read_text(encoding="utf-8"))
        self.assertEqual({c["signal"] for c in cases}, set(jd.SIGNALS), "신호마다 예가 있어야 한다")
        for c in cases:
            with self.subTest(c["why"]):
                recent, base = (np.repeat([float(v) for v, _ in c[k]], [n for _, n in c[k]]) for k in ("recent", "base"))
                self.assertEqual(jd.drifted(recent, base, c["signal"]), c["drifted"])

    def test_signals_of_a_session(self) -> None:
        self.assertEqual(jd.signals(3, 1, 200, 150, 80.0), [0.0, 0.25, 0.25, 3.0, 80.0])
        self.assertEqual(jd.signals(0, 0, 0, 0, 0.0), [1.0, None, None, 0.0, None], "시도가 없으면 점수도 없다")

    def test_one_busy_member_counts_once(self) -> None:
        member = np.array([0] * 50 + [1])
        self.assertEqual(jd._member_means(np.array([1.0] * 50 + [0.0]), member, 2).tolist(), [1.0, 0.0])


if __name__ == "__main__":
    unittest.main()
