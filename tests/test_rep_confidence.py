"""믿을 수 있는 정도 측정(tests/rep_confidence.py)의 계산이 맞는지."""
import numpy as np
import pytest

from tests import landmark_noise as noise
from tests import rep_confidence as rc


def _clip(visibility: float = 1.0, shoulder_width: float = 0.1) -> noise.Clip:
    xy = np.zeros((5, 33, 2))
    xy[:, 11] = [0.5 - shoulder_width / 2, 0.2]
    xy[:, 12] = [0.5 + shoulder_width / 2, 0.2]
    xy[:, [23, 24]] = [0.5, 0.6]
    return noise.Clip(np.arange(5) / 15, xy, np.full((5, 33), visibility), np.ones(5, dtype=bool), 1.0)


def test_auc_ends_and_middle():
    assert rc.auc([3, 4], [1, 2]) == 1
    assert rc.auc([1, 2], [3, 4]) == 0
    assert rc.auc([1, 1], [1]) == 0.5


def test_interval_contains_estimate():
    values, right = [1.0, 2, 3, 4, 2.5, 0.5], [True, True, True, True, False, False]
    low, high = rc.auc_interval(values, right)
    assert low <= rc.auc([1, 2, 3, 4], [2.5, 0.5]) <= high


def test_coverage_defers_lowest_first():
    rows = rc.coverage([0.1, 0.5, 0.9], [False, True, True])
    assert [r["deferred"] for r in rows] == pytest.approx([0, 1 / 3, 2 / 3])
    assert [r["accuracy"] for r in rows] == pytest.approx([2 / 3, 1, 1])


def test_used_follows_better_leg():
    clip = _clip()
    clip.vis[:, 27] = 0.1  # 한쪽 발목만 흐리면 카운터는 다른 다리로 센다
    assert rc.SIGNALS["used"][1](clip) == 1
    clip.vis[:2, 28] = 0.1
    assert rc.SIGNALS["used"][1](clip) == pytest.approx(0.6)


def test_missing_person_counts_as_unusable():
    clip = _clip()
    clip.found[:1] = False
    assert rc.SIGNALS["used"][1](clip) == pytest.approx(0.8)


def test_side_view_scores_higher_than_front():
    side_on = rc.SIGNALS["side_on"][1]
    assert side_on(_clip(shoulder_width=0.02)) > side_on(_clip(shoulder_width=0.3))
