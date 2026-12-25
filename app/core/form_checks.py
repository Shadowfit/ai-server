"""스쿼트 한 회차의 자세 결함 — 45도·옆 촬영에서 보이는 것만 본다(무릎 모임은 정면이어야 보여서 없다).

기준값 두 개는 Claude 선택(사용자 미확정)이다. 근거와 한계는 docs/decisions/feedback-type-detector.md «2026-12-26».
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import median
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.grpc.session_state import PerRepFrame

# 상체가 앞으로 접힌 정도(수직에서 벗어난 각도의 최댓값). 상체만 숙인 4회는 75~89도, 나머지 영상은 62도 이하였다.
TRUNK_FOLD_TILT = 70.0
# 바닥에서 뒤꿈치가 올라간 높이 ÷ 정강이 길이. 영상으로 들린 것을 확인한 1회는 0.13~0.17, 나머지는 0.10 이하였다.
HEEL_LIFT_RATIO = 0.12
# 뒤꿈치·발끝이 이보다 흐리면 판정하지 않는다 — 횟수 판정(SquatThresholds.visibility)과 같은 값.
_FOOT_VISIBILITY = 0.55
# 가장 깊은 순간의 무릎각에서 이만큼까지를 «바닥» 으로 본다. 한 장이 튀어도 흔들리지 않게 여러 장의 중앙값을 쓰려는 폭이다.
_BOTTOM_BAND_DEG = 15.0
# (무릎, 발목, 뒤꿈치, 발끝) — 왼쪽, 오른쪽
_FEET = ((25, 27, 29, 31), (26, 28, 30, 32))


def is_trunk_folded(max_torso_tilt: float) -> bool:
    return max_torso_tilt >= TRUNK_FOLD_TILT


def heel_lift(frames: Sequence[PerRepFrame], aspect_ratio: float) -> float | None:
    """바닥에서 두 뒤꿈치가 함께 올라간 정도(정강이 길이 대비). 한 발이라도 흐리면 None.

    두 발 중 작은 쪽을 쓴다 — 바닥에 붙은 발도 한쪽만 0.19 까지 나온 영상이 있었다(stock_06).
    회차의 처음·끝 두 장씩(선 자세에 가깝다)을 «바닥에 붙은 발» 의 기준으로 삼는다.
    """
    seen = [(f, {lm.index: lm for lm in f.landmarks}) for f in frames if f.landmarks]
    if len(seen) < 5:
        return None
    bottom = min(f.smoothed_knee_angle for f, _ in seen) + _BOTTOM_BAND_DEG
    lifts = []
    for knee, ankle, heel, toe in _FEET:
        if any(i not in p for _, p in seen for i in (knee, ankle, heel, toe)):
            return None
        if median(min(p[heel].visibility, p[toe].visibility) for _, p in seen) < _FOOT_VISIBILITY:
            return None
        ends = seen[:2] + seen[-2:]
        shin = median(math.hypot((p[knee].x - p[ankle].x) * aspect_ratio, p[knee].y - p[ankle].y) for _, p in ends)
        if not shin > 1e-6:
            return None
        flat = median(p[toe].y - p[heel].y for _, p in ends)
        low = median(p[toe].y - p[heel].y for f, p in seen if f.smoothed_knee_angle < bottom)
        lifts.append((low - flat) / shin)
    return min(lifts)


def is_heel_lifted(frames: Sequence[PerRepFrame], aspect_ratio: float) -> bool:
    lift = heel_lift(frames, aspect_ratio)
    return lift is not None and lift >= HEEL_LIFT_RATIO
