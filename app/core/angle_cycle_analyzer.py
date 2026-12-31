"""관절 각도 하나가 굽었다 펴지면 1회 — 규칙(값)만으로 도는 공통 횟수 분석기.

스쿼트·런지처럼 종목 고유의 자세 판별이 필요 없는 종목을 코드 없이 더하려고 만들었다. 새 종목은
analyzer_registry.RULES 에 AngleCycle 값 한 벌을 넣으면 된다. 점수는 내지 않는다(횟수만).

⚠️ 값은 실촬영으로 확인하고 넣을 것 — 스쿼트·런지 문턱도 실촬영에서 여러 번 뒤집혔다(lunge_analyzer.py 머리말).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from app.core.lunge_analyzer import _angle
from app.models.pose import Landmark
from app.utils.constants import LANDMARK


@dataclass(frozen=True)
class AngleCycle:
    """한 종목의 횟수 규칙. 각도는 도(°), 시간은 초."""

    # (끝, 꼭짓점, 끝) — 좌우 한 쌍. 옆에서 찍으면 한쪽이 가려지므로 잘 보이는 쪽만 평균한다.
    joints: tuple[tuple[str, str, str], ...]
    flexed_angle: float    # 이 이하로 굽히면 «굽힘»
    extended_angle: float  # 굽힌 뒤 이 이상 펴지면 1회
    # 아래 기본값은 LungeThresholds 와 같다.
    visibility: float = 0.6
    confirm_sec: float = 0.12
    min_rep_sec: float = 0.6
    max_gap_sec: float = 1.2
    smoothing_sec: float = 0.06
    # 어깨→골반 선이 바닥과 이루는 각이 이 이하일 때만 센다(푸시업처럼 엎드려 하는 종목). None 이면 안 본다.
    max_torso_slope: float | None = None

    def __post_init__(self) -> None:
        if not self.joints or not 0 < self.flexed_angle < self.extended_angle < 180:
            raise ValueError("관절이 있어야 하고 0 < flexed_angle < extended_angle < 180 이어야 한다")
        if self.max_torso_slope is not None and not 0 < self.max_torso_slope < 90:
            raise ValueError("max_torso_slope 는 0 과 90 사이여야 한다")


@dataclass
class AngleCycleState:
    angle: float | None = None
    flexed: bool = False
    since: float | None = None       # 지금 찾는 쪽 문턱을 넘은 시각
    started_at: float | None = None  # 굽힘이 시작된 시각
    last_time: float | None = None

    def invalidate(self) -> None:
        """진행 중 시도만 버린다 — 센 횟수는 세션이 갖고 있다."""
        self.angle = self.since = self.started_at = None
        self.flexed = False


@dataclass(frozen=True)
class CountOnlyRepEvent:
    rep_number: int
    # protobuf 가 숫자를 요구한다. 점수 없는 종목은 Spring 이 «측정 안 함» 으로 다룬다(exercises.repetition_only).
    sync_rate: float = 0.0
    feedback_message: str = ""


class StreamingAngleCycleAnalyzer:
    """상태는 세션(state.cycle_state)에만 둔다 — 인스턴스는 모든 세션이 같이 쓴다."""

    def __init__(self, rule: AngleCycle) -> None:
        self.rule = rule

    def process_frame(self, state, landmarks: list[Landmark], *,
                      timestamp_sec: float, image_aspect_ratio: float = 1.0):
        """다른 분석기와 같은 다섯 자리를 돌려준다. 둘째(무릎각)·넷째(몸통)·다섯째(보폭)는 이 분석기에 없어 None."""
        rule, now = self.rule, timestamp_sec
        if state.cycle_state is None:
            state.cycle_state = AngleCycleState()
        s = state.cycle_state
        if not math.isfinite(now) or (s.last_time is not None and now <= s.last_time):
            return None, None, None, None, None
        dt = now - s.last_time if s.last_time is not None else 0.0
        s.last_time = now
        if dt > rule.max_gap_sec:
            s.invalidate()
            state.current_rep_frames.clear()

        measured = self._measure(landmarks, image_aspect_ratio)
        if measured is None:
            s.invalidate()
            state.current_rep_frames.clear()
            return None, None, None, None, None
        angles, raw = measured
        if rule.max_torso_slope is not None:
            slope = self._torso_slope(landmarks, image_aspect_ratio)
            if slope is None or slope > rule.max_torso_slope:
                s.invalidate()
                state.current_rep_frames.clear()
                # 자세가 다른 것은 «안 보임» 이 아니다 — 각도를 돌려줘 LOW_VISIBILITY 로 새지 않게 한다.
                return (None if slope is None else angles), None, None, None, None
        s.angle = raw if s.angle is None else s.angle + (1.0 - math.exp(-dt / rule.smoothing_sec)) * (raw - s.angle)

        reached = s.angle >= rule.extended_angle if s.flexed else s.angle <= rule.flexed_angle
        if not reached:
            s.since = None
            return angles, None, None, None, None
        if s.since is None:
            s.since = now
        # 표본 간격이 확인 시간보다 길면 표본 하나로 인정한다(lunge_analyzer 와 같은 저프레임 보정).
        if now - s.since < rule.confirm_sec and dt < rule.confirm_sec:
            return angles, None, None, None, None

        if not s.flexed:
            s.flexed, s.started_at, s.since = True, s.since, None
            return angles, None, None, None, None
        event = None
        if now - s.started_at >= rule.min_rep_sec:
            state.rep_count += 1
            event = CountOnlyRepEvent(state.rep_count)
        s.flexed, s.started_at, s.since = False, None, None
        return angles, None, event, None, None

    def _measure(self, landmarks: list[Landmark], aspect: float) -> tuple[list[float], float] | None:
        """보이는 쪽 각도들과 그 평균. 어느 쪽도 제대로 안 보이면 None."""
        if not math.isfinite(aspect) or aspect <= 0:
            return None
        by_index = {lm.index: lm for lm in landmarks}
        angles = []
        for names in self.rule.joints:
            points = [by_index.get(LANDMARK[n]) for n in names]
            if any(p is None or not math.isfinite(p.x) or not math.isfinite(p.y)
                   or not p.visibility >= self.rule.visibility for p in points):
                continue
            try:
                angles.append(_angle(*((p.x * aspect, p.y) for p in points)))  # type: ignore[union-attr]
            except ValueError:
                continue
        return (angles, sum(angles) / len(angles)) if angles else None

    def _torso_slope(self, landmarks: list[Landmark], aspect: float) -> float | None:
        """어깨→골반 선이 바닥과 이루는 각(0 = 누움, 90 = 섬). 보이는 쪽의 평균, 어느 쪽도 안 보이면 None."""
        by_index = {lm.index: lm for lm in landmarks}
        slopes = []
        for side in ("LEFT", "RIGHT"):
            shoulder, hip = by_index.get(LANDMARK[f"{side}_SHOULDER"]), by_index.get(LANDMARK[f"{side}_HIP"])
            if shoulder is None or hip is None or not min(shoulder.visibility, hip.visibility) >= self.rule.visibility:
                continue
            dx, dy = abs(shoulder.x - hip.x) * aspect, abs(shoulder.y - hip.y)
            if math.isfinite(dx) and math.isfinite(dy) and (dx or dy):
                slopes.append(math.degrees(math.atan2(dy, dx)))
        return sum(slopes) / len(slopes) if slopes else None
