"""Post-processing filters for MediaPipe pose landmarks."""

from __future__ import annotations

from dataclasses import dataclass

from app.models.pose import Landmark
from app.utils.constants import LANDMARK


SQUAT_TRACKED_POINTS = (
    "LEFT_SHOULDER",
    "RIGHT_SHOULDER",
    "LEFT_HIP",
    "RIGHT_HIP",
    "LEFT_KNEE",
    "RIGHT_KNEE",
    "LEFT_ANKLE",
    "RIGHT_ANKLE",
)


@dataclass(frozen=True)
class NormalizedRoi:
    """Normalized region of interest used to keep the tracked person centered."""

    min_x: float
    min_y: float
    max_x: float
    max_y: float

    def contains(self, x: float, y: float) -> bool:
        return self.min_x <= x <= self.max_x and self.min_y <= y <= self.max_y


DEFAULT_SQUAT_ROI = NormalizedRoi(min_x=0.38, min_y=0.4, max_x=0.78, max_y=0.76)


@dataclass(frozen=True)
class PoseBounds:
    """Normalized body bounds for the landmarks used by the squat analyzer."""

    center_x: float
    center_y: float
    width: float
    height: float
    average_visibility: float

    @property
    def aspect_ratio(self) -> float:
        return self.width / (self.height + 1e-8)


def get_squat_pose_bounds(landmarks: list[Landmark]) -> PoseBounds:
    """Return bounds for core lower-body squat landmarks."""
    tracked = [landmarks[LANDMARK[name]] for name in SQUAT_TRACKED_POINTS]
    xs = [landmark.x for landmark in tracked]
    ys = [landmark.y for landmark in tracked]
    visibility = [landmark.visibility for landmark in tracked]
    return PoseBounds(
        center_x=sum(xs) / len(xs),
        center_y=sum(ys) / len(ys),
        width=max(xs) - min(xs),
        height=max(ys) - min(ys),
        average_visibility=sum(visibility) / len(visibility),
    )


def is_plausible_squat_pose(
    landmarks: list[Landmark],
    *,
    min_visibility: float = 0.65,
    min_height: float = 0.2,
    min_width: float = 0.1,
    max_width: float = 0.34,
    max_aspect_ratio: float = 0.9,
    roi: NormalizedRoi | None = DEFAULT_SQUAT_ROI,
) -> bool:
    """Reject common rack/equipment false positives before squat analysis."""
    bounds = get_squat_pose_bounds(landmarks)
    if bounds.average_visibility < min_visibility:
        return False
    if bounds.height < min_height or bounds.width < min_width:
        return False
    if bounds.width > max_width:
        return False
    if bounds.aspect_ratio > max_aspect_ratio:
        return False
    if roi and not roi.contains(bounds.center_x, bounds.center_y):
        return False
    return True


class PoseTargetTracker:
    """Keep pose analysis locked on one plausible person across video frames."""

    def __init__(
        self,
        max_center_jump: float = 0.28,
        roi: NormalizedRoi | None = DEFAULT_SQUAT_ROI,
        *,
        min_width: float = 0.1,
        max_width: float = 0.34,
        max_aspect_ratio: float = 0.9,
    ) -> None:
        self.max_center_jump = max_center_jump
        self.roi = roi
        self.min_width = min_width
        self.max_width = max_width
        self.max_aspect_ratio = max_aspect_ratio
        self._last_center: tuple[float, float] | None = None

    def filter(self, landmarks: list[Landmark] | None) -> list[Landmark] | None:
        """Return landmarks only when they look like the tracked squat subject."""
        if landmarks is None or not is_plausible_squat_pose(
            landmarks,
            min_width=self.min_width,
            max_width=self.max_width,
            max_aspect_ratio=self.max_aspect_ratio,
            roi=self.roi,
        ):
            return None

        bounds = get_squat_pose_bounds(landmarks)
        center = (bounds.center_x, bounds.center_y)
        if self._last_center is not None:
            dx = center[0] - self._last_center[0]
            dy = center[1] - self._last_center[1]
            distance = (dx * dx + dy * dy) ** 0.5
            if distance > self.max_center_jump:
                return None

        self._last_center = center
        return landmarks


# 관리자 기준 영상 전용 판별 완화값 (2026-10-21).
#
# 위 기본값은 «헬스장 랙·기구를 사람으로 잘못 잡는» 오검출을 막으려고 사용자 영상 기준으로 좁게 잡혀
# 있다(ROI 가 화면 가운데 · 하체 폭 0.1~0.34 · 폭/높이 ≤0.9). 관리자가 고른 기준 영상은 사정이 다르다:
#   - 가까이·세로로 찍으면 바닥 자세에서 하체 폭이 0.34·비율이 0.9 를 넘는다 → 상한을 0.6·1.3 으로.
#   - 측면에서 찍으면 선 자세의 하체 폭이 0.02 안팎이다(3D 마네킹 측면 영상 실측) → 하한 0.1 에 걸려
#     «선 자세» 를 한 장도 못 봐 반복 0회가 된다. 그래서 폭 하한을 없앤다(높이 하한 0.2 는 유지).
#   - ROI 는 걸지 않는다 — 사람이 화면 어디에 있든 영상 전체가 그 사람이다.
# 가시성 하한(0.65)은 그대로 둔다 — 관절이 안 보이는 프레임이 정답지에 섞이면 안 된다.
REFERENCE_MIN_WIDTH = 0.0
REFERENCE_MAX_WIDTH = 0.6
REFERENCE_MAX_ASPECT_RATIO = 1.3


def reference_pose_tracker() -> PoseTargetTracker:
    """관리자 기준 영상 추출용 트래커 — ROI 없음 · 폭/비율 완화 · 가시성 검사 유지."""
    return PoseTargetTracker(
        roi=None,
        min_width=REFERENCE_MIN_WIDTH,
        max_width=REFERENCE_MAX_WIDTH,
        max_aspect_ratio=REFERENCE_MAX_ASPECT_RATIO,
    )


# ── 실시간 세션의 대상 연속성 (2026-12-10) ─────────────────────────────────────
#
# 서버 MediaPipe(구버전 solutions API)는 한 사람만 낸다. 추적을 놓치면(가려짐·화면 밖) 다음 검출이
# **다른 사람이나 거울 속 모습**으로 넘어갈 수 있는데, 지금 실시간 `/pose` 에는 그걸 알아채는 장치가
# 없었다 — 위 PoseTargetTracker 는 관리자 영상 업로드 경로에만 쓰인다
# (docs/decisions/on-device-landmarks-input-design.md §11).
#
# 그래서 «직전 판정 프레임과 비교해 몸이 순간이동했나» 를 본다. 두 신호:
#   ① 몸통 중심(어깨·골반 네 점 평균)의 **가로** 이동 — 스쿼트·런지는 제자리 운동이라 몸통이 크게
#      옆으로 가지 않는다. 세로는 안 본다(앉으면 내려간다).
#   ② 몸통 길이(어깨 중점↔골반 중점, 화면비 보정) 비 — 카메라와 거리가 다른 사람이면 크기가 다르다.
#
# 기준값과 근거 (2026-12-10, `analysis_data/*.json` 실제 영상 좌표 기록으로 측정):
#    (시험이 읽지 않는 14개는 #1569 에서 지웠다. 아래 헬스장 수치의 근거에 그 파일들이 들어 있다 — 2026-12-31 에
#    커밋 c81b26ab 에서 꺼내 18개를 다시 재 확인했다. 필터를 거치지 않은 기록 2개는 길이 비가 2.95·3.11 까지 나온다.)
#    - 정상 세션의 프레임 간 몸통 가로 이동 최대 — 집 맨몸 스쿼트(kkw_*) 0.02~0.04, 헬스장 바벨(걸어 나오기·재거치 포함)
#      3fps 0.20~0.25 · 0.5fps 0.26~0.38.
#    - 몸통 길이 비 최대 — 집 1.05~1.97(45도 정면, 0.5fps), 헬스장 필터 기록 1.3~1.5.
#    그래서 가로 0.35 · 길이 비 2.0 은 집 운동에는 넉넉하고, 헬스장 영상은 간격이 2초로 벌어지면 가끔 걸린다.
#    걸려도 진행 중 시도만 무효화되므로 완성 횟수는 안 바뀐다 — 기록 5개 × 15·3·0.5fps 에서 rep 수 불변을 확인했고
#    그중 저장소에 남은 4개를 `tests/test_recorded_landmarks_regression.py` 가 고정한다. 정상 rep 을 버리는 쪽(오탐)이 다른 사람을 세는 쪽보다
#    사용자에게 바로 보이는 실패라 넉넉한 쪽을 골랐다. 거울·두 사람이 실제로 찍힌 기록은 아직 없다.
#
# 판정은 «잘못 세느니 안 센다»: 튀면 그 프레임을 버리고 진행 중 시도를 무효화한 뒤, **새 위치를 기준으로
# 다시 잡는다.** 기준을 옛 위치에 묶어 두면 사용자가 자리를 옮겼을 때 세션이 끝까지 멈춘다. 두 사람이
# 번갈아 잡히면 매 프레임이 튀어 아무것도 안 세는데, 그게 의도다.
#
# 비슷한 체격의 사람이 같은 자리로 들어오면 구분할 단서가 없다 — 이 검사의 한계다.

LIVE_MAX_TORSO_SHIFT_X = 0.35
LIVE_MAX_TORSO_SCALE_RATIO = 2.0
_TORSO_POINTS = ("LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_HIP", "RIGHT_HIP")
_TORSO_MIN_VISIBILITY = 0.5


@dataclass(frozen=True)
class TorsoSnapshot:
    center_x: float
    length: float


def torso_snapshot(landmarks: list[Landmark], aspect_ratio: float) -> TorsoSnapshot | None:
    """어깨·골반 네 점이 다 보이면 몸통 중심 x 와 길이를, 아니면 None (판단을 미룬다)."""
    indices = [LANDMARK[name] for name in _TORSO_POINTS]
    if len(landmarks) <= max(indices):
        return None
    points = [landmarks[i] for i in indices]
    if any(p.visibility < _TORSO_MIN_VISIBILITY for p in points):
        return None
    ls, rs, lh, rh = points
    shoulder = ((ls.x + rs.x) / 2, (ls.y + rs.y) / 2)
    hip = ((lh.x + rh.x) / 2, (lh.y + rh.y) / 2)
    # 정규화 좌표는 가로·세로 단위가 다르다 — 가로에 화면비를 곱해 같은 단위로 맞춘다.
    dx = (shoulder[0] - hip[0]) * aspect_ratio
    dy = shoulder[1] - hip[1]
    length = (dx * dx + dy * dy) ** 0.5
    if length <= 1e-6:
        return None
    return TorsoSnapshot(center_x=(shoulder[0] + hip[0]) / 2, length=length)


class LiveTargetContinuity:
    """실시간 세션 하나의 «같은 사람인가» 판단. 세션 락 안에서만 부른다."""

    def __init__(self, max_shift_x: float = LIVE_MAX_TORSO_SHIFT_X,
                 max_scale_ratio: float = LIVE_MAX_TORSO_SCALE_RATIO) -> None:
        self.max_shift_x = max_shift_x
        self.max_scale_ratio = max_scale_ratio
        self._last: TorsoSnapshot | None = None

    def check(self, landmarks: list[Landmark], aspect_ratio: float) -> bool:
        """같은 사람으로 볼 수 있으면 True. 튀었으면 새 위치로 기준을 옮기고 False."""
        snap = torso_snapshot(landmarks, aspect_ratio)
        if snap is None:
            return True  # 몸통이 안 보이면 판단하지 않는다 — 가시성 갈래가 따로 처리한다
        last, self._last = self._last, snap
        if last is None:
            return True
        if abs(snap.center_x - last.center_x) > self.max_shift_x:
            return False
        ratio = snap.length / last.length
        return 1 / self.max_scale_ratio <= ratio <= self.max_scale_ratio

    def reset(self) -> None:
        """사람을 놓쳤을 때(NO_POSE) — 다음 검출을 새 기준으로 받는다."""
        self._last = None
