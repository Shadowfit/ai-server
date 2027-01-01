"""포즈 관련 Pydantic 모델."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, Field


class PoseSkipReason(StrEnum):
    """프레임이 **판정에 못 들어간** 사유 (이슈 #267).

    `message` 는 사람이 읽는 자리다. 프로그램이 보는 축이 따로 없으면 계약을 아는 쪽만
    안전하다 — 실제로 #196 통주행과 `e1_walkthrough.py` 가 각각 한 번씩 걸렸다.

    ⚠️ **두 부류가 섞여 있다.** 아래 주석의 «정상/비정상» 구분이 이 enum 의 존재 이유다 —
    `RATE_LIMITED` 는 서버가 의도적으로 자른 것이라 세션이 건강해도 나오고, 나머지는
    무언가 잘못됐다는 신호다. 이걸 `success` 한 축으로만 보면 둘을 못 가른다.
    """

    # 정상 동작 — 서버가 의도적으로 자른다
    RATE_LIMITED = "RATE_LIMITED"          # 유입 속도 상한 초과 (#143 ㄱ-2)

    # 입력 문제 — 프레임은 왔는데 쓸 수가 없다
    NO_POSE = "NO_POSE"                    # 사람을 못 찾았다
    LOW_VISIBILITY = "LOW_VISIBILITY"      # 관절 신뢰도 미달로 각도를 못 낸다
    TARGET_CHANGED = "TARGET_CHANGED"      # 직전 프레임과 다른 사람(또는 거울 속 모습)으로 보인다 — 진행 중 시도 무효

    # 좌표 입력(`/pose/frames`, 온디바이스 설계 §3) 전용 — 앱이 준 촬영 시각·화면비가 규칙을 어겼다
    OUT_OF_ORDER = "OUT_OF_ORDER"          # 촬영 시각이 앞 프레임(직전 묶음 포함)보다 크지 않다
    TOO_DENSE = "TOO_DENSE"                # 앞 프레임과 20ms 미만 — 카메라가 낼 수 없는 간격
    ASPECT_CHANGED = "ASPECT_CHANGED"      # 세션 중 화면비가 바뀌었다(화면 회전은 세션 재시작)

    # 세션 문제 — 순서·상태가 틀렸다
    NO_LEASE = "NO_LEASE"                  # 옛 사진 경로의 «검출기 배정 없음». 서버는 더 안 낸다 — 앱 타입이 아직 이 값을 알아 남겨 둔다
    SESSION_NOT_FOUND = "SESSION_NOT_FOUND"
    UNSUPPORTED_EXERCISE = "UNSUPPORTED_EXERCISE"


# pydantic 모델이 아닌 이유: 좌표 경로에서 프레임마다 33개를 만든다. 값 검증은 만들기 전에 끝난다
# (앱 좌표는 DeviceFrame, 기준 좌표는 _parse_reference_poses) — 여기서 다시 하지 않는다.
@dataclass(slots=True)
class Landmark:
    """MediaPipe 관절 랜드마크."""

    index: int
    x: Annotated[float, Field(description="정규화된 x 좌표 (0~1)")]
    y: Annotated[float, Field(description="정규화된 y 좌표 (0~1)")]
    z: Annotated[float, Field(description="깊이 좌표")]
    visibility: Annotated[float, Field(description="감지 신뢰도 (0~1)")]


class LungeProgress(BaseModel):
    phase: Literal["calibrating", "ready", "descending", "returning"]
    lead_leg: Literal["left", "right"] | None = None
    left_reps: int = 0
    right_reps: int = 0
    # Restored totals have no side history in the current persistence contract.
    unassigned_reps: int = 0
    guidance: str
    score_available: bool = False


class SquatProgress(BaseModel):
    """스쿼트 카운터의 현재 단계 — 앱이 «지금 뭘 해야 하는지»를 화면에 보여주려고 싣는다.

    stage 는 SquatCounter.stage 그대로다: waiting_for_standing(똑바로 선 자세를 아직 못 봄) →
    ready(준비 완료, 스쿼트를 시작해도 됨) → descending → bottom. guidance 는 서버가 단계에
    맞춰 만든 안내 문장이다(2026-10-06).
    """

    stage: str
    guidance: str


# ── 좌표 입력 `POST /pose/frames` (2026-12-10, docs/decisions/on-device-landmarks-input-design.md §2) ──
#
# 폰이 MediaPipe 를 돌려 관절 좌표만 보낸다. 판정은 서버가 그대로 한다(ADR-0014 A안).
# 값 범위 검사는 «실수와 값싼 조작» 까지만 막는다 — 가짜 좌표를 막지는 못한다(설계 §7).

FRAMES_MAX_PER_REQUEST = 10
FRAMES_BODY_LIMIT_BYTES = 64 * 1024
_LANDMARK_COUNT = 33


class DeviceFrame(BaseModel):
    """폰이 찍은 프레임 하나. `lm` 이 None 이면 사람을 못 찾은 프레임이다 — 빼지 말고 보낸다(진행 중 시도 무효화)."""

    t_ms: int = Field(..., ge=0, description="촬영 시각(앱 단조 시계, ms). 기준점은 아무거나 — 서버가 세션 첫 프레임을 0 으로 옮긴다")
    lm: list[tuple[float, float, float, float]] | None = Field(
        None, min_length=_LANDMARK_COUNT, max_length=_LANDMARK_COUNT,
        description="33 × [x, y, z, visibility]. 카메라 원본 기준·위가 위인 이미지 좌표(전면 카메라 좌우 반전은 앱이 풀어서 보낸다)",
    )

    def model_post_init(self, __context) -> None:  # noqa: D401 — 값 범위 검사
        if self.lm is None:
            return
        for x, y, z, v in self.lm:
            # MediaPipe 는 화면 밖 관절을 0~1 밖으로 낸다 — 그래서 -0.5~1.5 까지 받는다.
            if not (-0.5 <= x <= 1.5 and -0.5 <= y <= 1.5):
                raise ValueError("x·y 는 -0.5~1.5 범위여야 합니다")
            if not (-10.0 <= z <= 10.0):
                raise ValueError("z 는 -10~10 범위여야 합니다")
            if not (0.0 <= v <= 1.0):
                raise ValueError("visibility 는 0~1 범위여야 합니다")

    def landmarks(self) -> list["Landmark"] | None:
        if self.lm is None:
            return None
        return [Landmark(i, x, y, z, v) for i, (x, y, z, v) in enumerate(self.lm)]


class PoseFramesRequest(BaseModel):
    session_id: int
    session_nonce: str | None = None
    source: Literal["device"] = "device"
    pose_model: Literal["blazepose_lite", "blazepose_full", "blazepose_heavy"]
    image_aspect_ratio: float = Field(..., gt=0.2, lt=5.0, description="좌표를 정규화한 프레임의 너비/높이(회전 반영 후)")
    frames: list[DeviceFrame] = Field(..., min_length=1, max_length=FRAMES_MAX_PER_REQUEST)


# 스쿼트 회차에서 찾는 자세 결함. Spring FeedbackType 과 앱 FEEDBACK_TYPE_LABEL 에 같은 이름이 있어야 한다.
SquatDefect = Literal["TRUNK_FOLD", "BACK_BENT", "HEEL_LIFT"]


class FrameSkip(BaseModel):
    t_ms: int
    reason: PoseSkipReason


class FrameEvent(BaseModel):
    """묶음 안에서 일어난 일 — **일어난 순서대로** 싣는다. 앱은 차례로 재생한다(소리·음성·진동)."""

    t_ms: int
    type: Literal["REP_COMPLETED", "REJECTED", "COACHING"]
    rep_count: int | None = None
    sync_rate: float | None = None
    reason: str | None = None
    message: str | None = None
    # REP_COMPLETED 전용(스쿼트) — 세긴 했지만 얕았다. 앱이 «조금 더 앉아보세요» 를 덧붙인다(#256)
    go_deeper: bool = False
    # REP_COMPLETED 전용(스쿼트) — 이 회차의 자세 결함. Spring 에 보내는 유형과 같은 판정이다(frame_common.finish_rep).
    # 앱이 횟수 뒤에 페르소나 문장을 덧붙인다
    feedback_type: SquatDefect | None = None


class PoseFramesResponse(BaseModel):
    """묶음 응답. 끝의 rep_count·squat·lunge 는 묶음 마지막 프레임 직후 상태(화면 표시용).

    세션 문제(SESSION_NOT_FOUND·UNSUPPORTED_EXERCISE)면 success=False 로 묶음 전체를 거절한다 — 모양은 `/pose` 의
    «세션 없음» 과 같다(#187·#605 열거 방지). landmarks·angles 는 돌려주지 않는다 — 폰이 이미 가졌다.
    """

    success: bool = True
    skip_reason: PoseSkipReason | None = None
    message: str | None = None
    accepted: int = 0
    skipped: list[FrameSkip] = Field(default_factory=list)
    events: list[FrameEvent] = Field(default_factory=list)
    rep_count: int | None = None
    rejected_count: int | None = None
    squat: SquatProgress | None = None
    lunge: LungeProgress | None = None
    sync_rate: float | None = None
