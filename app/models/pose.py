"""포즈 관련 Pydantic 모델."""

from enum import StrEnum
from typing import Literal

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
    NO_LEASE = "NO_LEASE"                  # 검출기 배정 없음 (StartAnalysis 미호출 또는 풀 상한)
    SESSION_NOT_FOUND = "SESSION_NOT_FOUND"
    UNSUPPORTED_EXERCISE = "UNSUPPORTED_EXERCISE"

    # 측정 전용 — 서버가 «일부러 아무 일도 안 한» 팔이다 (`POSE_NULL_HANDLER`).
    # 🔴 위 셋과 부류가 다르다. 세션도 입력도 멀쩡하고 **서버 설정**이 사유다.
    NULL_HANDLER = "NULL_HANDLER"


class Landmark(BaseModel):
    """MediaPipe 관절 랜드마크."""

    index: int
    x: float = Field(description="정규화된 x 좌표 (0~1)")
    y: float = Field(description="정규화된 y 좌표 (0~1)")
    z: float = Field(description="깊이 좌표")
    visibility: float = Field(description="감지 신뢰도 (0~1)")


class PoseRequest(BaseModel):
    """실시간 포즈 감지 요청."""

    # max_length 근거: **실측이 아니라 안전판**이다(잰 값이 아니라 정한 값 —
    # [[feedback_no_arbitrary_threshold_values]] 적용). 프론트가 quality=0.4 로 압축해
    # 보내므로(exercise.tsx:194) 실사용 크기는 이보다 훨씬 작을 것으로 예상되지만, 실제
    # 디바이스 촬영본의 크기 분포를 잰 적이 없어 "전형적 크기"로 좁히지 않는다. 대신
    # "정상적인 단일 프레임 JPEG이라면 절대 안 넘을 상한"만 건다 — 20,000,000자
    # (base64 디코드 시 원본 ≈15MB) 는 어떤 폰 카메라의 원본 해상도·품질에서도 단일
    # 프레임이 도달하기 어려운 크기고, 이 상한이 막으려는 것은 «크게 찍힌 사진»이 아니라
    # 누구나 반복 전송할 수 있는 임의 크기 페이로드다(그때 인증은 앱 번들에서 추출 가능한 공개 토큰뿐이었다.
    # 지금은 세션 nonce 가 지키지만, 크기 상한은 인증과 별개로 디코딩 전 방어선이다). 이전에는 이 필드에 상한이 전혀 없었고, nginx-ai
    # 의 기본 1MB 캡도 dev 한정(prod는 #552로 nginx-ai 자체가 없어 무제한이었다).
    image: str = Field(max_length=20_000_000, description="Base64 인코딩된 이미지")
    exercise_type: str = Field(
        default="squat", description="운동 유형 (squat, deadlift, pullup)"
    )
    session_id: int | None = Field(
        default=None,
        description="운동 세션 ID. 있으면 누적 분석 + rep 감지 시 Spring 콜백",
    )
    session_nonce: str | None = Field(
        default=None,
        description=(
            "세션 소유권 검증용 비밀값 (이슈 #187). 세션 시작·재부착·진행중조회 응답으로 "
            "Spring 이 내려준 값을 그대로 실어 보낸다. session_id 는 순차 정수라 추측되지만 "
            "이 값은 안 되므로, 남의 세션에 프레임을 꽂는 것을 이 대조가 막는다. "
            "1단계는 호환 모드다 — 안 보내면 검증을 건너뛴다."
        ),
    )
    timestamp_sec: float | None = Field(
        default=None,
        deprecated=True,
        description=(
            "[사용 안 함] 프레임 시각은 서버가 도착 시각으로 만든다 (이슈 #156). "
            "클라가 보내던 Date.now()/1000 은 epoch 라 «세션 시작 기준 경과 초» 가 아니었고, "
            "그 값이 변환 없이 리포트까지 흘러 시각 표시가 무의미해졌다. 호환을 위해 필드는 "
            "남겨두되 읽지 않는다 — 구버전 앱이 계속 보내도 무해하다."
        ),
    )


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


class PoseResponse(BaseModel):
    """포즈 감지 응답."""

    # 🔴 **«판정에 들어갔는가» 다** (이슈 #267 에서 의미를 좁혔다). «요청이 처리됐는가» 가 아니다.
    #
    # 예전에는 유입 상한 드롭과 가시성 부족 스킵이 `success=true` 로 나갔다. 그 둘은 landmarks
    # 를 담아 보내므로 «랜드마크가 왔다» 로 세면 30/31 처럼 보이는데 판정에 들어간 프레임은
    # 0 이었다 — #196 통주행이 그걸 「되고 있다」로 읽었다.
    #
    # 좁혀도 프론트는 안 깨진다(2026-08-20 실측): `exercise.tsx:179~188` 은 `sync_rate` 와
    # `rep_count` 만 읽고 `success` 를 안 본다. 스켈레톤 오버레이는 landmarks 로 그리는데
    # 그 필드는 스킵에서도 그대로 채운다 — 화면은 부드럽고 판정만 상한을 탄다.
    success: bool
    # success=False 일 때 «왜» 다. 성공이면 None.
    skip_reason: PoseSkipReason | None = None
    landmarks: list[Landmark] | None = None
    # landmarks 의 x 는 이미지 너비, y 는 높이로 정규화돼 있다. 각도·거리를 맞게 재려면 두 축의
    # 실제 길이 비(너비/높이)가 필요한데 앱은 서버가 디코딩한 이미지(EXIF 회전 반영)의 크기를 알 수
    # 없어서 같이 내려준다 (3D 운동 비교, 2026-10-20).
    image_aspect_ratio: float | None = None
    angles: list[float] | None = None
    message: str | None = None
    rep_count: int | None = None
    rep_completed: bool = False
    # 스쿼트 «미인정 시도» 수 (2026-10-21) — 내려갔다 올라왔지만 1회로 인정되지 않은 시도. 앱이 rep_count 와 함께
    # «인정 N회 · 미인정 M회» 로 보여준다. 횟수·세트·목표에는 안 들어가고 리포트 점수에만 쓰인다. 스쿼트가 아니면 0.
    rejected_count: int = 0
    # 이번 프레임에서 시도가 미인정됐을 때만 사유 코드 — "DEPTH_NOT_CONFIRMED"(바닥 자세 미확인) | "SPLIT_STANCE"
    # (런지 자세). 사람이 읽을 안내 문구는 message 에 온다. Literal 로 묶지 않은 것은 사유가 늘었을 때 응답 검증이
    # 그 프레임을 500 으로 깨뜨리지 않게 하려는 것이다.
    rejected_reason: str | None = None
    sync_rate: float | None = None
    lunge: LungeProgress | None = None
    squat: SquatProgress | None = None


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
        return [Landmark(index=i, x=x, y=y, z=z, visibility=v) for i, (x, y, z, v) in enumerate(self.lm)]


class PoseFramesRequest(BaseModel):
    session_id: int
    session_nonce: str | None = None
    source: Literal["device"] = "device"
    pose_model: Literal["blazepose_lite", "blazepose_full", "blazepose_heavy"]
    image_aspect_ratio: float = Field(..., gt=0.2, lt=5.0, description="좌표를 정규화한 프레임의 너비/높이(회전 반영 후)")
    frames: list[DeviceFrame] = Field(..., min_length=1, max_length=FRAMES_MAX_PER_REQUEST)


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
