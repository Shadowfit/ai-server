"""sessionId별 in-memory 운동 분석 상태.

운동 세션이 진행되는 동안 reference 각도 시퀀스, 누적된 user 프레임,
rep 카운터·상태를 thread-safe하게 관리한다. StartAnalysis에서 생성되고
StopAnalysis 또는 CompleteAnalysis 콜백 직후 제거된다.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from app.core.pose_filter import LiveTargetContinuity
from app.grpc import spring_client
from app.core.lunge_analyzer import LungeState
from app.core.squat_counter import SquatCounter
from app.models.pose import Landmark
from app.utils.constants import DEFAULT_SYNC_GOOD, DEFAULT_SYNC_WARN

if TYPE_CHECKING:  # 타입 표기 전용 — 상태 모듈이 런타임에 분석 모듈을 끌어오지 않게 한다
    from app.core.squat_analyzer import RejectedAttemptEvent

logger = logging.getLogger(__name__)

# rep 버퍼(진행 중 rep 의 프레임) 상한 (이슈 #91·#160) — **시간**으로 건다 (2026-12-10).
#
# 상한 방향: 세션당 메모리를 막아야 하니 작아야 한다 (#91 이 상한을 만든 이유 — 서서 쉬는 동안
#           프레임이 쌓여 다음 rep 배치에 통째로 실리는 것).
# 하한 방향: rep 의 하강 구간을 담아야 하니 커야 한다. 잘리면 대표 프레임 선택(가장 깊게 앉은 순간)이
#           하강을 못 보고 고른다.
#
# 예전에는 «60장» 이었다. 그 값의 유효 근거는 «3.33fps(유입 상한) × 18초» 였고, 장수로 건 탓에
# 입력이 빨라지면 하한 쪽이 먼저 조였다 — 온디바이스 좌표(초당 ~15장, ADR-0014)면 60장은 **4초** 다
# (docs/decisions/on-device-landmarks-input-design.md §4). 그래서 그 18초를 그대로 시간으로 옮긴다.
# 지금 사진 경로(유입 ≤3.33fps)에서는 동작이 같다 — 새 약속을 만들지 않는다.
#
# REP_BUFFER_MAX_FRAMES 는 메모리 안전판이다 — 시각이 비정상(모두 같은 값 등)이라 시간 상한이
# 안 걸릴 때 무한히 쌓이는 것만 막는다. 30fps × 18초.
REP_BUFFER_WINDOW_SEC = 18.0
REP_BUFFER_MAX_FRAMES = 540

# 실시간 프레임 «수락» 상한 (이슈 #143 · ㄱ-2 안).
#
# 왜 필요했나: 이 상한을 넣을 때(#143) rep 판정 상수 3개(MIN_REP_FRAMES 4 · MAX_BOTTOM_FRAMES 15 · MAX_REP_FRAMES 60)가
# 전부 «프레임 개수» 로 시간을 인코딩했고, 개수를 초로 되돌리는 fps 가 코드로 고정돼 있지
# 않았다.
# 📌 2026-12-10 현재: 앞의 둘은 **이미 없다** — squat_counter·lunge_analyzer 가 `*_sec` 임계값과 dt 기반
#    평활로 바뀌었다. 마지막(rep 버퍼)도 시간 상한(REP_BUFFER_WINDOW_SEC)으로 옮겼다. 그래도 이 상한은
#    사진 경로에 남겨 둔다 — 평활 상수 등이 빠른 입력에서 맞는지는 아직 안 쟀다(온디바이스 설계 §10 0단계).
#    아래 본문은 상한을 넣던 때의 기록이다. 클라가 빨라지면 세 상수의 실효 시간이 전부 짧아지고, 오판 방향이 안전하지 않다 —
# #143 측정: 10fps 에서 바닥 체류 0.5초짜리 «정상» 스쿼트가 rep 0 으로 사라진다
# (3fps 에서는 체류 4.3초까지 버틴다).
#
# 값의 근거: 상수 4/15/60 이 검증된 유일한 지점이 현재 클라의 3fps 다
# (frontend exercise.tsx 의 intervalMs=330). 새 약속을 만들지 않으려고 그 지점을 상한으로 쓴다.
#
# 왜 330 이 아니라 300 인가: 330 으로 두면 클라 간격과 «같아져» 경계값이 된다. 스케줄러·네트워크
# 지터로 개별 도착 간격이 330 을 밑돌 때마다 규약을 지키는 클라의 프레임이 버려진다. 한 칸 아래인
# 300ms(3.33fps)에서 bottom 예산은 15/3.33 = 4.5초로 3fps(5.0초) 대비 0.5초만 줄고, 측정된
# «bottom 구간 ≈ 체류 + 1.1초» 기준으로 체류 3.4초까지 허용한다 — 주석이 근거로 든 실제 체류
# ~1초의 3배다.
#
# ⚠️ 이 상한은 «지금 도는 값을 보존» 하는 것이지 3fps 가 옳다는 근거가 아니다. 세 상수의 값
#    자체는 여전히 미검증이고(#143 §5-3), fps 를 올리려면 그 재검증이 선행한다.
MIN_FRAME_INTERVAL_SEC = 0.300


@dataclass
class PerRepFrame:
    timestamp_sec: float
    joint_coordinates: str  # JSON 직렬화된 landmark
    angles: list[float]

    # 좌우 무릎각 평균을 최근 3프레임으로 평활한 값. 작을수록 깊게 앉은 것이다.
    #
    # rep 안에서 sync_rate 는 상수라(rep 단위 채점 후 프레임마다 복제) 어느 프레임이
    # "가장 나빴나"를 sync_rate 로는 고를 수 없다. 그런데 joint_coordinates 는 프레임마다
    # 다르므로, 어느 프레임을 남기느냐가 리포트에 어떤 자세가 그려지는지를 결정한다.
    # 그 선택 기준이 이 값이다(decisions/worst-section-rep-resolution.md §4-ㄹ).
    #
    # 정의를 상태 머신과 일치시켰다 — rep 경계를 판정하는 값(_extract_raw_metrics 의 좌우 평균을
    # 3프레임 평활)과 같은 값이라야, "이 rep 의 바닥"과 "가장 깊은 프레임"이 같은 근거를 갖는다.
    # 원시값이 아니라 평활값인 것은 의도적이다: 랜드마크가 한 프레임 튀면 그 프레임이 대표로
    # 뽑혀 이상한 뼈대가 리포트에 그려진다. 대가로 최소점이 1~2프레임 밀리지만 다운샘플(R≈5)에 묻힌다.
    smoothed_knee_angle: float = 0.0

    # BACK_BENT 재판정(pose.py)이 joint_coordinates를 다시 파싱하지 않도록 원본 객체도 들고 있는다.
    landmarks: list[Landmark] = field(default_factory=list)

    # 어깨 중점-엉덩이 중점 벡터가 수직에서 벗어난 각도(도). 0=완전 직립, 값이 클수록 전방/후방
    # 기울임이 크다(2026-09-28). 체간 자세 점수(TrunkLeanAnalysisCalculator, 백엔드)가 rep 내
    # 평균으로 "얼마나 무너졌는가"를 채점하는 근거값이다 — smoothed_knee_angle과 달리 이건
    # BACK_BENT 재판정(위 landmarks 재계산)과는 별개 경로다: 그쪽은 스쿼트 전용 실시간 이진
    # 판정이고, 이 필드는 스쿼트·런지 공용으로 세션 종료 후 점수화에 쓰인다. None이면 이 프레임에서
    # 계산되지 않았다는 뜻(예: 스쿼트/런지가 아닌 옛 경로).
    torso_tilt_deg: float | None = None

    # 두 발목 사이 거리 / 어깨-엉덩이 길이 — "보폭이 얼마나 벌어졌는가" 비율(2026-09-28).
    # 런지 전용(lunge_analyzer.py의 stagger_min 판정과 같은 값) — 스쿼트는 보폭 개념이
    # 없어 항상 None이다. 백엔드 LungeStepLengthAnalysisCalculator가 이 값으로 "보폭이
    # 짧아 무릎 부담이 커질 수 있는 rep"을 채점한다(짧은 보폭이 깊은 굴곡 구간에서
    # 슬개대퇴 관절 부하를 늘린다는 문헌 근거, Escamilla et al. 계열).
    stagger_ratio: float | None = None


@dataclass
class CompletedRep:
    """끝난 rep 요약 — StopAnalysis 의 싱크 통계(평균·최대·최소)에만 쓴다.

    프레임은 들고 있지 않는다(2026-12-16). 예전엔 rep 의 프레임 전부(관절 33개 객체 + JSON 문자열)를 세션이 끝날 때까지
    여기 쌓았는데, 읽는 곳이 없었다 — 프레임은 rep 완성 때 이미 Spring 으로 보낸다. 사진 경로(초당 ~3장)에서는 묻혔지만
    좌표 경로(초당 15장)에서는 세션 길이에 비례해 세션당 수십 MB 로 불어 AI 컨테이너가 OOM 으로 죽었다
    (loadtest/results/pose-frames-capacity-local-2026-12-16).
    """
    rep_number: int
    sync_rate: float
    feedback_message: str = ""


class RepFrameBuffer(deque):
    """진행 중 rep 의 프레임 버퍼 — 넣을 때마다 오래된 것을 **시간**으로 덜어낸다 (REP_BUFFER_WINDOW_SEC).

    deque 를 그대로 쓰는 호출부(clear·popleft·list·len)는 바뀌지 않는다. 바뀐 것은 append 뿐이다:
    새 프레임보다 REP_BUFFER_WINDOW_SEC 넘게 앞선 프레임과, REP_BUFFER_MAX_FRAMES 를 넘는 몫을 왼쪽부터 버린다.
    예전 `deque(maxlen=60)` 의 «넘치면 가장 오래된 것부터 버린다» 와 방향이 같다.
    """

    def append(self, frame: "PerRepFrame") -> None:  # type: ignore[override]
        super().append(frame)
        newest = frame.timestamp_sec
        while len(self) > 1 and newest - self[0].timestamp_sec > REP_BUFFER_WINDOW_SEC:
            self.popleft()
        while len(self) > REP_BUFFER_MAX_FRAMES:
            self.popleft()


@dataclass
class SessionState:
    session_id: int
    exercise_id: int
    exercise_type: str = "squat"
    persona: str = "BEGINNER"
    # 스쿼트 깊이 모드 "FULL"/"HALF" (2026-09-21). persona와 동일한 규약 — 세션 생성 시
    # 정해지고, 재부착에서는 덮어쓰지 않는다(create_if_absent의 "이미 살아있음" 분기가
    # 이 필드를 건드리지 않으므로 자동으로 보존된다). 스쿼트가 아니면 무의미하되 해롭지 않다.
    depth_mode: str = "FULL"
    # 싱크로율 판정 임계값 — 운동별 한 쌍 (2026-10-21 사용자 결정). Spring 이 StartAnalysis/
    # ReattachAnalysis 로 내려주고, servicer 가 0·잘못된 값을 기본값으로 바꿔 넣는다. depth_mode 와
    # 같은 규약 — 세션 생성 시 정해지고 재부착에서는 덮어쓰지 않는다. 페르소나는 여기에 관여하지 않는다.
    sync_good_threshold: float = DEFAULT_SYNC_GOOD
    sync_warn_threshold: float = DEFAULT_SYNC_WARN
    # 세션 소유권 검증용 비밀값 (이슈 #187 안 (d)).
    #
    # Spring 이 세션 생성 시 만들어 ① REST 응답으로 클라에, ② StartAnalysis/ReattachAnalysis 로
    # 여기에 흘린다. POST /pose 가 동봉한 값과 이 값을 대조하는 것이 방어의 전부다 — session_id 는
    # AUTO_INCREMENT 순차 정수라 추측되지만 이 값은 안 된다.
    #
    # None = 이 기능 배포 전에 시작된 세션. 1단계는 그런 세션을 검증 없이 통과시킨다(compat).
    # 안 그러면 배포 순간 진행 중이던 세션이 전부 끊긴다.
    #
    # 🔴 로그에 찍지 말 것. 값이 로그에 남으면 로그를 읽는 사람이 그 세션의 소유자가 된다.
    session_nonce: str | None = None
    reference_angles: list[list[float]] = field(default_factory=list)

    # 진행 중인 rep에 누적되는 프레임들.
    #
    # 상한을 두는 이유(이슈 #91): 이 버퍼는 rep이 완성될 때만 비워진다. rep 사이에 흘러든
    # 프레임 — 세트 사이 휴식, 세트 중간에 멈칫하는 순간 — 이 계속 쌓이다가 다음 rep의
    # 배치에 통째로 실려 나가고, 그 프레임들이 다음 rep의 rep_number를 달고 저장된다.
    # 상한을 두면 오래된 것부터 밀려나 rep 직전 프레임만 남는다. 그게 실제로 그 rep을
    # 이루는 프레임이다.
    #
    # 클라가 휴식 중 전송을 멈추면(#92) 평상시 유입은 사라지지만, 앱은 '예정된' 휴식만
    # 알기 때문에 예정 없는 멈춤에는 여전히 프레임이 흐른다. 그래서 이 상한은 #92와
    # 무관하게 필요하다 — 서버가 클라의 협조에 기대지 않는 하한이다.
    current_rep_frames: "RepFrameBuffer" = field(default_factory=lambda: RepFrameBuffer())

    # 분석기 내부 상태 (StreamingSquatAnalyzer가 관리)
    rep_count: int = 0
    # 스쿼트 «미인정 시도» 수 (2026-10-21, SquatCounter.rejected_count 의 사본) — 내려갔다 올라왔지만 1회로
    # 인정되지 않은 시도. rep_count 와 같은 규약: 재부착 때 Spring 이 저장한 행 수(initial_rejected_count)에서
    # 시작하고, 횟수·세트·CompleteAnalysis 합계에는 절대 안 들어간다. 응답의 rejected_count 와 미인정 번호가 이 값이다.
    rejected_count: int = 0
    # 이번 프레임에서 난 미인정 시도의 요약(squat_analyzer.RejectedAttemptEvent) — process_frame 이 채우고
    # pose.py 가 같은 락 안에서 꺼내(None 으로 되돌려) 락 밖에서 Spring 에 보낸다.
    pending_rejected_attempt: RejectedAttemptEvent | None = None
    lunge_state: LungeState | None = None
    squat_counter: SquatCounter | None = None
    rep_state: str = "waiting_for_standing"
    frame_index: int = 0
    previous_smoothed_knee: float | None = None

    # 완료된 rep 요약 (StopAnalysis 시 평균 계산용)
    completed_reps: list[CompletedRep] = field(default_factory=list)

    # 아직 Spring 에 확인받지 못한 피드백 이벤트 (#193 재전송,
    # docs/decisions/feedback-batch-retransmission.md §7). 성공(OK) 해야만 비운다 — 보내기
    # 전에 비우면 그 실패분이 다음 시도에 안 실린다. 상한을 안 두는 이유도 그 문서에 있다:
    # current_rep_frames 와 달리 이벤트가 가볍고 애초에 희소해 무한 누적 위험이 없다.
    pending_feedback_events: list[spring_client.PendingFeedbackEvent] = field(
        default_factory=list
    )

    # --- 동시 요청 보호 (#162) ---
    #
    # SessionStateRegistry._lock 은 dict 접근(get/create/remove)만 보호한다 — get() 이
    # 돌려준 SessionState 의 필드 변경은 어떤 락도 안 걸려 있었다. 같은 세션의 요청 둘이
    # 동시에 들어오면(재시도·네트워크 재정렬·같은 session_id 로 붙는 여러 기기) accept_frame
    # 의 데드라인 read-modify-write 뿐 아니라 rep 상태머신(analyzer.process_frame)·
    # current_rep_frames 버퍼도 함께 경합한다 — 후자가 더 크다(#78·#79·#80·#85 와 같은 축).
    # 세션당 하나이므로 다른 세션과는 안 걸린다. 호출부(pose.py)가 accept_frame 판정부터
    # rep 버퍼 조작까지 **이 락 하나로** 감싼다 — gRPC 콜백(Spring 전송)은 락 밖에서 돈다,
    # 네트워크 호출을 락 안에 두면 그 세션의 다음 프레임이 그동안 전부 막힌다.
    state_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    # --- 유입 속도 상한 (#143 ㄱ-2) ---
    #
    # 다음 프레임을 받을 수 있는 가장 이른 시각 (time.monotonic 기준). None 이면 아직 한 장도
    # 안 받았다는 뜻이다. 벽시계가 아니라 monotonic 인 것은 의도적이다 — 이 판정의 신뢰 경계를
    # 서버 안에서 닫는 것이 ㄱ-2 를 고른 이유이고, 벽시계는 NTP 보정으로 뒤로 갈 수 있다.
    next_frame_deadline: float | None = None

    # --- 방치 판정 (session_reaper) ---
    #
    # 마지막으로 이 세션을 «클라이언트가 건드린» 시각(time.monotonic). `registry.get()`(= /pose 프레임 경로의 조회)과
    # 재부착이 갱신한다. None 이면 한 번도 안 건드렸다 — 그때는 생성 시각(`created_mono`)부터 센다. 단조시계인 것은
    # 벽시계가 NTP 보정으로 뒤로 가도 «방치 시간» 이 음수가 되지 않게 하려는 것이다(next_frame_deadline 과 같은 이유).
    created_mono: float = field(default_factory=time.monotonic)
    last_seen_mono: float | None = None

    # 드롭률 관측 (#143 · #151). AI 쪽에는 메트릭 익스포터가 아예 없어서(#151) 우선 카운터 +
    # 세션 종료 로그로 시작한다. 이 값이 있어야 «클라가 빨라졌다» 는 사실 자체를 알아챌 수 있다 —
    # 없으면 드롭은 조용하고, 그건 상한을 안 건 것과 관측 면에서 같다.
    accepted_frame_count: int = 0
    dropped_frame_count: int = 0

    # 상한을 통과하고도 **판정에 못 들어간** 프레임 (#267). 위 둘로는 안 잡히는 구멍이다 —
    # 가시성 부족은 accept_frame 을 통과하므로 `accepted_frame_count` 에 들어가는데, 정작
    # 상태기계에는 안 들어간다. 즉 「수락 30 · 드롭 0」이면서 판정은 0 일 수 있고, #196 통주행이
    # 정확히 그 모양을 「되고 있다」로 읽었다. 이 값이 accepted 와 같으면 그 세션은 **한 프레임도
    # 판정되지 않았다**는 뜻이다.
    visibility_skip_count: int = 0

    # 대상이 바뀐 것으로 보여 버린 프레임 (2026-12-10, 온디바이스 설계 §11). 가시성 스킵처럼
    # accept_frame 을 통과한 뒤 떨어지므로 judged_frame_count 에서 같이 뺀다.
    target_change_count: int = 0
    target_continuity: LiveTargetContinuity = field(default_factory=LiveTargetContinuity)

    # ── 입력 방식 (온디바이스 설계 §5, 2026-12-10) ─────────────────────────────
    # 세션의 입력은 **첫 프레임이 정한다** — "server"(사진 `/pose`) 또는 "device"(좌표 `/pose/frames`).
    # 두 경로는 시계가 달라(서버 도착 vs 앱 촬영) 섞으면 분석기의 dt 가 음수·거대값이 된다. 다른 경로로
    # 오면 «세션 없음» 과 같은 모양으로 거절한다.
    input_source: str | None = None
    pose_model: str | None = None
    # 좌표 경로의 시각 기준 — 세션 첫 좌표 프레임의 t_ms 가 0 이다(§3). 재부착은 새 SessionState 라 새 기준을 잡는다.
    device_t0_ms: int | None = None
    device_last_t_ms: int | None = None
    device_aspect_ratio: float | None = None
    # 남용 방어 — 서버 도착 시각 기준 창 안의 수락 장수(§4). 판정 상수가 아니다.
    device_window_start_mono: float | None = None
    device_window_count: int = 0
    # 시계 어긋남 점검(§3·§7) — «촬영 경과 − 도착 경과» 의 최댓값. 판정은 막지 않고 기록만 한다(기준값은 실기기 측정 뒤).
    device_first_arrival_mono: float | None = None
    device_clock_lead_max_sec: float = 0.0
    # 촬영 시각의 빈 구간(#643) — 앞 프레임과 DEVICE_GAP_MS 넘게 벌어진 횟수와 그 길이 합. 묶음 유실(앱이 끝내 못 보냄)·
    # 앱 쪽 적체 버림·앱 멈춤이 여기로 보인다. 판정은 막지 않고 세션 끝 로그에만 남긴다(기준값은 실기기 측정 뒤).
    device_gap_count: int = 0
    device_gap_total_ms: int = 0

    # --- 프레임 시각의 기준점 (#156) ---
    #
    # timestamp_sec 은 «세션 시작 기준 경과 초» 여야 한다 — 계약서·엔티티 주석·리포트 포맷이
    # 전부 그렇게 적혀 있다. 그런데 예전에는 클라가 준 Date.now()/1000(epoch)을 그대로 흘려보내
    # 리포트의 시각 표시가 "29770991:08" 같은 값이 됐다.
    #
    # 이제 서버가 만든다. 기준은 **첫 수락 프레임의 도착 시각**(time.monotonic)이고, 클라 시계는
    # 아예 안 본다 — 벽시계가 아니라 단조시계라 NTP 보정에도 뒤로 가지 않는다.
    first_frame_mono: float | None = None

    # 재부착 보정. AI 는 상태를 잃고 새로 만들어질 수 있는데, 그러면 위 기준이 «재부착 시점» 이
    # 되어 경과가 0 부터 다시 시작한다. Spring 이 session.start_time 으로부터의 경과를 실어 보내면
    # (ReattachRequest.elapsed_sec) 여기에 담아 더한다. initial_rep_count 가 rep 축에서 하는 일을
    # 시간 축에서 하는 값이다.
    elapsed_offset_sec: float = 0.0

    # ── 프레임 유입 진단 (#267) ────────────────────────────────────────────
    #
    # 계산을 StopAnalysis 안에 두지 않고 여기로 뺀 이유는 **시험 가능성**이다. servicer 메서드는
    # gRPC 스텁이 필요해 이 저장소가 단위 테스트하지 않는 자리인데(`test_stop_idempotency` 머리말),
    # 「판정 0 인 세션을 알아보는가」는 정확히 회귀가 나기 쉬운 판단이다. 값만 여기서 내면
    # 로그 문구는 servicer 에 남기면서 판단은 테스트로 고정할 수 있다.

    @property
    def judged_frame_count(self) -> int:
        """상태기계까지 실제로 들어간 프레임 수.

        가시성 스킵은 `accept_frame` 을 **통과한 뒤** 떨어지므로 `accepted_frame_count` 에
        들어가 있다. 그래서 «수락» 만 보면 판정된 것으로 오해한다 — 그 차이가 이 값이다.
        """
        return self.accepted_frame_count - self.visibility_skip_count - self.target_change_count

    @property
    def needs_intake_warning(self) -> bool:
        """세션 종료 때 프레임 유입을 경고해야 하는가.

        🔴 **판정 0 이면 카운터가 전부 0 이어도 경고한다.** 사람을 아예 못 찾은 세션은
        `pose.py` 의 NO_POSE 갈래가 `accept_frame` 앞에서 반환해 세 카운터가 모두 0 이 되는데,
        그때가 바로 리포트가 전 필드 0 으로 끝나는 경우다(#196). 「가시성 스킵이 있을 때만」
        으로 걸면 제일 나쁜 경우를 정확히 놓친다.
        """
        return self.judged_frame_count <= 0 or self.visibility_skip_count > 0 or self.target_change_count > 0

    @property
    def measurement_status(self) -> str:
        """이 세션이 «측정됐는가» — 완료 통보에 실어 total_reps 가 0 인 **이유**를 Spring·앱에 알린다.

        proto `MeasurementStatus` 의 값 이름에서 `MEASUREMENT_` 를 뗀 문자열을 돌려준다(OK · NO_POSE · NOT_FULLY_VISIBLE ·
        NO_REP). 임계값 없이 이미 세는 카운터로만 가른다 — 순서가 의미다:

          1. 인정 반복 또는 미인정 시도가 하나라도 있다                → OK  (측정은 됐다. 점수가 낮은 것과는 별개다)
          2. 수락된 프레임이 하나도 없다                              → NO_POSE (사람을 못 찾았거나 프레임이 오지 않았다)
          3. 수락됐지만 판정에 들어간 프레임이 하나도 없다             → NOT_FULLY_VISIBLE (하체 등이 화면 밖 — 위 judged_frame_count)
          4. 판정된 프레임은 있는데 반복도 시도도 0 이다               → NO_REP

        `rep_count` 는 재부착 이전 반복을 Spring 값에서 이어받으므로 재부착된 세션이 이후에 프레임을 못 받아도 OK 다 —
        이미 측정된 반복이 있으니 맞는 판정이다.
        """
        if self.rep_count > 0 or self.rejected_count > 0:
            return "OK"
        if self.accepted_frame_count <= 0:
            return "NO_POSE"
        if self.judged_frame_count <= 0:
            return "NOT_FULLY_VISIBLE"
        return "NO_REP"


def elapsed_sec(state: SessionState, now: float) -> float:
    """이 프레임의 «세션 시작 기준 경과 초» (이슈 #156).

    Args:
        state: 대상 세션. 첫 호출에서 기준점이 여기에 박힌다.
        now: 프레임 도착 시각 (`time.monotonic()`). 상한 판정이 쓰는 값과 **같은 것**을 넘겨야
            한다 — 둘이 다른 시점을 보면 «수락한 프레임의 시각» 이 아니게 된다.

    기준을 세션 «생성» 이 아니라 **첫 프레임 도착**으로 잡는 이유: StartAnalysis 와 첫 프레임
    사이에는 사용자가 자세를 잡는 시간이 있고, 그건 운동 시간이 아니다. 리포트가 표시하는 것은
    "운동 중 언제" 이므로 첫 프레임이 0 인 편이 읽는 사람의 기대에 맞는다.

    ⚠️ 그래서 재부착 세션의 0 은 «세션 시작» 이 아니라 «재부착 후 첫 프레임» 이다. 그 차이를
    메우는 것이 `elapsed_offset_sec` 이고, 값은 Spring 이 준다(ReattachRequest.elapsed_sec).
    """
    if state.first_frame_mono is None:
        state.first_frame_mono = now
    return round(state.elapsed_offset_sec + (now - state.first_frame_mono), 3)


def accept_frame(state: SessionState, now: float) -> bool:
    """유입 속도 상한을 넘지 않는 프레임만 True (#143 ㄱ-2).

    🔴 **호출부가 `state.state_lock` 을 쥔 채로 불러야 한다(#162).** 이 함수 자체는 락을
    안 잡는다 — 호출부(pose.py)가 이 함수부터 rep 버퍼 조작까지 한 락으로 묶으므로, 여기서
    또 잡으면 이중 획득(reentrant 아닌 `threading.Lock` 이라 데드락)이 된다. 락 없이 단독
    호출하면 데드라인 read-modify-write 가 다시 무방비 상태로 돌아간다 — 단위 테스트가
    락 없이 이 함수를 직접 부르는 것은 안전하다(단일 스레드이므로).

    Args:
        state: 대상 세션. 수락/드롭 카운터와 데드라인이 여기서 갱신된다.
        now: `time.monotonic()` 값. 테스트가 시간을 주입할 수 있게 인자로 받는다.

    데드라인을 **«직전 데드라인 + 간격»** 으로 밀고 «수락 시각 + 간격» 으로 밀지 않는 이유:
    후자는 지터를 누적한다. 늦게 도착한 프레임이 기준을 그만큼 뒤로 밀고, 다음 프레임은 그
    밀린 기준과 비교되므로, **평균적으로 규약을 지키는 클라도 프레임의 1/3 가량을 잃는다.**
    전자는 장기 평균만 제한하므로 지터가 그대로 통과한다.

    대신 «밀린 크레딧» 을 버리는 처리가 따라온다 — 클라가 상한보다 느리게 보내는 동안 데드라인이
    현재 시각보다 뒤처지면 그 차이가 곧 크레딧이 되고, 그대로 두면 클라가 쉬었다 재개하는 순간
    쌓인 만큼이 한꺼번에 통과한다. 그게 정확히 이 상한이 막으려던 상황이다.
    """
    deadline = state.next_frame_deadline

    if deadline is not None and now < deadline:
        state.dropped_frame_count += 1
        return False

    if deadline is None:
        next_deadline = now + MIN_FRAME_INTERVAL_SEC
    else:
        next_deadline = deadline + MIN_FRAME_INTERVAL_SEC
        if next_deadline < now:
            next_deadline = now + MIN_FRAME_INTERVAL_SEC

    state.next_frame_deadline = next_deadline
    state.accepted_frame_count += 1
    return True


# 종료한 세션 id 를 얼마나 기억할 것인가 (#191).
#
# 아웃박스는 at-least-once 라 같은 StopAnalysis 가 두 번 올 수 있다. 두 번째가 왔을 때
# «이미 처리했다» 와 «세션을 정말 잃었다» 를 구분하려면 첫 처리를 기억하고 있어야 한다.
#
# 값의 근거 — Spring 이 회수분을 다시 보낼 수 있는 가장 이른 시점이다:
#   lease 60s   (backend outbox.publisher.lock-timeout-seconds, 기본값)
#   + 폴링 1s   (outbox.publisher.poll-interval-ms, 기본값)
#   + 데드라인 5s (ExerciseAnalysisService.GRPC_CALL_TIMEOUT_SECONDS)
#   = 66s
#
# ⚠️ 이 값은 **Spring 설정의 복사본**이다. 위 셋 중 하나라도 바뀌면 여기도 바꿔야 한다.
#    단일 출처로 만들려면 Spring 이 «이 요청은 회수분일 수 있다» 를 요청에 실어 보내야 하는데,
#    그건 proto 계약 변경이고 지금은 생성 산출물이 두 벌인 상태(#132)라 그 위에 얹지 않았다.
#
#    어긋났을 때의 결말은 안전한 쪽이다: 창이 짧으면 두 번째 호출이 그냥 success=False 로
#    떨어지고, 그건 이 변경 이전의 동작이다(Spring 이 회수분이면 세션을 안 건드린다, #152).
#    즉 «조용히 틀리는» 게 아니라 «조용히 원래대로» 다.
STOPPED_SESSION_RETENTION_SEC = 66.0


class SessionStateRegistry:
    """sessionId → SessionState 매핑. 모든 접근은 Lock 하에 수행."""

    def __init__(self, retention_sec: float = STOPPED_SESSION_RETENTION_SEC) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[int, SessionState] = {}
        # sessionId → 종료 처리한 시각(monotonic). remove() 가 채우고 was_recently_stopped()
        # 가 읽는다. 값은 int+float 둘뿐이라 세션당 비용이 사실상 없다 — 검출기(98.7MB)를
        # 붙들고 있는 것과는 다른 이야기다.
        self._recently_stopped: dict[int, float] = {}
        self._retention_sec = retention_sec

    def create(
        self,
        session_id: int,
        exercise_id: int,
        reference_angles: list[list[float]],
        exercise_type: str = "squat",
        persona: str = "BEGINNER",
        initial_rep_count: int = 0,
        session_nonce: str | None = None,
        depth_mode: str = "FULL",
        sync_good_threshold: float = DEFAULT_SYNC_GOOD,
        sync_warn_threshold: float = DEFAULT_SYNC_WARN,
        initial_rejected_count: int = 0,
    ) -> SessionState:
        with self._lock:
            state = SessionState(
                session_id=session_id,
                exercise_id=exercise_id,
                exercise_type=exercise_type,
                persona=persona,
                reference_angles=reference_angles,
                rep_count=initial_rep_count,
                rejected_count=initial_rejected_count,
                session_nonce=session_nonce,
                depth_mode=depth_mode,
                sync_good_threshold=sync_good_threshold,
                sync_warn_threshold=sync_warn_threshold,
            )
            self._sessions[session_id] = state
            return state

    def create_if_absent(
        self,
        session_id: int,
        exercise_id: int,
        reference_angles: list[list[float]],
        exercise_type: str = "squat",
        persona: str = "BEGINNER",
        initial_rep_count: int = 0,
        session_nonce: str | None = None,
        depth_mode: str = "FULL",
        sync_good_threshold: float = DEFAULT_SYNC_GOOD,
        sync_warn_threshold: float = DEFAULT_SYNC_WARN,
        initial_rejected_count: int = 0,
    ) -> tuple[SessionState, bool]:
        """재부착 전용. 상태가 이미 있으면 **보존하고** 그대로 돌려준다.

        create() 는 같은 id 로 다시 부르면 기존 상태를 덮어쓴다. 재부착 경로에서 그러면 중복 호출·
        네트워크 재시도·빠른 이탈 후 복귀 때 진행 중이던 rep 과 스무딩 이력을 통째로 버리게 된다 —
        정작 재부착이 필요 없는 경우에 피해를 주는 셈이다.

        확인과 생성이 한 Lock 안에 있어야 한다. get() 후 create() 로 나누면 그 사이에 다른 요청이
        상태를 만들 수 있고, 그러면 덮어쓰기를 막으려던 가드가 그대로 뚫린다.

        Returns:
            (상태, already_active) — already_active 가 True 면 아무것도 만들지 않았다는 뜻이다.
        """
        with self._lock:
            existing = self._sessions.get(session_id)
            if existing is not None:
                # 분석 상태는 손대지 않는다(이 메서드의 전부). 다만 nonce 는 분석 상태가 아니라
                # **신원**이고, 살아있는 상태가 아직 그것을 모를 수 있다 — 이 기능 배포 전에
                # 시작돼 배포 후 재부착으로 돌아온 세션이다. 그 한 경우에만 채운다.
                #
                # 이미 값이 있으면 덮지 않는다. Spring 은 같은 DB 행에서 읽으므로 같은 값을 보내고,
                # 다르다면 그건 «둘 중 하나가 틀렸다» 라 조용히 덮을 일이 아니다(로그만 남긴다).
                if session_nonce and existing.session_nonce is None:
                    existing.session_nonce = session_nonce
                elif session_nonce and existing.session_nonce != session_nonce:
                    logger.warning(
                        "세션 %s 재부착 — 보관 중인 소유권 값과 다른 값이 왔다. 보관값을 유지한다 (#187)",
                        session_id,
                    )
                existing.last_seen_mono = time.monotonic()
                return existing, True

            state = SessionState(
                session_id=session_id,
                exercise_id=exercise_id,
                exercise_type=exercise_type,
                persona=persona,
                reference_angles=reference_angles,
                rep_count=initial_rep_count,
                # rep_count 와 같은 길 — 미인정 번호·화면 카운트를 Spring 이 저장한 행 수에서 잇는다.
                rejected_count=initial_rejected_count,
                session_nonce=session_nonce,
                depth_mode=depth_mode,
                sync_good_threshold=sync_good_threshold,
                sync_warn_threshold=sync_warn_threshold,
            )
            self._sessions[session_id] = state
            return state, False

    def get(self, session_id: int) -> SessionState | None:
        """상태를 돌려준다. 이 조회는 /pose 프레임 경로가 쓰므로 «클라이언트가 살아 있다» 로 센다(방치 판정용)."""
        with self._lock:
            state = self._sessions.get(session_id)
            if state is not None:
                state.last_seen_mono = time.monotonic()
            return state

    def reap_idle(self, max_idle_sec: float, now: float | None = None) -> list[int]:
        """유입이 `max_idle_sec` 보다 오래 없는 세션을 상태에서 꺼내고 id 를 돌려준다.

        `remove()` 와 다른 점 — «최근 종료» 기록을 **남기지 않는다.** 정리된 세션에 `StopAnalysis` 가 늦게 오면
        «이미 중단 처리됨» 으로 위장하지 말고 «세션 없음» 으로 답해 Spring 의 `session-missing` 지표에 보이게 한다.
        검출기 반납은 호출부(session_reaper)가 한다 — 이 모듈은 풀을 모른다.
        """
        stamp = time.monotonic() if now is None else now
        with self._lock:
            idle = [
                sid for sid, st in self._sessions.items()
                if stamp - (st.last_seen_mono if st.last_seen_mono is not None else st.created_mono) > max_idle_sec
            ]
            durations = [stamp - self._sessions[sid].created_mono for sid in idle]
            for sid in idle:
                del self._sessions[sid]
        # 세션 지속시간 (#674) — 락 밖에서 센다. 방치 정리는 마지막 유입 뒤 TTL 만큼 더 산 값이다(그래서 stopped 와 가른다).
        from app.observability import metrics

        for d in durations:
            metrics.record_session_duration("reaped", d)
        return idle

    def active_count(self) -> int:
        """살아 있는 세션 수 (#151 지표용). Lock 하에 읽는다 — 다른 접근과 같은 규약이다."""
        with self._lock:
            return len(self._sessions)

    def remove(self, session_id: int, now: float | None = None) -> SessionState | None:
        """상태를 꺼내고, **꺼냈다는 사실**을 보유 기간 동안 남긴다 (#191).

        Args:
            now: `time.monotonic()` 값. 테스트가 시간을 주입할 수 있게 인자로 받는다
                 (`accept_frame` 과 같은 방식).
        """
        stamp = time.monotonic() if now is None else now
        with self._lock:
            state = self._sessions.pop(session_id, None)
            # 🔴 **실제로 꺼냈을 때만** 기록한다.
            #
            # 처음엔 «없었어도 기록해두면 재송신 창을 넓게 덮는다» 고 적었는데 정반대였다.
            # 호출부(StopAnalysis)가 remove() 직후 같은 id 로 was_recently_stopped() 를 묻기
            # 때문에, 없어도 기록하면 그 물음이 **항상 True** 가 되어 (나) 분기가 도달 불가가
            # 된다. 한 번도 없던 세션의 첫 중단 요청까지 «이미 처리됨» 으로 답하게 되고,
            # 그러면 Spring 은 정말 유실된 세션을 SENT 로 종결한 뒤 빠른 실패를 영영 안 탄다 —
            # 고치려던 것보다 나쁜 상태다. CodeRabbit 이 PR #172 리뷰에서 잡았다.
            #
            # 중복 중단은 여기 안 들어오므로 최초 종료 시각이 그대로 유지된다. 보유 기간은
            # «언제 실제로 끝났나» 부터 세는 게 맞다 — 재송신이 올 때마다 갱신하면 창이
            # 무한정 밀린다.
            if state is not None:
                self._recently_stopped[session_id] = stamp
            self._prune_stopped(stamp)
            return state

    def was_recently_stopped(self, session_id: int, now: float | None = None) -> bool:
        """보유 기간 안에 종료 처리된 세션인가 — «이미 처리됨» 과 «정말 잃음» 의 구분점."""
        stamp = time.monotonic() if now is None else now
        with self._lock:
            self._prune_stopped(stamp)
            return session_id in self._recently_stopped

    def _prune_stopped(self, now: float) -> None:
        """만료분 정리. 호출부가 Lock 을 잡고 있어야 한다.

        쓰기·읽기 양쪽에서 부른다. 읽기에서도 정리하지 않으면, 세션이 더 안 들어오는 동안
        만료된 id 가 남아 «보유 기간이 지났는데 True» 가 나온다.
        """
        cutoff = now - self._retention_sec
        expired = [sid for sid, at in self._recently_stopped.items() if at < cutoff]
        for sid in expired:
            del self._recently_stopped[sid]

    def exists(self, session_id: int) -> bool:
        with self._lock:
            return session_id in self._sessions


# 프로세스 전역 싱글톤
_registry = SessionStateRegistry()


def get_registry() -> SessionStateRegistry:
    return _registry
