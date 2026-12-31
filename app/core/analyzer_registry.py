"""종목 규칙표 — «이 종목을 분석할 수 있는가, 어떻게 다루는가» 의 단일 출처.

종목마다 다른 점은 전부 RULES 에 값으로 적는다. 다른 파일에서 종목 이름으로 분기하지 말 것 — 새 종목을 더할 때
빠뜨린 분기가 «조용히 틀린 결과» 가 된다. 종목을 더하는 법: RULES 에 한 줄 + DB exercises.code 를 같은 이름으로.

이 모듈이 생긴 이유(이슈 #147): `StartAnalysis` 가 `exercise_type = "squat"` 을 **못박아**
넣고 있어서, 어떤 종목으로 세션을 시작하든 스쿼트 분석기가 돌았다. 런지를 켜면 세션은
정상으로 보이면서 **런지 동작이 스쿼트 기준으로 채점된다** — 에러가 아니라 조용히 틀린 점수라
발견이 늦는다.

거절 로직 자체는 원래도 두 곳에 있었다(`pose.py` 의 `미지원 운동`,
`angle_calculator.extract_angles` 의 `지원하지 않는 운동`). 도달을 못 했을 뿐이다. 이 모듈은
새 검사를 만드는 게 아니라 **진짜 값이 그 검사에 도달하게** 한다.

⚠️ **판정 기준을 `EXERCISE_ANGLES` 로 잡으면 안 된다.** 그건 각도 «정의» 표라 `deadlift`·
`pullup` 이 들어 있지만, rep 카운팅은 그 표를 타지 않는다 —
스쿼트 반복 분석기에는 해당 종목의 무릎·고관절 상태 규칙이 따로 있기 때문이다. 각도 표를
기준으로 통과시키면 데드리프트가 무릎 각도로 rep 을 세는, 정확히 이 이슈가 없애려던 실패가
다시 생긴다. 그래서 기준은 **분석기 보유 여부**(`RULES`)다.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.core.angle_cycle_analyzer import AngleCycle, StreamingAngleCycleAnalyzer
from app.core.lunge_analyzer import StreamingLungeAnalyzer
from app.core.squat_analyzer import StreamingSquatAnalyzer


@dataclass(frozen=True)
class ExerciseRule:
    # 상태는 세션이 갖는다 — 분석기 인스턴스는 모든 세션이 같이 쓴다.
    analyzer: StreamingSquatAnalyzer | StreamingLungeAnalyzer | StreamingAngleCycleAnalyzer
    # 기준 영상과 비교한 점수를 내는가. False 면 횟수만 센다 — 기준 좌표를 읽지 않고 점수도 안 내보낸다.
    # DB exercises.repetition_only 와 반대로 짝이 맞아야 한다.
    scores_sync: bool = False
    # 내려갔다 왔지만 안 센 시도(«미인정»)를 세는가.
    counts_rejected: bool = False
    # 회차마다 자세 결함(허리 숙임·상체 접힘·뒤꿈치 들림)을 보는가 — 스쿼트에서만 확인한 문턱이다.
    detects_form_defects: bool = False


# 키 = DB exercises.code 의 소문자. 여기 없는 종목은 «분석할 수 없다» 는 뜻이다(플랭크 등).
RULES: dict[str, ExerciseRule] = {
    "squat": ExerciseRule(StreamingSquatAnalyzer("squat"),
                          scores_sync=True, counts_rejected=True, detects_form_defects=True),
    "lunge": ExerciseRule(StreamingLungeAnalyzer()),
    # ⚠️ 문턱 셋은 Claude 선택(사용자 미확정)이고 실제 푸시업 영상으로 확인하지 않았다. 그래서 DB 에서 꺼 둔다(V67).
    # 근거와 켜는 순서: docs/decisions/push-up-repetition-counting.md
    "push_up": ExerciseRule(StreamingAngleCycleAnalyzer(AngleCycle(
        joints=(("LEFT_SHOULDER", "LEFT_ELBOW", "LEFT_WRIST"), ("RIGHT_SHOULDER", "RIGHT_ELBOW", "RIGHT_WRIST")),
        flexed_angle=100, extended_angle=150, max_torso_slope=45))),
}

# 종목 코드를 안 보내는 구버전 Spring 용. 시드 id(V2__seed_master_data.sql) — 새 종목은 여기 넣지 않는다.
_LEGACY_ID_TO_TYPE: dict[int, str] = {1: "squat", 2: "lunge"}


def resolve_exercise_type(exercise_id: int, exercise_code: str = "") -> str | None:
    """Spring 이 준 종목 코드(없으면 id)로 규칙 키를 찾는다. 분석할 수 없으면 `None`.

    코드가 왔는데 규칙이 없으면 id 로 되돌아가지 않는다 — 다른 종목의 분석기가 도는 길이 된다.
    """
    exercise_type = exercise_code.strip().lower() if exercise_code.strip() else _LEGACY_ID_TO_TYPE.get(exercise_id)
    return exercise_type if exercise_type in RULES else None


def get_rule(exercise_type: str) -> ExerciseRule | None:
    return RULES.get(exercise_type)


def supported_exercise_types() -> list[str]:
    """분석 가능한 종목 — 로그용."""
    return sorted(RULES)
