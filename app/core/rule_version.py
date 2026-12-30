"""횟수·자세를 판정하는 규칙의 이름 (2026-12-26, docs/decisions/judgement-rule-version.md).

완료 통보에 실려 세션 행에 남는다. 규칙을 바꾼 뒤 점수나 신고가 달라졌을 때 사용자가 달라진 것인지 규칙이 달라진 것인지 가르는 데 쓴다.

RULE_VERSION 은 **같은 좌표에 다른 결과가 나올 수 있는 변경**을 할 때 올린다(r1 → r2). 판정 코드를 고치고 지문을 갱신하지 않으면
tests/test_rule_version.py 가 실패하므로, 올릴지 말지를 그때 정한다.
"""

RULE_VERSION = "r2"  # r2: 사람·다리를 잠깐 놓쳐도 스쿼트 회차를 버리지 않는다(#1643)


def judgement_rule(sync_good: float, sync_warn: float) -> str:
    """«코드 버전-정석 기준-주의 기준». 기준값은 관리자가 종목마다 바꿀 수 있어 코드 버전만으로는 규칙이 정해지지 않는다."""
    return f"{RULE_VERSION}-{sync_good:g}-{sync_warn:g}"
