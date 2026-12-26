"""판정 규칙 이름과, 판정 코드를 고치고 버전 올리기를 잊지 않게 하는 지문 검사 (docs/decisions/judgement-rule-version.md).

지문은 주석·문서 문자열·줄 배치를 뺀 코드의 해시다. 코드가 바뀌면 여기서 멈추고 사람이 고른다.

- 같은 좌표에 다른 결과가 나올 수 있다 → app/core/rule_version.py 의 RULE_VERSION 을 올리고 지문을 갱신
- 결과가 같다(이름 바꾸기·정리) → 지문만 갱신

갱신: cd ai-server && python -m tests.test_rule_version
"""
import ast
import contextvars
import hashlib
import json
from pathlib import Path
from unittest import mock

import exercise_pb2
import pytest

from app.config import Settings
from app.core.rule_version import RULE_VERSION, judgement_rule
from app.grpc import exercise_servicer as servicer_mod
from app.grpc.session_state import SessionState, SessionStateRegistry

_ROOT = Path(__file__).resolve().parents[1]
_SAVED = Path(__file__).parent / "fixtures" / "judgement_rule.json"

# 좌표가 들어와 횟수·점수·교정 알림이 되기까지 지나는 파일. 기준 좌표를 만드는 코드(reference_*)는 넣지 않는다 — 결과가 DB 에
# 저장된 뒤 쓰여서, 코드를 고쳐도 다시 추출하기 전에는 판정이 안 바뀐다.
_FILES = (
    "app/api/endpoints/frame_common.py",
    "app/api/endpoints/pose_frames.py",
    "app/core/analyzer_registry.py",
    "app/core/angle_calculator.py",
    "app/core/angle_cycle_analyzer.py",
    "app/core/dtw_calculator.py",
    "app/core/form_checks.py",
    "app/core/lunge_analyzer.py",
    "app/core/pose_filter.py",
    "app/core/squat_analyzer.py",
    "app/core/squat_counter.py",
    "app/core/stance.py",
    "app/utils/constants.py",
)

# 세션 상태 파일은 대부분 판정과 무관해, 채점할 프레임을 고르는 회차 버퍼만 본다.
_PARTS = {"app/grpc/session_state.py": ("REP_BUFFER_WINDOW_SEC", "REP_BUFFER_MAX_FRAMES", "RepFrameBuffer")}

# 점수 계산(dtw_calculator)이 읽는 설정의 기본값. 배포 환경변수로 덮으면 여기서는 안 보인다.
_SETTINGS = ("DTW_WINDOW_SIZE", "SYNC_RATE_TAU_DEG")


def _fingerprint(source: str, names: tuple[str, ...] = ()) -> str:
    """names 를 주면 그 이름의 최상위 상수·클래스만 본다."""
    tree = ast.parse(source)
    if names:
        found = {}
        for node in tree.body:
            name = node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else getattr(node, "name", None)
            if name in names:
                found[name] = node
        assert set(found) == set(names), f"이름이 바뀌었거나 없어졌다: {set(names) - set(found)}"
        tree.body = [found[n] for n in names]
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and ast.get_docstring(node) is not None:
            node.body = node.body[1:]
    return hashlib.sha256(ast.unparse(tree).encode()).hexdigest()[:16]


def _current() -> dict:
    # 파일마다 한 줄로 둔다 — 서로 다른 파일을 고친 PR 끼리 부딪히지 않는다.
    return {"version": RULE_VERSION, "settings": {k: Settings.model_fields[k].default for k in _SETTINGS},
            "files": {f: _fingerprint((_ROOT / f).read_text(encoding="utf-8"), _PARTS.get(f, ())) for f in (*_FILES, *_PARTS)}}


def test_판정_코드가_바뀌면_버전을_올릴지_정해야_한다():
    saved, now = json.loads(_SAVED.read_text(encoding="utf-8")), _current()
    changed = [f for f in now["files"] if saved["files"].get(f) != now["files"][f]]
    assert saved == now, (
        f"판정 코드가 바뀌었다: {changed or '버전이나 설정 기본값'}. 같은 좌표에 다른 결과가 나올 수 있으면 app/core/rule_version.py 의 "
        "RULE_VERSION 을 올린다. 그다음 `python -m tests.test_rule_version` 으로 지문을 갱신한다.")


def test_지문은_주석과_문서_문자열을_무시하고_값_변경은_잡는다():
    base = 'LIMIT = 35.0\ndef f(x):\n    return x > LIMIT\n'
    same = '"""설명"""\n# 주석\nLIMIT = 35.0\n\n\ndef f(x):\n    """문서"""\n    return x > LIMIT  # 끝\n'
    assert _fingerprint(base) == _fingerprint(same)
    assert _fingerprint(base) != _fingerprint(base.replace("35.0", "36.0"))
    # 이름을 고르면 그 밖의 변경은 무시한다.
    assert _fingerprint(base, ("LIMIT",)) == _fingerprint(base.replace("x > LIMIT", "x"), ("LIMIT",))
    assert _fingerprint(base, ("LIMIT",)) != _fingerprint(base.replace("35.0", "36.0"), ("LIMIT",))


@pytest.mark.parametrize("good,warn,expected", [(80.0, 60.0, "80-60"), (82.5, 55.25, "82.5-55.25"), (100.0, 0.01, "100-0.01")])
def test_이름은_버전과_적용한_기준값이다(good, warn, expected):
    assert judgement_rule(good, warn) == f"{RULE_VERSION}-{expected}"


def test_완료_통보가_세션에_적용한_규칙을_넘긴다():
    state = SessionState(session_id=1, exercise_id=1, sync_good_threshold=85.0, sync_warn_threshold=55.0)
    with mock.patch.object(servicer_mod, "spring_client") as client, \
            mock.patch("app.api.endpoints.frame_common.flush_pending_feedback"):
        contextvars.copy_context().run(servicer_mod._send_complete_analysis, state)
    assert client.report_complete_analysis.call_args.kwargs["judgement_rule"] == f"{RULE_VERSION}-85-55"


@pytest.mark.parametrize("reps,rejected,known", [(0, 0, True), (3, 0, False), (0, 1, False)])
def test_앞_회차가_있는데_상태를_새로_만들면_규칙은_모름이다(reps, rejected, known):
    """앞 회차를 어떤 코드와 기준으로 판정했는지 새 상태는 알 수 없다. 살아 있던 상태는 다시 불러도 그대로다."""
    request = exercise_pb2.ReattachRequest(
        session_id=987001, exercise_id=1, initial_rep_count=reps, initial_rejected_count=rejected)
    registry = SessionStateRegistry()
    with mock.patch.object(servicer_mod, "get_registry", return_value=registry), \
            mock.patch.object(servicer_mod, "_parse_reference_poses", return_value=[[90.0] * 8]):
        assert servicer_mod.ExerciseServicer().ReattachAnalysis(request, mock.Mock()).success
        state = registry.get(987001)
        assert state.judged_by_one_rule is known
        state.judged_by_one_rule = True
        assert servicer_mod.ExerciseServicer().ReattachAnalysis(request, mock.Mock()).already_active
        assert state.judged_by_one_rule is True


def test_모르는_규칙은_빈_문자열로_보낸다():
    state = SessionState(session_id=1, exercise_id=1, judged_by_one_rule=False)
    with mock.patch.object(servicer_mod, "spring_client") as client, \
            mock.patch("app.api.endpoints.frame_common.flush_pending_feedback"):
        contextvars.copy_context().run(servicer_mod._send_complete_analysis, state)
    assert client.report_complete_analysis.call_args.kwargs["judgement_rule"] == ""


if __name__ == "__main__":
    _SAVED.write_text(json.dumps(_current(), indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"갱신: {_SAVED}")
