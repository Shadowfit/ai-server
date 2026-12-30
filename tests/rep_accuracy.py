"""횟수 정확도 — 사람이 센 정답과 지금 판정을 비교한다.

  cd ai-server
  python -m tests.rep_accuracy            표를 출력하고, 기준(baseline.json)보다 나빠졌으면 종료 코드 1
  python -m tests.rep_accuracy --update   지금 횟수를 새 기준으로 저장
  python -m tests.rep_accuracy --against origin/main   그 커밋과 달라진 영상만 맨 위에 따로 보여 준다
  python -m tests.rep_accuracy --out report.json       버전과 영상별 횟수를 저장
  python -m tests.rep_accuracy --verify report.json    저장해 둔 보고서와 같은 숫자가 나오는지 본다
  python -m tests.rep_accuracy --results results.csv   scripts/accuracy_report.py 가 읽는 AI 결과(횟수만)
  python -m tests.rep_accuracy --new-data "이유"       영상·정답을 바꾼 뒤 자료 버전을 올린다

보고서 머리에 자료 버전, 관절 모델, 판정 규칙, 커밋을 적는다. 넷이 같으면 어느 PC 에서나 같은 숫자가 나와야 한다.

`test_recorded_landmarks_regression.py` 는 «횟수가 바뀌었나» 만 본다(정답이 없는 기록). 여기는 정답이 있어서 **나아졌는지
나빠졌는지**를 가린다. 자료는 관절 좌표뿐이다 — 영상은 저장소에 두지 않는다(`fixtures/rep_accuracy/README.md`).

판정은 앱과 같은 길로 한다: `POST /pose/frames` 의 처리 함수에 5장씩 묶어 보낸다. Spring 전송만 막는다.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
from unittest import mock

import numpy as np
from starlette.requests import Request

from app.api.endpoints import frame_common, pose_frames
from app.core.angle_calculator import extract_angles
from app.core.rule_version import RULE_VERSION
from app.grpc import session_sender
from app.grpc.session_state import SessionState, get_registry
from app.models.pose import DeviceFrame, FrameEvent, PoseFramesRequest

DATA = Path(__file__).resolve().parent / "fixtures" / "rep_accuracy"
BASELINE = DATA / "baseline.json"
DATASET = DATA / "dataset.json"
RULE_FINGERPRINT = DATA.parent / "judgement_rule.json"
# 15 = 앱 목표, 5 = 느린 폰, 2 = 지원하는 가장 느린 폰(frontend/lib/devicePose/autoSelect.ts 의 LITE_MIN_FPS).
# Claude 선택(사용자 미확정): 세 점. 15 만 보면 느린 폰에서만 나빠지는 변경을 놓친다.
RATES = (15, 5, 2)
BATCH = 5  # 앱이 묶어 보내는 장수(frontend/lib/devicePose/batcher.ts)
_NONCE = "rep-accuracy"
_SESSION_ID = 98_700


class _InlinePool:
    """전송을 그 자리에서 끝낸다 — 뒤에서 돌면 아래 mock 이 풀린 뒤 진짜 Spring 으로 나간다."""

    def submit(self, fn, *args) -> None:
        fn(*args)


@dataclass(frozen=True)
class Case:
    clip: str
    path: Path
    # 촬영 안내를 따른 영상인가(한 사람·옆이나 45도·편집 없음). 분류 기준은 Claude 선택(사용자 미확정) — 막는 데는 안 쓰고 표만 나눈다.
    supported: bool
    view: str
    truth: int
    # "dev" = 그 영상의 결과를 보고 횟수 세는 기준을 고쳤다. "eval" = 고치는 데 쓴 적이 없다.
    split: str = "eval"
    # 좌표를 뽑은 관절 모델 — «패키지-버전-크기»
    pose_model: str = ""


SPLITS = {"eval": "평가용", "dev": "개발용"}


@lru_cache(maxsize=None)
def load_cases() -> tuple[Case, ...]:
    with (DATA / "cases.csv").open(encoding="utf-8", newline="") as f:
        cases = tuple(Case(r["clip"], (DATA / r["recording"]).resolve(), r["supported"] == "yes", r["view"],
                           int(r["truth"]), r["set"], r["pose_model"]) for r in csv.DictReader(f))
    for c in cases:
        if c.split not in SPLITS:
            raise ValueError(f"{c.clip}: cases.csv 의 set 은 dev 나 eval 이어야 한다 — {c.split!r}")
    return cases


@lru_cache(maxsize=None)
def _recording(path: Path) -> dict:
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


# ── 버전 ─────────────────────────────────────────────────────────────────

def _digest(value: object) -> str:
    """내용의 해시. 줄바꿈·압축 방식이 달라도 같도록 파일이 아니라 읽은 값으로 낸다."""
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def clip_facts(cases: Sequence[Case]) -> dict[str, dict]:
    """횟수 정확도를 정하는 것 전부. `notes` 는 결과에 영향이 없어 넣지 않는다."""
    return {c.clip: {"landmarks": _digest(_recording(c.path)), "pose_model": c.pose_model, "set": c.split,
                     "supported": c.supported, "truth": c.truth, "view": c.view} for c in cases}


def data_changes(before: dict[str, dict], now: dict[str, dict]) -> list[str]:
    names = {"landmarks": "좌표", "pose_model": "관절 모델", "set": "구분", "supported": "촬영 안내", "truth": "정답", "view": "방향"}
    out = [f"{c} 추가" for c in now if c not in before] + [f"{c} 제외" for c in before if c not in now]
    for c in now:
        if c in before:
            out += [f"{c} {names[k]} {before[c].get(k)} → {now[c][k]}" for k in names if before[c].get(k) != now[c][k]]
    return out


def load_dataset() -> dict:
    return json.loads(DATASET.read_text(encoding="utf-8"))


def new_data_version(saved: dict, facts: dict[str, dict], reason: str, today: str) -> dict:
    changes = data_changes(saved["clips"], facts)
    if not changes:
        raise ValueError("자료가 그대로다 — 버전을 올릴 것이 없다")
    entry = {"version": f"d{len(saved['history']) + 1}", "hash": _digest(facts), "date": today, "reason": reason, "changes": changes}
    return {"history": [*saved["history"], entry], "clips": facts}


def _git(*args: str) -> str | None:
    try:
        done = subprocess.run(["git", *args], cwd=DATA, capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.decode("utf-8").strip()


def provenance() -> dict[str, str]:
    facts, latest = clip_facts(load_cases()), load_dataset()["history"][-1]
    known = _digest(facts) == latest["hash"]
    commit = _git("rev-parse", "HEAD") or "모름"
    if _git("status", "--porcelain", "--untracked-files=no"):
        commit += " + 커밋 안 된 변경"
    return {
        "data": f"{latest['version']} ({latest['hash']})" if known else f"버전 없음 ({_digest(facts)}) — {latest['version']} 뒤에 바뀜",
        "pose_model": ", ".join(sorted({c.pose_model for c in load_cases()})),
        "rule": f"{RULE_VERSION} ({_digest(json.loads(RULE_FINGERPRINT.read_text(encoding='utf-8')))})",
        "commit": commit,
    }


PROVENANCE_TITLES = {"data": "자료", "pose_model": "관절 모델", "rule": "판정 규칙", "commit": "커밋"}


def rates(case: Case) -> tuple[str, ...]:
    """이 기록으로 볼 수 있는 표본 속도. 약 3fps 로만 남은 기록은 그대로 한 번만 돌린다."""
    return tuple(str(r) for r in RATES) if _recording(case.path).get("sample_fps", 0) >= RATES[0] else ("원본",)


def _sample(frames: list[dict], rate: str) -> list[dict]:
    if rate == "원본":
        return frames
    step, due, out = 1 / float(rate), float("-inf"), []
    for f in frames:
        if f["t"] >= due - 1e-3:
            out.append(f)
            due = f["t"] + step
    return out


def frame_count(case: Case, rate: str) -> int:
    return len(_sample(_recording(case.path)["frames"], rate))


def reference_from(case: Case, seconds: float = 4.0) -> list[list[float]]:
    """싱크로율 계산을 돌리기 위한 기준 궤적(frame_time.py). 기록 앞부분의 각도라 점수 자체에는 뜻이 없다."""
    rec = _recording(case.path)
    request = [{"t_ms": round(f["t"] * 1000), "lm": f["lm"]} for f in rec["frames"] if f["lm"] and f["t"] < seconds]
    landmarks = [DeviceFrame(**f).landmarks() for f in request]
    return [extract_angles(lm, "squat", rec["aspect"]) for lm in landmarks if lm]


def count_reps(case: Case, rate: str, exercise: str = "squat", reference: Sequence[list[float]] = ()) -> int:
    return replay(case, rate, exercise, reference)[0]


def replay(case: Case, rate: str, exercise: str = "squat",
           reference: Sequence[list[float]] = ()) -> tuple[int, list[FrameEvent]]:
    """센 횟수와 앱에 나간 사건들."""
    state, events = replay_state(case, rate, exercise, reference)
    return state.rep_count, events


def replay_state(case: Case, rate: str, exercise: str = "squat",
                 reference: Sequence[list[float]] = ()) -> tuple[SessionState, list[FrameEvent]]:
    """끝난 세션 상태와 앱에 나간 사건들."""
    rec = _recording(case.path)
    frames = [{"t_ms": round(f["t"] * 1000), "lm": f["lm"]} for f in _sample(rec["frames"], rate)]
    events: list[FrameEvent] = []
    registry = get_registry()
    registry.remove(_SESSION_ID)
    state = registry.create(session_id=_SESSION_ID, exercise_id=1, reference_angles=list(reference), exercise_type=exercise,
                            session_nonce=_NONCE)
    request = Request({"type": "http", "method": "POST", "path": "/api/v1/pose/frames", "headers": []})
    try:
        session_sender.set_session_sender(session_sender.SessionSendQueue(_InlinePool()))
        with mock.patch.object(frame_common.spring_client, "report_pose_data_batch", return_value=True), \
                mock.patch.object(frame_common.spring_client, "send_rejected_attempt"), \
                mock.patch.object(frame_common, "flush_pending_feedback"), \
                mock.patch.object(pose_frames.time, "monotonic") as clock:
            for i in range(0, len(frames), BATCH):
                batch = frames[i:i + BATCH]
                clock.return_value = 1000.0 + batch[-1]["t_ms"] / 1000  # 도착 = 마지막 장을 찍은 때
                response = pose_frames.detect_pose_frames(
                    PoseFramesRequest(session_id=_SESSION_ID, session_nonce=_NONCE, pose_model="blazepose_full",
                                      image_aspect_ratio=rec["aspect"], frames=batch), request)
                if not response.success:
                    raise RuntimeError(f"{case.clip}: 좌표 묶음이 거절됐다 — {response.skip_reason}")
                events += response.events
    finally:
        session_sender.set_session_sender(None)
        registry.remove(_SESSION_ID)
    return state, events


def measure() -> dict[str, dict[str, int]]:
    return {c.clip: {r: count_reps(c, r) for r in rates(c)} for c in load_cases()}


def verdict(truth: int, before: int, now: int) -> str:
    """같음 · 나아짐 · 나빠짐. 오차 크기가 같은데 횟수가 바뀐 것(덜 셈 ↔ 더 셈)은 사람이 봐야 하므로 나빠짐으로 둔다."""
    if now == before:
        return "같음"
    return "나아짐" if abs(now - truth) < abs(before - truth) else "나빠짐"


def compare(now: dict[str, dict[str, int]], base: dict[str, dict[str, int]]) -> list[tuple[Case, str, int, int, str]]:
    return [(c, r, base[c.clip][r], now[c.clip][r], verdict(c.truth, base[c.clip][r], now[c.clip][r]))
            for c in load_cases() for r in rates(c)]


def load_baseline() -> dict[str, dict[str, int]]:
    return json.loads(BASELINE.read_text(encoding="utf-8"))


def score(cases: Sequence[Case], now: dict[str, dict[str, int]]) -> tuple[int, int, int, int]:
    """(영상 수, 판 수, 정확한 판 수, 오차 합). 판 = 영상 하나를 표본 속도 하나로 센 것."""
    runs = [(c.truth, n) for c in cases for n in now[c.clip].values()]
    return len(cases), len(runs), sum(n == t for t, n in runs), sum(abs(n - t) for t, n in runs)


def interval(cases: Sequence[Case], now: dict[str, dict[str, int]]) -> tuple[float, float] | None:
    """정확한 판 비율의 95% 구간. **영상을 단위로** 다시 뽑는다 — 한 영상의 판은 함께 맞거나 틀리기 쉬워 따로 세면 구간이 좁게 나온다."""
    if len(cases) < 2:
        return None
    exact = np.array([sum(n == c.truth for n in now[c.clip].values()) for c in cases])
    runs = np.array([len(now[c.clip]) for c in cases])
    picks = np.random.default_rng(0).integers(0, len(cases), (10_000, len(cases)))
    low, high = np.percentile(exact[picks].sum(axis=1) / runs[picks].sum(axis=1), [2.5, 97.5])
    return float(low), float(high)


def summary(now: dict[str, dict[str, int]]) -> list[str]:
    """개발용을 섞지 않은 평가용 정확도를 따로 낸다."""
    def row(label: str, cases: list[Case]) -> str:
        clips, runs, exact, error = score(cases, now)
        ci = interval(cases, now)
        share = f"{exact / runs:.0%}" + (f" ({ci[0]:.0%}~{ci[1]:.0%})" if ci else "") if runs else "-"
        return f"| {label} | {clips} | {runs} | {exact} | {share} | {error} |"

    head = ["| 구분 | 영상 | 판 | 정확 | 비율 (95% 구간, 영상 단위) | 오차 합 |", "|---|---:|---:|---:|---:|---:|"]
    cases = load_cases()
    lines = head + [row(title, [c for c in cases if c.split == split]) for split, title in SPLITS.items()]
    for split, title in SPLITS.items():
        views = sorted({c.view for c in cases if c.split == split})
        lines += ["", f"**{title} · 촬영 방향별**", "", *head,
                  *(row(v, [c for c in cases if c.split == split and c.view == v]) for v in views)]
    return lines + [""]


def changed_since(ref: str, now: dict[str, dict[str, int]]) -> list[str]:
    """그 커밋이 저장한 기준·자료와 비교해 달라진 영상만. 기준은 시험이 늘 실제 횟수와 같게 지키므로 그 커밋의 결과로 읽는다."""
    base, dataset = _git("show", f"{ref}:./{BASELINE.name}"), _git("show", f"{ref}:./{DATASET.name}")
    lines = [f"**{ref} 와 달라진 영상**", ""]
    if base is None:
        return [*lines, "비교할 기준을 읽지 못했다.", ""]
    before = json.loads(base)
    rows = [f"| {c.clip} | {SPLITS[c.split]} | {r} | {c.truth} | {before.get(c.clip, {}).get(r, '-')} | {n} | "
            f"{verdict(c.truth, before[c.clip][r], n) if r in before.get(c.clip, {}) else '새 판'} |"
            for c in load_cases() for r, n in now[c.clip].items() if before.get(c.clip, {}).get(r) != n]
    rows += [f"| {c} | - | - | - | - | - | 제외 |" for c in before if c not in now]
    if rows:
        lines += ["| 영상 | 구분 | 초당 장수 | 정답 | 전 | 후 | |", "|---|---|---:|---:|---:|---:|---|", *rows]
    else:
        lines.append("횟수가 달라진 영상이 없다.")
    facts = data_changes(json.loads(dataset)["clips"], clip_facts(load_cases())) if dataset else []
    return [*lines, "", *([f"자료가 바뀌었다: {', '.join(facts)}", ""] if facts else [])]


def verify(old: dict, now: dict[str, dict[str, int]], made: dict[str, str]) -> list[str]:
    """예전 보고서와 다른 것. 비어 있으면 같은 숫자가 나온 것이다."""
    clips = [*now, *(c for c in old["counts"] if c not in now)]
    lines = [f"{c}: {old['counts'].get(c, '없음')} → {now.get(c, '없음')}" for c in clips if old["counts"].get(c) != now.get(c)]
    if lines:  # 숫자가 다를 때만 왜 다를 수 있는지 적는다
        lines += [f"{t}: {old['provenance'][k]} → {made[k]}" for k, t in PROVENANCE_TITLES.items() if old["provenance"][k] != made[k]]
    return lines


def write_results(path: Path, now: dict[str, dict[str, int]]) -> None:
    """영상마다 가장 빠른 표본 속도의 횟수 한 줄. 기준 궤적 없이 돌려 회차별 좋음·나쁨은 비운다."""
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["video_id", "ai_total_reps", "rep_no", "ai_rep_label", "ai_sync_rate", "ai_feedback_type", "measured_status"])
        out.writerows([clip, next(iter(counts.values())), "", "", "", "", "ok"] for clip, counts in now.items())


def markdown(now: dict[str, dict[str, int]], base: dict[str, dict[str, int]] | None, made: dict[str, str],
             changed: Sequence[str] = ()) -> str:
    lines = ["## 스쿼트 횟수 정확도", "", *(f"- {t}: {made[k]}" for k, t in PROVENANCE_TITLES.items()), "",
             *changed, *summary(now)]
    for supported, title in ((True, "촬영 안내를 따른 영상"), (False, "안내를 벗어난 영상")):
        rows = [(c, r, now[c.clip][r]) for c in load_cases() if c.supported == supported for r in rates(c)]
        exact = sum(n == c.truth for c, _, n in rows)
        lines += [f"**{title}** — {len(rows)}판 중 {exact}판 정확, 오차 합 {sum(abs(n - c.truth) for c, _, n in rows)}회",
                  "", "| 영상 | 구분 | 방향 | 초당 장수 | 정답 | 지금 | 기준 대비 |", "|---|---|---|---:|---:|---:|---|"]
        for c, r, n in rows:
            before = (base or {}).get(c.clip, {}).get(r)
            change = "새 영상" if before is None else verdict(c.truth, before, n)
            lines.append(f"| {c.clip} | {SPLITS[c.split]} | {c.view} | {r} | {c.truth} | {n} | "
                         f"{change if before in (None, n) else f'**{change}** ({before} → {n})'} |")
        lines.append("")
    lines.append("영상이 적어 «정확도 몇 %» 로 읽지 않는다. 앞뒤 비교용이다.")
    return "\n".join(lines)


def _save(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--update", action="store_true")
    p.add_argument("--against", metavar="REF")
    p.add_argument("--out", type=Path)
    p.add_argument("--verify", type=Path)
    p.add_argument("--results", type=Path)
    p.add_argument("--new-data", metavar="이유")
    args = p.parse_args()

    if args.new_data:
        try:
            dataset = new_data_version(load_dataset(), clip_facts(load_cases()), args.new_data, date.today().isoformat())
        except ValueError as e:
            print(e)
            return 1
        _save(DATASET, dataset)
        print(f"자료 버전 {dataset['history'][-1]['version']}: {', '.join(dataset['history'][-1]['changes'])}\n")

    now, made = measure(), provenance()
    base = load_baseline() if BASELINE.exists() else None
    print(markdown(now, base, made, changed_since(args.against, now) if args.against else ()))
    if args.out:
        _save(args.out, {"provenance": made, "truth": {c.clip: c.truth for c in load_cases()}, "counts": now})
    if args.results:
        write_results(args.results, now)
    if args.verify:
        different = verify(json.loads(args.verify.read_text(encoding="utf-8")), now, made)
        print(f"\n{args.verify} 와 {'다르다' if different else '같은 숫자다'}", *different, sep="\n")
        return 1 if different else 0
    if args.update:
        _save(BASELINE, now)
        print(f"\n기준을 저장했다: {BASELINE}")
        return 0
    return 1 if base is None or now.keys() != base.keys() or any(
        v == "나빠짐" for *_, v in compare(now, base)) else 0


if __name__ == "__main__":
    sys.exit(main())
