"""횟수 정확도 — 사람이 센 정답과 지금 판정을 비교한다.

  cd ai-server
  python -m tests.rep_accuracy            표를 출력하고, 기준(baseline.json)보다 나빠졌으면 종료 코드 1
  python -m tests.rep_accuracy --update   지금 횟수를 새 기준으로 저장

`test_recorded_landmarks_regression.py` 는 «횟수가 바뀌었나» 만 본다(정답이 없는 기록). 여기는 정답이 있어서 **나아졌는지
나빠졌는지**를 가린다. 자료는 관절 좌표뿐이다 — 영상은 저장소에 두지 않는다(`fixtures/rep_accuracy/README.md`).

판정은 앱과 같은 길로 한다: `POST /pose/frames` 의 처리 함수에 5장씩 묶어 보낸다. Spring 전송만 막는다.
"""
from __future__ import annotations

import csv
import gzip
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from unittest import mock

from starlette.requests import Request

from app.api.endpoints import frame_common, pose_frames
from app.core.angle_calculator import extract_angles
from app.grpc import session_sender
from app.grpc.session_state import get_registry
from app.models.pose import DeviceFrame, FrameEvent, PoseFramesRequest

DATA = Path(__file__).resolve().parent / "fixtures" / "rep_accuracy"
BASELINE = DATA / "baseline.json"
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


SPLITS = {"eval": "평가용", "dev": "개발용"}


@lru_cache(maxsize=None)
def load_cases() -> tuple[Case, ...]:
    with (DATA / "cases.csv").open(encoding="utf-8", newline="") as f:
        cases = tuple(Case(r["clip"], (DATA / r["recording"]).resolve(), r["supported"] == "yes", r["view"],
                           int(r["truth"]), r["set"]) for r in csv.DictReader(f))
    for c in cases:
        if c.split not in SPLITS:
            raise ValueError(f"{c.clip}: cases.csv 의 set 은 dev 나 eval 이어야 한다 — {c.split!r}")
    return cases


@lru_cache(maxsize=None)
def _recording(path: Path) -> dict:
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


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
    return state.rep_count, events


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


def summary(now: dict[str, dict[str, int]]) -> list[str]:
    """개발용을 섞지 않은 평가용 정확도를 따로 낸다."""
    def row(label: str, cases: list[Case]) -> str:
        return "| {} | {} | {} | {} | {} |".format(label, *score(cases, now))

    head = ["| 구분 | 영상 | 판 | 정확 | 오차 합 |", "|---|---:|---:|---:|---:|"]
    cases = load_cases()
    lines = head + [row(title, [c for c in cases if c.split == split]) for split, title in SPLITS.items()]
    for split, title in SPLITS.items():
        views = sorted({c.view for c in cases if c.split == split})
        lines += ["", f"**{title} · 촬영 방향별**", "", *head,
                  *(row(v, [c for c in cases if c.split == split and c.view == v]) for v in views)]
    return lines + [""]


def markdown(now: dict[str, dict[str, int]], base: dict[str, dict[str, int]] | None) -> str:
    lines = ["## 스쿼트 횟수 정확도", "", *summary(now)]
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


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    now = measure()
    base = load_baseline() if BASELINE.exists() else None
    print(markdown(now, base))
    if "--update" in sys.argv[1:]:
        BASELINE.write_text(json.dumps(now, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"\n기준을 저장했다: {BASELINE}")
        return 0
    return 1 if base is None or now.keys() != base.keys() or any(
        v == "나빠짐" for *_, v in compare(now, base)) else 0


if __name__ == "__main__":
    sys.exit(main())
