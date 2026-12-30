"""관절 좌표에 오류를 넣어, 얼마나 커지면 횟수와 자세 판정이 바뀌는지 잰다 (#1459, lab E32).

  cd ai-server
  python -m tests.landmark_noise                    초당 15장(직접 찍은 영상은 원본 약 3장)
  python -m tests.landmark_noise --rate 5           느린 폰
  python -m tests.landmark_noise --out result.json  원자료 저장
  python -m tests.landmark_noise --check            빠른 경로가 실제 API 와 같은지만 확인

한 번에 한 종류만 넣는다. 자료·정답은 `rep_accuracy.py` 와 같다. 판정 코드는 그대로 부르고 Spring 전송·싱크로율·좌표 JSON 만
건너뛴다(`run`). 건너뛰어도 횟수와 자세 결함이 실제 API 처리 함수와 같은지 매번 표본으로 대조한다(`check`).

만든 오류는 실제 오류와 다르다 — 여기서 나온 값을 실제 사용자의 정확도로 읽지 않는다.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import zlib
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from app.api.endpoints import frame_common, pose_frames
from app.core import squat_analyzer, squat_counter
from app.core.form_checks import is_heel_lifted, is_trunk_folded
from app.core.pose_filter import LiveTargetContinuity
from tests import rep_accuracy as ra

SEED = 1459
TRIALS = 20
# 판정이 읽는 관절만 흔든다: 어깨 · 골반 · 무릎 · 발목 · 뒤꿈치 · 발끝(왼쪽, 오른쪽).
JOINTS = (11, 12, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32)
SWAPPED = tuple(i + 1 if i % 2 else i - 1 for i in JOINTS)
LEGS = ((23, 25, 27, 29, 31), (24, 26, 28, 30, 32))
# 이 비율 아래로 떨어진 첫 크기를 «한계» 로 본다. Claude 선택(사용자 미확정).
LIMIT = 0.9


@dataclass
class Clip:
    """t: 초, xy: (장, 33, 2) 정규화 좌표, vis: (장, 33). 사람을 못 찾은 장은 found 가 False 다."""

    t: np.ndarray
    xy: np.ndarray
    vis: np.ndarray
    found: np.ndarray
    aspect: float

    def copy(self) -> Clip:
        return Clip(self.t.copy(), self.xy.copy(), self.vis.copy(), self.found.copy(), self.aspect)

    def keep(self, mask: np.ndarray) -> Clip:
        return Clip(self.t[mask], self.xy[mask], self.vis[mask], self.found[mask], self.aspect)

    def torso(self) -> float:
        """몸통 길이(어깨 중점 ↔ 골반 중점, 화면비 보정)의 중앙값 — 오류 크기의 단위."""
        p = self.xy[self.found]
        d = p[:, [11, 12]].mean(axis=1) - p[:, [23, 24]].mean(axis=1)
        return float(np.median(np.hypot(d[:, 0] * self.aspect, d[:, 1])))


def load(case: ra.Case, rate: str) -> Clip:
    rec = ra._recording(case.path)
    frames = ra._sample(rec["frames"], rate)
    blank = [[0.0] * 4] * 33
    lm = np.array([f["lm"] or blank for f in frames], dtype=float)
    return Clip(np.array([f["t"] for f in frames], dtype=float), lm[..., :2], lm[..., 3],
                np.array([bool(f["lm"]) for f in frames]), rec["aspect"])


# ── 오류 ─────────────────────────────────────────────────────────────────
# 같은 (종류, 영상, 회)에는 크기가 달라도 같은 난수를 쓴다 — 크기만 다른 비교가 되게.

def _shift(c: Clip, offset: np.ndarray) -> Clip:
    """offset: 몸통 길이 단위의 (장 또는 1, 관절, 2). 가로는 화면비로 나눠 정규화 좌표로 되돌린다."""
    c.xy[:, JOINTS] += offset * c.torso() / np.array([c.aspect, 1.0])
    return c


def jitter(c: Clip, size: float, rng: np.random.Generator) -> Clip:
    return _shift(c, size * rng.standard_normal((len(c.t), len(JOINTS), 2)))


def bias(c: Clip, size: float, rng: np.random.Generator) -> Clip:
    turn = rng.uniform(0, 2 * np.pi, len(JOINTS))
    return _shift(c, size * np.stack([np.cos(turn), np.sin(turn)], axis=-1)[None])


def drop(c: Clip, size: float, rng: np.random.Generator) -> Clip:
    return c.keep(rng.random(len(c.t)) >= size)


def _window(c: Clip, seconds: float, rng: np.random.Generator) -> np.ndarray:
    start = c.t[0] + rng.random() * max(c.t[-1] - c.t[0] - seconds, 0.0)
    return (c.t >= start) & (c.t < start + seconds)


def gap(c: Clip, size: float, rng: np.random.Generator) -> Clip:
    return c.keep(~_window(c, size, rng))


def hide_blink(c: Clip, size: float, rng: np.random.Generator) -> Clip:
    c.vis[np.ix_(rng.random(len(c.t)) < size, (27, 28))] = 0.0
    return c


def hide_one_leg(c: Clip, size: float, rng: np.random.Generator) -> Clip:
    leg = LEGS[int(rng.integers(2))]
    c.vis[np.ix_(rng.random(len(c.t)) < size, leg)] = 0.0
    return c


def lose_person(c: Clip, size: float, rng: np.random.Generator) -> Clip:
    c.found &= rng.random(len(c.t)) >= size
    return c


def lose_window(c: Clip, size: float, rng: np.random.Generator) -> Clip:
    c.found &= ~_window(c, size, rng)
    return c


def swap(c: Clip, size: float, rng: np.random.Generator) -> Clip:
    hit = np.flatnonzero(rng.random(len(c.t)) < size)
    for a in (c.xy, c.vis):
        a[np.ix_(hit, JOINTS)] = a[np.ix_(hit, SWAPPED)]
    return c


def clock(c: Clip, size: float, rng: np.random.Generator) -> Clip:
    c.t = np.sort(c.t + size * rng.uniform(-1, 1, len(c.t)))
    c.t -= min(c.t[0], 0.0)
    return c


@dataclass(frozen=True)
class Fault:
    title: str
    unit: str
    scale: float  # 표에 적을 때 곱하는 수
    apply: Callable[[Clip, float, np.random.Generator], Clip]
    sizes: tuple[float, ...]


FAULTS = {
    "jitter": Fault("떨림(장마다 따로)", "몸통 길이의 %", 100, jitter, (.01, .02, .04, .06, .08, .12)),
    "bias": Fault("한쪽으로 치우침(영상 내내)", "몸통 길이의 %", 100, bias, (.02, .04, .08, .12, .16, .24)),
    "drop": Fault("프레임이 띄엄띄엄 빠짐", "빠진 장 %", 100, drop, (.1, .3, .5, .7, .8, .9)),
    "gap": Fault("프레임이 한 번 통째로 빠짐", "초", 1, gap, (.3, .6, 1.0, 1.5, 2.0, 3.0)),
    "hide_blink": Fault("두 발목이 깜빡 가려짐", "가려진 장 %", 100, hide_blink, (.005, .01, .02, .05, .1, .2)),
    "hide_one_leg": Fault("한쪽 다리가 깜빡 가려짐", "가려진 장 %", 100, hide_one_leg, (.01, .05, .1, .2, .5, 1.0)),
    "lose_person": Fault("사람을 깜빡 못 찾음", "못 찾은 장 %", 100, lose_person, (.005, .01, .02, .05, .1, .2)),
    "lose_window": Fault("사람을 한동안 못 찾음", "초", 1, lose_window, (.1, .2, .4, .6, 1.0, 2.0)),
    "swap": Fault("좌우가 깜빡 바뀜", "바뀐 장 %", 100, swap, (.01, .05, .1, .2, .5, 1.0)),
    "clock": Fault("촬영 시각이 들쭉날쭉함", "± ms", 1000, clock, (.02, .05, .1, .2, .4, .8)),
}


# ── 판정 ─────────────────────────────────────────────────────────────────

_ANALYZER = squat_analyzer.StreamingSquatAnalyzer()


@contextmanager
def quick() -> Iterator[dict]:
    """여러 판을 빨리 돌린다 — 싱크로율에만 쓰는 각도를 건너뛰고, 좌표가 똑같은 장은 관측값을 다시 계산하지 않는다."""
    seen: dict = {}  # 좌표 → 장, 장의 번호 → 관측값. 비울 때는 함께 비운다
    observe = squat_counter.observe_squat

    def once(landmarks, aspect_ratio, visibility):
        key = id(landmarks)  # `run` 이 장마다 목록을 frames 에 남겨 두므로 번호가 다시 쓰이지 않는다
        if key not in seen:
            try:
                seen[key] = observe(landmarks, aspect_ratio, visibility)
            except ValueError as e:
                seen[key] = e
        if isinstance(seen[key], ValueError):
            raise ValueError
        return seen[key]

    with mock.patch.object(squat_analyzer, "extract_angles", new=lambda *_: [0.0]), \
            mock.patch.object(squat_counter, "observe_squat", new=once):
        yield seen


def _points(c: Clip, i: int, frames: dict) -> tuple[list, list]:
    key = c.xy[i].tobytes() + c.vis[i].tobytes()
    if key not in frames:
        # 판정이 읽는 관절만 만든다. 연속성 검사가 번호로 꺼내므로 나머지 자리는 비워 둔다.
        xy, vis, lm = c.xy[i].tolist(), c.vis[i].tolist(), [None] * 33
        for j in JOINTS:
            lm[j] = SimpleNamespace(index=j, x=xy[j][0], y=xy[j][1], visibility=vis[j])
        frames[key] = lm, [p for p in lm if p is not None]
    return frames[key]


def run(c: Clip, frames: dict) -> tuple[int, list[str | None]]:
    """(횟수, 회차별 자세 결함). `pose_frames._process_batch` 와 `finish_rep` 에서 판정에 쓰는 부분만 따라간다.

    frames 는 `quick()` 이 준 것 — 같은 영상을 되풀이할 때 장을 다시 만들지 않는다.
    """
    state = SimpleNamespace(squat_counter=None, rep_count=0, rejected_count=0, rep_state=None, frame_index=0,
                            current_rep_frames=[], pending_rejected_attempt=None, previous_smoothed_knee=None,
                            reference_angles=[], first_frame_mono=None, elapsed_offset_sec=0.0)
    state.target_continuity = same_person = LiveTargetContinuity()
    defects: list[str | None] = []
    last = first = None
    for i, t in enumerate(c.t.tolist()):
        t_ms = round(t * 1000)
        if last is not None and t_ms - last < pose_frames.MIN_CAPTURE_GAP_MS:
            continue
        first = t_ms if first is None else first
        last = t_ms
        now = round((t_ms - first) / 1000, 3)
        if not c.found[i]:
            pose_frames._lose_person(_as_state(state), now)
            continue
        lm, seen = _points(c, i, frames)
        if not same_person.check(lm, c.aspect):
            pose_frames._invalidate_attempt(_as_state(state), pose_frames._TARGET_CHANGED_MESSAGE)
            continue
        angles, knee, rep, tilt, _ = _ANALYZER.process_frame(state, seen, timestamp_sec=now, image_aspect_ratio=c.aspect)
        if angles is None:
            continue
        state.current_rep_frames.append(SimpleNamespace(timestamp_sec=now, angles=angles, landmarks=seen,
                                                        smoothed_knee_angle=knee, torso_tilt_deg=tilt))
        if rep is not None:
            defects.append(_defect(state.current_rep_frames, c.aspect))
            state.current_rep_frames.clear()
    return state.rep_count, defects


def _as_state(state: SimpleNamespace) -> SimpleNamespace:
    state.lunge_state = state.cycle_state = None
    return state


def _defect(frames: list, aspect: float) -> str | None:
    """`finish_rep` 이 앱에 돌려주는 유형. 기준 궤적이 없어 싱크로율은 늘 «양호» 아래다 — BACK_BENT 를 매번 본다."""
    if is_trunk_folded(max(f.torso_tilt_deg for f in frames)):
        return "TRUNK_FOLD"
    tilts = [squat_analyzer._torso_tilt_degrees({p.index: p for p in f.landmarks}) for f in frames]
    if sum(tilts) / len(tilts) > frame_common._BACK_BENT_TILT_THRESHOLD:
        return "BACK_BENT"
    return "HEEL_LIFT" if is_heel_lifted(frames, aspect) else None


def run_api(case: ra.Case, c: Clip) -> tuple[int, list[str | None]]:
    """같은 좌표를 실제 API 처리 함수에 넣는다(느리다)."""
    lm = np.concatenate([c.xy, np.zeros((*c.vis.shape, 1)), c.vis[..., None]], axis=-1).tolist()
    rec = {"aspect": c.aspect, "frames": [{"t": t, "lm": p if ok else None}
                                          for t, p, ok in zip(c.t.tolist(), lm, c.found.tolist())]}
    with mock.patch.object(ra, "_recording", return_value=rec):
        count, events = ra.replay(case, "원본")
    return count, [e.feedback_type for e in events if e.type == "REP_COMPLETED"]


def damaged(clip: Clip, name: str, fault: str, size: float, trial: int) -> Clip:
    rng = np.random.default_rng([SEED, zlib.crc32(fault.encode()), zlib.crc32(name.encode()), trial])
    return FAULTS[fault].apply(clip.copy(), size, rng)


# ── 측정 ─────────────────────────────────────────────────────────────────

def pick_rate(case: ra.Case, rate: str) -> str:
    return rate if rate in ra.rates(case) else "원본"


def subjects(rate: str) -> list[ra.Case]:
    """흔들지 않았을 때 정답과 맞는 영상만 쓴다 — 원래 틀리는 영상은 언제 틀리기 시작하는지 볼 수 없다."""
    with quick() as frames:
        return [c for c in ra.load_cases() if run(load(c, pick_rate(c, rate)), frames)[0] == c.truth]


def _measure(job: tuple[str, str, int]) -> tuple[str, dict]:
    """영상 하나를 모든 오류·크기로. 돌려주는 것: 오류 → 크기별 {센 횟수들, 자세 판정이 바뀐 회차, 비교한 회차}."""
    name, rate, trials = job
    case = next(c for c in ra.load_cases() if c.clip == name)
    clip = load(case, pick_rate(case, rate))
    with quick() as frames:
        _, before = run(clip, frames)
        out: dict = {}
        for key, fault in FAULTS.items():
            out[key] = []
            for size in fault.sizes:
                counts, changed, compared = [], 0, 0
                for trial in range(trials):
                    if len(frames) > 4000:  # 떨림처럼 매번 새 좌표가 나오는 오류에서 메모리가 늘지 않게
                        frames.clear()
                    n, after = run(damaged(clip, name, key, size, trial), frames)
                    counts.append(n)
                    if n == case.truth:  # 횟수가 다르면 어느 회차끼리 비교할지 알 수 없다
                        changed += sum(a != b for a, b in zip(before, after))
                        compared += n
                out[key].append({"counts": counts, "form_changed": changed, "form_compared": compared})
    return name, out


def interval(per_clip: Sequence[float], seed: int = SEED) -> tuple[float, float]:
    """95% 구간 — 영상을 다시 뽑는다. 한 영상의 20판은 함께 맞거나 틀리기 쉬워 따로 세지 않는다."""
    a = np.asarray(per_clip)
    picks = np.random.default_rng(seed).integers(0, len(a), (4000, len(a)))
    low, high = np.percentile(a[picks].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def summarize(cases: Sequence[ra.Case], raw: dict) -> dict:
    out = {}
    for key, fault in FAULTS.items():
        rows = []
        for i, size in enumerate(fault.sizes):
            cells = {c.clip: raw[c.clip][key][i] for c in cases}
            right = {c.clip: statistics.mean(n == c.truth for n in cells[c.clip]["counts"]) for c in cases}
            compared = sum(x["form_compared"] for x in cells.values())
            rows.append({
                "size": size, "correct": statistics.mean(right.values()), "interval": interval(list(right.values())),
                "under": statistics.mean(n < c.truth for c in cases for n in cells[c.clip]["counts"]),
                "over": statistics.mean(n > c.truth for c in cases for n in cells[c.clip]["counts"]),
                "form_changed": sum(x["form_changed"] for x in cells.values()) / compared if compared else None,
                "broken": [name for name, r in right.items() if r < 0.5],
            })
        out[key] = {
            "rows": rows,
            "first_error": next((r["size"] for r in rows if r["correct"] < 1), None),
            "limit": next((r["size"] for r in rows if r["correct"] < LIMIT), None),
        }
    return out


def check(cases: Sequence[ra.Case], rate: str, trials: int = 1) -> tuple[int, list[str]]:
    """빠른 경로와 실제 API 의 (횟수, 자세 결함)을 대조한다. 영상마다 원본과, 돌아가며 고른 오류들."""
    wrong, n = [], 0
    for i, case in enumerate(cases):
        clip = load(case, pick_rate(case, rate))
        picks = [(k, FAULTS[k].sizes[(i + j) % 6]) for j, k in enumerate(FAULTS) if (i + j) % 3 == 0]
        for name, c in [("원본", clip)] + [(f"{k} {s} #{t}", damaged(clip, case.clip, k, s, t))
                                         for k, s in picks for t in range(trials)]:
            n += 1
            with quick() as frames:
                run(c, frames)  # 두 번째 판이 기억해 둔 장을 쓰게 해서 그 길도 대조한다
                fast = run(c, frames)
            api = run_api(case, c)
            if fast != api:
                wrong.append(f"{case.clip} {name}: 빠른 경로 {fast}, API {api}")
    return n, wrong


def markdown(cases: Sequence[ra.Case], summary: dict, rate: str, trials: int) -> str:
    def show(fault: Fault, size: float | None) -> str:
        return "끝까지 안 틀림" if size is None else f"{size * fault.scale:g}"

    lines = [f"## 좌표 오류별 한계 — 초당 {rate}장, 영상 {len(cases)}개 × {trials}판", "",
             f"| 오류 | 단위 | 처음 틀린 크기 | 정확한 판이 {LIMIT:.0%} 아래로 떨어진 크기 |", "|---|---|---:|---:|"]
    for key, fault in FAULTS.items():
        s = summary[key]
        lines.append(f"| {fault.title} | {fault.unit} | {show(fault, s['first_error'])} | {show(fault, s['limit'])} |")
    for key, fault in FAULTS.items():
        lines += ["", f"### {fault.title}", "",
                  f"| {fault.unit} | 정확한 판 (95% 구간) | 덜 셈 | 더 셈 | 자세 판정이 바뀐 회차 | 절반 넘게 틀린 영상 |",
                  "|---:|---:|---:|---:|---:|---|"]
        for r in summary[key]["rows"]:
            low, high = r["interval"]
            form = "-" if r["form_changed"] is None else f"{r['form_changed']:.0%}"
            broken = r["broken"]
            lines.append(f"| {show(fault, r['size'])} | {r['correct']:.0%} ({low:.0%}~{high:.0%}) | {r['under']:.0%} | "
                         f"{r['over']:.0%} | {form} | {len(broken)}개{': ' + ', '.join(broken) if 0 < len(broken) <= 4 else ''} |")
    return "\n".join(lines)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--rate", default="15", choices=[str(r) for r in ra.RATES])
    p.add_argument("--trials", type=int, default=TRIALS)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()

    started = time.perf_counter()
    cases = subjects(args.rate)
    n, wrong = check(cases, args.rate)
    print(f"실제 API 와 대조: {n}판 중 {len(wrong)}판 다름", *wrong, sep="\n")
    if wrong or args.check:
        return 1 if wrong else 0

    jobs = [(c.clip, args.rate, args.trials) for c in cases]
    with ProcessPoolExecutor(args.workers) as pool:
        raw = dict(pool.map(_measure, jobs))
    summary = summarize(cases, raw)
    print("", markdown(cases, summary, args.rate, args.trials), sep="\n")
    print(f"\n{time.perf_counter() - started:.0f}초")
    if args.out:
        args.out.write_text(json.dumps(
            {"rate": args.rate, "trials": args.trials, "seed": SEED, "clips": {c.clip: c.truth for c in cases},
             "sizes": {k: f.sizes for k, f in FAULTS.items()}, "summary": summary, "raw": raw},
            ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
