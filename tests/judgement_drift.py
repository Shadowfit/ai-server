"""판정이 나빠졌을 때 정답 없이 알아챌 수 있는지 잰다 (#1429).

  python -m tests.judgement_drift --out drift.json

1. 녹화한 좌표를 망가뜨려 실제 처리 함수에 넣고, 운영 DB 에 남는 값(횟수, 미인정, 판정한 프레임, 점수)을 얻는다.
2. 그 값으로 가상의 회원들이 매일 운동하는 상황을 만들어 백엔드의 규칙(JudgementDriftMonitor)과 같은 식으로 날마다 비교한다.
3. 망가뜨린 것마다 며칠 만에 잡는지, 정상일 때 몇 번 잘못 울리는지 센다.

영상 20개로 만든 가상의 회원이다. 실제 회원이 얼마나 다양한지는 알 수 없다.
"""
from __future__ import annotations

import argparse
import json
import zlib
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np

from app.grpc.exercise_servicer import _complete_kwargs
from tests import landmark_noise as ln
from tests import rep_accuracy as ra

# ── 규칙 — 백엔드 JudgementDriftMonitor 와 같은 값이다 (시험 JudgementDriftMonitorTest 가 같은 예를 본다) ──
RECENT_DAYS, BASE_DAYS = 7, 28
MIN_MEMBERS = 20
Z = 3.0
MIN_CHANGE = {"zero_reps": .10, "rejected": .10, "unjudged": .10, "reps": .20, "score": 5.0}
SIGNALS = tuple(MIN_CHANGE)
RELATIVE = {"reps"}  # 기준 평균에 대한 비율로 보는 신호

TRIALS = 4
DAYS = 120
SEED = 1429


def signals(reps: int, rejected: int, received: int, judged: int, score: float) -> list[float | None]:
    """한 세션의 신호. 셀 수 없는 것은 None."""
    tried = reps + rejected
    return [float(reps == 0), rejected / tried if tried else None, 1 - judged / received if received else None,
            float(reps), score if tried else None]


def drifted(recent: np.ndarray, base: np.ndarray, signal: str, z: float = Z) -> bool:
    """회원별 평균끼리 비교한다 — 한 사람이 여러 번 운동해도 한 사람으로 센다."""
    a, b = recent[~np.isnan(recent)], base[~np.isnan(base)]
    if min(len(a), len(b)) < MIN_MEMBERS:
        return False
    change = abs(a.mean() - b.mean())
    need = MIN_CHANGE[signal] * (abs(b.mean()) if signal in RELATIVE else 1)
    return bool(change >= need and change >= z * np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))


# ── 망가뜨리기 ───────────────────────────────────────────────────────────

def _joints(order: Callable[[np.ndarray], np.ndarray]) -> Callable[[ln.Clip, np.random.Generator], ln.Clip]:
    def apply(c: ln.Clip, _rng: np.random.Generator) -> ln.Clip:
        idx = order(np.arange(33))
        c.xy, c.vis = c.xy[:, idx], c.vis[:, idx]
        return c
    return apply


def _mirror(c: ln.Clip, _rng: np.random.Generator) -> ln.Clip:
    c.xy[..., 0] = 1 - c.xy[..., 0]
    return c


def _rotate(c: ln.Clip, _rng: np.random.Generator) -> ln.Clip:
    c.xy = np.stack([c.xy[..., 1], 1 - c.xy[..., 0]], axis=-1)
    return c


def _half(c: ln.Clip, _rng: np.random.Generator) -> ln.Clip:
    return c.keep(np.arange(len(c.t)) % 2 == 0)


def _dim(c: ln.Clip, _rng: np.random.Generator) -> ln.Clip:
    c.vis = c.vis * .7
    return c


def _same(c: ln.Clip, _rng: np.random.Generator) -> ln.Clip:
    return c


def _noise(fault: str, size: float) -> Callable[[ln.Clip, np.random.Generator], ln.Clip]:
    return lambda c, rng: ln.FAULTS[fault].apply(c, size, rng)


BREAKS: dict[str, tuple[str, Callable[[ln.Clip, np.random.Generator], ln.Clip]]] = {
    "none": ("정상", _same),
    "shift_joints": ("관절 순서가 한 칸 밀림", _joints(lambda i: np.roll(i, 1))),
    "swap_sides": ("관절 번호의 왼쪽과 오른쪽이 바뀜", _joints(lambda i: np.where(i < 11, i, np.where(i % 2, i + 1, i - 1)))),
    "mirror": ("화면이 좌우로 뒤집힘", _mirror),
    "rotate": ("화면이 90도 돌아감", _rotate),
    "half_rate": ("초당 장수가 절반", _half),
    "low_visibility": ("보임 점수가 30% 낮게 나옴", _dim),
    "jitter_4": ("떨림 4%", _noise("jitter", .04)),
    "jitter_12": ("떨림 12%", _noise("jitter", .12)),
    "bias_24": ("한쪽으로 치우침 24%", _noise("bias", .24)),
    "lose_20": ("사람을 20% 놓침", _noise("lose_person", .2)),
    "hide_20": ("두 발목이 20% 가려짐", _noise("hide_blink", .2)),
}


def outcomes(name: str) -> tuple[str, dict[str, list[list[float | None]]]]:
    """영상 하나를 망가뜨린 방법마다 실제 처리 함수에 넣어 얻은 세션별 신호."""
    case = next(c for c in ra.load_cases() if c.clip == name)
    reference = ra.reference_from(next(c for c in ra.load_cases() if c.clip == "side_01"))
    clip = ln.load(case, ln.pick_rate(case, "15"))
    out: dict[str, list] = {}
    for key, (_, apply) in BREAKS.items():
        out[key] = []
        for trial in range(TRIALS):
            rng = np.random.default_rng([SEED, zlib.crc32(name.encode()), trial])
            # 같은 영상을 그대로 되풀이하면 회원이 모두 똑같이 움직인다 — 늘 조금씩 흔든다.
            c = apply(ln.jitter(clip.copy(), .01, rng), rng)
            lm = np.concatenate([c.xy, np.zeros((*c.vis.shape, 1)), c.vis[..., None]], axis=-1).tolist()
            rec = {"aspect": c.aspect, "frames": [{"t": t, "lm": p if ok else None}
                                                  for t, p, ok in zip(c.t.tolist(), lm, c.found.tolist())]}
            with mock.patch.object(ra, "_recording", return_value=rec):
                state, _events = ra.replay_state(case, "원본", reference=reference)
            made = _complete_kwargs(state)
            out[key].append(signals(state.rep_count, state.rejected_count, made["frames"][0], made["frames"][1],
                                    made["avg_sync_rate"]))
    return name, out


# ── 가상의 회원 ──────────────────────────────────────────────────────────

def _member_means(value: np.ndarray, member: np.ndarray, size: int) -> np.ndarray:
    ok = ~np.isnan(value)
    n = np.bincount(member[ok], minlength=size)
    with np.errstate(invalid="ignore"):
        return np.bincount(member[ok], value[ok], size) / np.where(n, n, np.nan)


def live(table: np.ndarray, broken: np.ndarray | None, members: int, share: float, rng: np.random.Generator,
         grow: float = 0.0, skew: np.ndarray | None = None, z: float = Z) -> dict[str, int | None]:
    """날마다 비교해 신호별로 처음 울린 날(고장 난 날부터 센 값, 정상이면 재기 시작한 날부터). 안 울리면 None.

    회원마다 자주 쓰는 촬영 상황(영상) 하나가 있고, 운동하는 날에는 80% 그 상황, 20% 아무 상황이다. 하루에 운동할 확률은 3/7.
    share: 고장이 난 휴대폰을 쓰는 회원의 비율. grow·skew: 중간에 새로 들어온 회원의 비율과 그들의 촬영 상황.
    """
    clips, trials = table.shape[:2]
    home = rng.integers(0, clips, members)
    hit = rng.random(members) < share
    start = BASE_DAYS + RECENT_DAYS  # 이날부터 고장. 그 전 35일은 정상이다
    joined = np.where(rng.random(members) < grow, start, 0)
    if skew is not None:
        home = np.where(joined > 0, rng.choice(skew, members), home)
    day, member = np.nonzero(rng.random((DAYS, members)) < 3 / 7)
    keep = day >= joined[member]
    day, member = day[keep], member[keep]
    clip = np.where(rng.random(len(day)) < .8, home[member], rng.integers(0, clips, len(day)))
    trial = rng.integers(0, trials, len(day))
    value = table[clip, trial]
    if broken is not None:
        bad = hit[member] & (day >= start)
        value = np.where(bad[:, None], broken[clip, trial], value)
    first: dict[str, int | None] = dict.fromkeys(SIGNALS)
    for today in range(start, DAYS):
        recent = (day >= today - RECENT_DAYS) & (day < today)
        base = (day >= today - RECENT_DAYS - BASE_DAYS) & (day < today - RECENT_DAYS)
        for i, s in enumerate(SIGNALS):
            if first[s] is None and drifted(_member_means(value[recent, i], member[recent], members),
                                            _member_means(value[base, i], member[base], members), s, z):
                first[s] = today - start
    return first


def _simulate(job: tuple) -> dict:
    title, key, members, share, runs, table, broken, extra = job
    rng = np.random.default_rng([SEED, zlib.crc32(title.encode()), members, int(share * 100)])
    seen = [live(table, broken, members, share, rng, **extra) for _ in range(runs)]
    # 7일이 다 바뀔 때까지(2주) 잡아야 잡은 것으로 센다. 정상 자료는 85일 안에 한 번이라도 울리면 잘못 울린 것이다.
    limit = 14 if broken is not None else DAYS
    any_day = [min((d for d in f.values() if d is not None), default=None) for f in seen]
    caught = [d for d in any_day if d is not None and d <= limit]
    return {"break": key, "title": title, "members": members, "share": share, "runs": runs, "z": extra.get("z", Z), "fired": len(caught) / runs,
            "median_day": float(np.median(caught)) if caught else None,
            "by_signal": {s: sum(f[s] is not None and f[s] <= limit for f in seen) / runs for s in SIGNALS}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--members", type=int, nargs="+", default=[30, 100, 300])
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    cases = ra.load_cases()
    with ProcessPoolExecutor(a.workers) as pool:
        raw = dict(pool.map(outcomes, [c.clip for c in cases]))
        tables = {k: np.array([[[np.nan if v is None else v for v in s] for s in raw[c.clip][k]] for c in cases]) for k in BREAKS}
        hard = np.array([i for i, c in enumerate(cases) if not c.supported])
        jobs = [(BREAKS[k][0], k, m, share, a.runs, tables["none"], tables[k], {})
                for k in BREAKS if k != "none" for m in a.members for share in (1.0, .3)]
        jobs += [(title, "none", m, 0.0, a.runs * 3, tables["none"], None, extra) for m in a.members for title, extra in (
            ("정상", {}), ("회원 절반이 새로 들어옴", {"grow": .5}),
            ("회원 절반이 새로 들어오고 모두 안내와 다른 방향으로 찍음", {"grow": .5, "skew": hard}))]
        # 기준 배수를 바꾸면 얼마나 더 잡고 얼마나 더 잘못 울리는지. 배수마다 같은 난수를 쓴다.
        jobs += [(BREAKS[k][0], k, m, share, a.runs * (3 if k == "none" else 1), tables["none"], None if k == "none" else tables[k], {"z": z})
                 for z in (2.5, 3.5, 4.0) for m in (30, 100) for k, share in (
                     ("none", 0.0), ("half_rate", 1.0), ("bias_24", 1.0), ("jitter_4", 1.0), ("shift_joints", .3), ("hide_20", .3))]
        rows = list(pool.map(_simulate, jobs))
    print("| 망가뜨린 것 | " + " | ".join(SIGNALS) + " |\n|---" + "|---:" * len(SIGNALS) + "|")
    for k, (title, _) in BREAKS.items():
        print(f"| {title} | " + " | ".join(f"{np.nanmean(tables[k][..., i]):.2f}" for i in range(len(SIGNALS))) + " |")
    print("\n| 배수 | 상황 | 회원 | 고장 난 비율 | 울림 | 걸린 날(중앙값) | " + " | ".join(SIGNALS) + " |\n|---" + "|---:" * (5 + len(SIGNALS)) + "|")
    for r in rows:
        print(f"| {r['z']} | {r['title']} | {r['members']} | {r['share']:.0%} | {r['fired']:.0%} | {r['median_day']} | "
              + " | ".join(f"{r['by_signal'][s]:.0%}" for s in SIGNALS) + " |")
    if a.out:
        a.out.write_text(json.dumps({"seed": SEED, "runs": a.runs, "outcomes": raw, "rows": rows}, ensure_ascii=False,
                                    separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
