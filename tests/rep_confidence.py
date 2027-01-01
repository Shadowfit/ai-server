"""믿을 수 있는 정도를 나타낼 후보 값이 낮을수록 횟수가 실제로 더 틀리는지 잰다 (#1426).

  cd ai-server
  python -m tests.rep_confidence                    표 출력
  python -m tests.rep_confidence --out result.json  원자료 저장

자료와 정답은 `rep_accuracy.py` 와 같다. 판정 코드는 바꾸지 않고 좌표만 읽는다. 정답이 영상별 «횟수» 뿐이라
회차별 자세 점수가 맞는지는 볼 수 없다 — 틀린 자세 영상(#1304)이 있어야 한다.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from app.core.squat_counter import SquatThresholds
from tests import landmark_noise as noise
from tests import rep_accuracy as ra

# 한쪽 다리에서 판정이 읽는 관절: 어깨 · 골반 · 무릎 · 발목(app/core/squat_counter.py observe_squat).
CHAINS = ((11, 23, 25, 27), (12, 24, 26, 28))
SEED = 1426
DRAWS = 4000


def _leg_visibility(c: noise.Clip) -> np.ndarray:
    """장마다 «더 잘 보이는 다리에서 가장 흐린 관절» 의 값. 카운터가 그 장을 쓸지 정하는 값과 같다. 사람이 없으면 0."""
    best = np.max([c.vis[:, chain].min(axis=1) for chain in CHAINS], axis=0)
    return np.where(c.found, best, 0.0)


def _far_leg_visibility(c: noise.Clip) -> np.ndarray:
    worst = np.min([c.vis[:, chain].min(axis=1) for chain in CHAINS], axis=0)
    return np.where(c.found, worst, 0.0)


def _steadiness(c: noise.Clip) -> float:
    """이어진 세 장에서 가운데 장이 앞뒤의 평균에서 벗어난 거리(몸통 길이 단위)의 중앙값에 음수를 붙인 것.

    실제 움직임의 가속도도 섞인다. 장 간격이 넓을수록 커지므로 표본 속도가 같은 영상끼리만 견준다.
    """
    ok = c.found[:-2] & c.found[1:-1] & c.found[2:]
    p = c.xy[:, [23, 24, 25, 26, 27, 28]] * np.array([c.aspect, 1.0])
    off = np.linalg.norm(p[1:-1] - (p[:-2] + p[2:]) / 2, axis=-1)[ok]
    return -float(np.median(off)) / c.torso() if len(off) else -math.inf


def _side_on(c: noise.Clip) -> float:
    """옆을 볼수록 크다: 1 - 어깨 너비 / 몸통 길이(중앙값). 정면이나 뒤면 어깨가 넓게 보인다."""
    p = c.xy[c.found]
    width = np.abs(p[:, 11, 0] - p[:, 12, 0]) * c.aspect
    return 1 - float(np.median(width)) / c.torso()


# 모두 «클수록 믿을 만하다» 로 방향을 맞췄다.
SIGNALS: dict[str, tuple[str, Callable[[noise.Clip], float]]] = {
    "used": ("판정에 쓸 수 있는 장의 비율", lambda c: float((_leg_visibility(c) >= SquatThresholds().visibility).mean())),
    "near_low": ("잘 보이는 다리의 선명도(하위 10%)", lambda c: float(np.percentile(_leg_visibility(c), 10))),
    "far_mid": ("안 보이는 쪽 다리의 선명도(중앙값)", lambda c: float(np.median(_far_leg_visibility(c)))),
    "found": ("사람을 찾은 장의 비율", lambda c: float(c.found.mean())),
    "steady": ("관절이 흔들리지 않는 정도", _steadiness),
    "side_on": ("옆을 본 정도", _side_on),
}


def auc(good: Sequence[float], bad: Sequence[float]) -> float:
    """맞은 영상 하나와 틀린 영상 하나를 뽑았을 때 맞은 쪽의 값이 더 클 확률. 0.5 면 관계가 없다."""
    g, b = np.asarray(good)[:, None], np.asarray(bad)[None, :]
    return float((g > b).mean() + (g == b).mean() / 2)


def auc_interval(values: Sequence[float], right: Sequence[bool]) -> tuple[float, float]:
    """95% 구간. 맞은 영상과 틀린 영상을 각각 다시 뽑는다."""
    v, ok = np.asarray(values), np.asarray(right)
    rng = np.random.default_rng(SEED)
    good, bad = (rng.choice(part, (DRAWS, len(part))) for part in (v[ok], v[~ok]))
    g, b = good[:, :, None], bad[:, None, :]
    low, high = np.percentile((g > b).mean(axis=(1, 2)) + (g == b).mean(axis=(1, 2)) / 2, [2.5, 97.5])
    return float(low), float(high)


def coverage(values: Sequence[float], right: Sequence[bool]) -> list[dict]:
    """값이 낮은 영상부터 미뤘을 때: 미룬 비율과 남은 영상의 정확도. 값이 같은 영상은 함께 미룬다."""
    v, ok = np.asarray(values), np.asarray(right)
    return [{"cut": float(cut), "deferred": float((v < cut).mean()), "accuracy": float(ok[v >= cut].mean())}
            for cut in np.unique(v)]


def _row(job: tuple[str, str]) -> dict:
    name, rate = job
    case = next(c for c in ra.load_cases() if c.clip == name)
    used = noise.pick_rate(case, rate)
    clip = noise.load(case, used)
    with noise.quick() as frames:  # 실제 API 와 횟수가 같은지는 `landmark_noise.py --check` 가 대조한다
        counted, _ = noise.run(clip, frames)
    return {"clip": case.clip, "set": case.split, "view": case.view, "supported": case.supported, "rate": used,
            "truth": case.truth, "counted": counted, **{key: fn(clip) for key, (_, fn) in SIGNALS.items()}}


def table(rows: Sequence[dict], title: str) -> tuple[list[str], dict]:
    right = [r["counted"] == r["truth"] for r in rows]
    lines = [f"### {title}", "", f"영상 {len(rows)}개 중 {sum(right)}개 정확", ""]
    if len(set(right)) < 2:
        return [*lines, "맞은 영상과 틀린 영상이 모두 있어야 견줄 수 있다.", ""], {}
    lines += ["| 후보 값 | 구분하는 힘 (95% 구간) |", "|---|---:|"]
    out = {}
    for key, (name, _) in SIGNALS.items():
        values = [r[key] for r in rows]
        low, high = auc_interval(values, right)
        out[key] = {"auc": auc([v for v, ok in zip(values, right) if ok], [v for v, ok in zip(values, right) if not ok]),
                    "interval": [low, high], "coverage": coverage(values, right)}
        lines.append(f"| {name} | {out[key]['auc']:.2f} ({low:.2f}~{high:.2f}) |")
    return [*lines, ""], out


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    result: dict = {"provenance": ra.provenance(), "rates": {}}
    jobs = [(c.clip, str(r)) for r in ra.RATES for c in ra.load_cases()]
    with ProcessPoolExecutor(2) as pool:
        measured = list(pool.map(_row, jobs))
    size = len(ra.load_cases())
    for i, rate in enumerate(str(r) for r in ra.RATES):
        rows = measured[i * size:(i + 1) * size]
        over = sum(r["counted"] > r["truth"] for r in rows)
        under = sum(r["counted"] < r["truth"] for r in rows)
        print(f"## 초당 {rate}장 — 덜 센 영상 {under}개, 더 센 영상 {over}개\n")
        result["rates"][rate] = {"rows": rows, "under": under, "over": over, "groups": {}}
        groups = {"전체": rows, "촬영 안내를 따른 영상": [r for r in rows if r["supported"]],
                  "개발용": [r for r in rows if r["set"] == "dev"], "평가용": [r for r in rows if r["set"] == "eval"]}
        for title, chosen in groups.items():
            lines, out = table(chosen, title)
            print("\n".join(lines))
            result["rates"][rate]["groups"][title] = out
    if args.out:
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
