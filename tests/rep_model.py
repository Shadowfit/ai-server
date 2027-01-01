"""회차별 자세 분류 모델의 학습 과정 (#1457) — 자료 → 특징 → 학습 → 평가 → 모델 파일을 명령 하나로 만든다.

  cd ai-server
  python -m tests.rep_model --fake-labels --min-score 0.6 --out model.json    라벨 없이 과정만 확인
  python -m tests.rep_model --labels labels.csv --min-score 0.6 --out model.json
  python -m tests.rep_model --fake-labels --min-score 0.6 --verify model.json 같은 모델이 다시 나오는지 본다

🔴 아직 모델을 쓰는 곳은 없다. 틀린 자세 라벨이 모이기 전(#1304)이라 과정만 만들어 두었다. --fake-labels 의 점수는 정확도가 아니다.

각도·보정·평활·회차 나누기를 여기서 다시 계산하지 않는다. 좌표를 앱과 같은 길(`POST /pose/frames` 의 처리 함수)에 넣고,
서비스가 회차를 끝낼 때 쓰는 프레임(finish_rep 에 넘어가는 것)에서만 특징을 뽑는다. 그래서 그 회차가 끝난 뒤의 프레임은 들어올 수 없다.

labels.csv 의 열: clip, rep(1부터), label(0·1), person(같은 사람이면 같은 값 — 이름을 적지 않는다).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

import numpy as np

from app.api.endpoints import pose_frames
from app.core.form_checks import heel_lift
from app.grpc.session_state import PerRepFrame
from tests import rep_accuracy as rep

# 학습 설정. Claude 선택(사용자 미확정): 과정을 확인하는 값이며 성능을 보고 고른 것이 아니다.
CONFIG = {"l2": 0.1, "steps": 500, "learning_rate": 0.5, "eval_share": 0.3}


@dataclass(frozen=True)
class Label:
    value: int
    person: str


@dataclass(frozen=True)
class Row:
    clip: str
    rep: int
    features: dict[str, float]


class NotGoodEnough(Exception):
    """평가 기준에 못 미쳐 모델을 내보내지 않았다."""


# ── 특징 ─────────────────────────────────────────────────────────────────

def rep_features(frames: Sequence[PerRepFrame], aspect: float) -> dict[str, float]:
    """회차 하나의 특징. 서비스가 모아 둔 프레임만 받는다 — 라벨이나 다른 회차는 볼 수 없다."""
    deepest = min(frames, key=lambda f: f.smoothed_knee_angle)
    start, end = frames[0].timestamp_sec, frames[-1].timestamp_sec
    lift = heel_lift(frames, aspect)
    return {
        "min_knee": deepest.smoothed_knee_angle,
        "max_tilt": max(f.torso_tilt_deg or 0.0 for f in frames),
        "heel_lift": lift if lift is not None else 0.0,
        "heel_seen": float(lift is not None),
        "descent_sec": round(deepest.timestamp_sec - start, 3),
        "ascent_sec": round(end - deepest.timestamp_sec, 3),
    }


def rep_frames(case: rep.Case, rate: str) -> list[list[PerRepFrame]]:
    """서비스가 인정한 회차마다 그때 쓴 프레임들."""
    taken: list[list[PerRepFrame]] = []
    original = pose_frames.finish_rep

    def spy(state, event, frames):
        taken.append(list(frames))
        return original(state, event, frames)

    with mock.patch.object(pose_frames, "finish_rep", spy):
        rep.replay_state(case, rate)
    return taken


def build_rows(cases: Sequence[rep.Case]) -> list[Row]:
    rows = []
    for case in cases:
        aspect = rep._recording(case.path)["aspect"]
        for n, frames in enumerate(rep_frames(case, rep.rates(case)[0]), start=1):
            rows.append(Row(case.clip, n, rep_features(frames, aspect)))
    return rows


# ── 라벨 ─────────────────────────────────────────────────────────────────

def read_labels(path: Path) -> dict[tuple[str, int], Label]:
    labels: dict[tuple[str, int], Label] = {}
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            key = (r["clip"], int(r["rep"]))
            if r["label"] not in ("0", "1") or not r["person"].strip():
                raise ValueError(f"{key}: label 은 0 이나 1, person 은 빈칸이 아니어야 한다")
            if key in labels:
                raise ValueError(f"{key}: 같은 회차가 두 번 있다")
            labels[key] = Label(int(r["label"]), r["person"].strip())
    return labels


def fake_labels(rows: Sequence[Row]) -> dict[tuple[str, int], Label]:
    """과정 확인용. «무릎이 중앙값보다 덜 굽었나» 라 특징만 보면 맞힐 수 있다 — 점수가 높아도 뜻이 없다."""
    middle = float(np.median([r.features["min_knee"] for r in rows]))
    return {(r.clip, r.rep): Label(int(r.features["min_knee"] > middle), r.clip) for r in rows}


# ── 학습과 평가 ──────────────────────────────────────────────────────────

def split_people(people: Sequence[str], seed: int) -> set[str]:
    """평가에 쓸 사람들. 회차가 아니라 사람을 나눈다 — 같은 사람이 양쪽에 있으면 결과가 좋게 나온다."""
    names = sorted(set(people))
    if len(names) < 2:
        raise ValueError("사람이 둘 이상이어야 학습용과 평가용을 나눌 수 있다")
    count = min(len(names) - 1, max(1, round(len(names) * CONFIG["eval_share"])))
    return set(np.random.default_rng(seed).permutation(names)[:count].tolist())


def _fit(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """로지스틱 회귀. 0 에서 시작해 정해진 횟수만 돌므로 난수가 없다."""
    weights, bias = np.zeros(x.shape[1]), 0.0
    for _ in range(int(CONFIG["steps"])):
        error = 1 / (1 + np.exp(-(x @ weights + bias))) - y
        weights -= CONFIG["learning_rate"] * (x.T @ error / len(y) + CONFIG["l2"] * weights)
        bias -= CONFIG["learning_rate"] * float(error.mean())
    return weights, bias


def balanced_accuracy(truth: np.ndarray, guess: np.ndarray) -> float:
    """두 라벨의 정답률 평균. 한쪽 라벨이 많아도 «모두 그쪽» 이라고 찍으면 0.5 다."""
    return float(np.mean([(guess[truth == v] == v).mean() for v in (0, 1)]))


def predict(model: dict, features: dict[str, float]) -> int:
    z = model["bias"] + sum(w * (features[n] - m) / s for n, w, m, s in
                            zip(model["features"], model["weights"], model["mean"], model["std"], strict=True))
    return int(z > 0)


def train(rows: Sequence[Row], labels: dict[tuple[str, int], Label], *, seed: int, min_score: float, fake: bool) -> dict:
    """모델 파일의 내용. 평가 점수가 min_score 보다 낮으면 NotGoodEnough."""
    missing = sorted(set(labels) - {(r.clip, r.rep) for r in rows})
    if missing:
        raise ValueError(f"서비스가 세지 않은 회차에 라벨이 있다: {missing}")
    used = [(r, labels[r.clip, r.rep]) for r in rows if (r.clip, r.rep) in labels]
    if not used:
        raise ValueError("라벨이 있는 회차가 없다")
    held_out = split_people([label.person for _, label in used], seed)
    parts = {"train": [u for u in used if u[1].person not in held_out], "eval": [u for u in used if u[1].person in held_out]}
    for name, part in parts.items():
        if {label.value for _, label in part} != {0, 1}:
            raise ValueError(f"{name} 묶음에 라벨 0 과 1 이 모두 있어야 한다")

    names = sorted(used[0][0].features)
    x = np.array([[r.features[n] for n in names] for r, _ in parts["train"]])
    mean, std = x.mean(axis=0), x.std(axis=0)
    std[std < 1e-9] = 1.0
    weights, bias = _fit((x - mean) / std, np.array([label.value for _, label in parts["train"]]))
    # 모델은 반올림한 값으로 저장하고, 평가도 저장될 값으로 한다.
    model = {"features": names, "mean": mean.round(6).tolist(), "std": std.round(6).tolist(),
             "weights": weights.round(6).tolist(), "bias": round(bias, 6)}
    truth = np.array([label.value for _, label in parts["eval"]])
    score = balanced_accuracy(truth, np.array([predict(model, r.features) for r, _ in parts["eval"]]))
    if score < min_score:
        raise NotGoodEnough(f"평가 점수 {score:.3f} < 기준 {min_score:.3f}")
    return {
        "fake_labels": fake,
        "model": model,
        "score": {"balanced_accuracy": round(score, 6), "min_score": min_score,
                  "train_reps": len(parts["train"]), "eval_reps": len(parts["eval"]), "eval_people": sorted(held_out)},
        "made_from": {**rep.provenance(), "config": CONFIG, "seed": seed,
                      "features_hash": rep._digest([[r.clip, r.rep, r.features] for r in rows]),
                      "labels_hash": rep._digest([[*k, v.value, v.person] for k, v in sorted(labels.items())])},
    }


def differences(saved: dict, now: dict) -> list[str]:
    """두 모델 파일에서 다른 칸. 커밋은 달라도 결과가 같으면 되므로 보지 않는다."""
    def flat(value: object, name: str = "") -> dict[str, object]:
        if not isinstance(value, dict):
            return {name: value}
        return {k: v for key, inner in value.items() for k, v in flat(inner, f"{name}.{key}".lstrip(".")).items()}
    a, b = flat(saved), flat(now)
    return [k for k in sorted(a.keys() | b.keys()) if k != "made_from.commit" and a.get(k) != b.get(k)]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="회차별 자세 분류 모델 학습 과정 (#1457)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--labels", type=Path)
    source.add_argument("--fake-labels", action="store_true", help="과정만 확인한다. 점수는 정확도가 아니다")
    parser.add_argument("--min-score", type=float, required=True, help="두 라벨 정답률 평균의 하한. 못 미치면 파일을 만들지 않는다")
    parser.add_argument("--seed", type=int, default=0)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--out", type=Path)
    target.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)

    rows = build_rows(rep.load_cases())
    labels = fake_labels(rows) if args.fake_labels else read_labels(args.labels)
    try:
        result = train(rows, labels, seed=args.seed, min_score=args.min_score, fake=args.fake_labels)
    except NotGoodEnough as e:
        print(f"모델을 만들지 않았다 — {e}", file=sys.stderr)
        return 1
    if args.verify:
        changed = differences(json.loads(args.verify.read_text(encoding="utf-8")), result)
        print(f"다르다: {', '.join(changed)}" if changed else "같은 모델이 나왔다")
        return 1 if changed else 0
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    note = " (가짜 라벨 — 정확도가 아니다)" if args.fake_labels else ""
    print(f"{args.out}: 평가 {result['score']['eval_reps']}회, 점수 {result['score']['balanced_accuracy']:.3f}{note}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    sys.exit(main())
