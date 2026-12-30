"""휴대폰용 시제품(counter.mjs)과 서버 판정을 같은 좌표로 비교한다 (#1480).

  cd ai-server
  python -m scripts.device_counter.compare      어긋난 판이 있으면 종료 코드 1

자료는 횟수 정확도 검사와 같은 영상 20개다(tests/fixtures/rep_accuracy). 원본에 더해 좌표를 일부러 망가뜨린 판도 돌린다 —
깨끗한 좌표만으로는 «추적이 끊긴 뒤 다시 준비» 같은 드문 갈래를 지나지 않는다. 사건은 종류·시각·이유·안내 문구까지 맞춰 본다.
"""
from __future__ import annotations

import json
import random
import statistics
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest import mock

from tests import rep_accuracy as ra

HERE = Path(__file__).resolve().parent
# 초당 15장은 장수가 많아 한 번씩, 느린 속도는 세 번씩 망가뜨린다 — 전체가 1분 안에 끝나게.
SEEDS = {"15": 1}
WORKERS = 3
Frames = list[dict]


def _noise(frames: Frames, rng: random.Random) -> Frames:
    """관절마다 조금씩 떨린다(화면의 1%)."""
    return [{**f, "lm": f["lm"] and [[x + rng.gauss(0, 0.01), y + rng.gauss(0, 0.01), z, v] for x, y, z, v in f["lm"]]}
            for f in frames]


def _lost_person(frames: Frames, rng: random.Random) -> Frames:
    """20장에 한 장꼴로 사람을 못 찾는다."""
    return [{**f, "lm": None if rng.random() < 0.05 else f["lm"]} for f in frames]


def _hidden_joint(frames: Frames, rng: random.Random) -> Frames:
    """장마다 10% 확률로 왼쪽이나 오른쪽 발목이 흐려진다."""
    out = []
    for f in frames:
        lm = f["lm"]
        if lm and rng.random() < 0.1:
            i = rng.choice((27, 28))
            lm = [*lm[:i], [*lm[i][:3], 0.2], *lm[i + 1:]]
        out.append({**f, "lm": lm})
    return out


def _gaps(frames: Frames, rng: random.Random) -> Frames:
    """장의 30% 가 빠진다."""
    return [f for f in frames if rng.random() >= 0.3] or frames[:1]


def _jump(frames: Frames, rng: random.Random) -> Frames:
    """중간부터 사람이 옆으로 크게 옮겨 간다."""
    at = rng.randrange(len(frames))
    return [{**f, "lm": f["lm"] and [[x * 0.5 + (0.45 if i >= at else 0), y, z, v] for x, y, z, v in f["lm"]]}
            for i, f in enumerate(frames)]


BROKEN = {"떨림": _noise, "사람 놓침": _lost_person, "발목 가림": _hidden_joint, "장 빠짐": _gaps, "옆으로 이동": _jump}


def _within_limits(frames: Frames) -> Frames:
    """서버가 받는 좌표 범위(-0.5~1.5) 안으로 자른다."""
    return [{**f, "lm": f["lm"] and [[min(1.5, max(-0.5, x)), min(1.5, max(-0.5, y)), z, v] for x, y, z, v in f["lm"]]}
            for f in frames]


def _server(run: tuple[ra.Case, str, str, float, Frames]) -> list[dict]:
    case, _, _, aspect, frames = run
    recording = {"aspect": aspect, "frames": [{"t": f["t_ms"] / 1000, "lm": f["lm"]} for f in frames]}
    with mock.patch.object(ra, "_recording", return_value=recording):
        _, events = ra.replay(case, "원본")
    return [_key(e.model_dump()) for e in events]


def _key(event: dict) -> dict:
    # 회차의 message 는 싱크로율에서 나온다 — 시제품이 옮기지 않은 부분이다.
    names = {"COACHING": ("message",), "REJECTED": ("reason", "rep_count"), "REP_COMPLETED": ("rep_count",)}[event["type"]]
    return {"t_ms": event["t_ms"], "type": event["type"], **{n: event[n] for n in names}}


def _runs() -> list[tuple[ra.Case, str, str, float, Frames]]:
    runs = []
    for case in ra.load_cases():
        rec = ra._recording(case.path)
        for rate in ra.rates(case):
            clean = [{"t_ms": round(f["t"] * 1000), "lm": f["lm"]} for f in ra._sample(rec["frames"], rate)]
            runs.append((case, rate, "그대로", rec["aspect"], clean))
            for name, break_frames in BROKEN.items():
                for seed in range(SEEDS.get(rate, 3)):
                    rng = random.Random(f"{case.clip}/{rate}/{name}/{seed}")
                    runs.append((case, rate, name, rec["aspect"], _within_limits(break_frames(clean, rng))))
    return runs


def _batch_wait(server: list[dict], frames: Frames) -> list[int]:
    """사건이 난 장에서 그 묶음의 마지막 장까지 기다린 시간(ms). 휴대폰에서 세면 없어진다."""
    index = {f["t_ms"]: i for i, f in enumerate(frames)}
    last = len(frames) - 1
    return [frames[min(last, index[e["t_ms"]] // ra.BATCH * ra.BATCH + ra.BATCH - 1)]["t_ms"] - e["t_ms"]
            for e in server if e["type"] == "REP_COMPLETED"]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    started = time.monotonic()
    runs = _runs()
    payload = json.dumps([{"aspect": aspect, "frames": frames} for *_, aspect, frames in runs])
    done = subprocess.run(["node", str(HERE / "run.mjs")], input=payload, capture_output=True, text=True,
                          encoding="utf-8", check=True)
    phone = json.loads(done.stdout)

    with ProcessPoolExecutor(WORKERS) as pool:
        server = list(pool.map(_server, runs, chunksize=8))

    total, same, kinds, waits = Counter(), Counter(), Counter(), []
    mismatches = []
    for (case, rate, name, _, frames), want, got in zip(runs, server, phone["events"], strict=True):
        total[name] += 1
        kinds.update(e["type"] + (f":{e['reason']}" if "reason" in e else "") for e in want)
        if want == got:
            same[name] += 1
        else:
            first = next(((w, g) for w, g in zip(want, got) if w != g), (want[len(got):][:1], got[len(want):][:1]))
            mismatches.append(f"- {case.clip} · {rate} · {name}: 서버 {first[0]} / 시제품 {first[1]}")
        if name == "그대로" and rate == "15":
            waits += _batch_wait(want, frames)

    print("| 좌표 | 판 | 사건이 모두 같은 판 |\n|---|---:|---:|")
    for name in total:
        print(f"| {name} | {total[name]} | {same[name]} |")
    print(f"\n서버가 낸 사건: {dict(kinds)}")
    print(f"시제품의 한 장 처리(Node, 이 컴퓨터): {phone['us_per_frame']:.1f}µs, {phone['frames']}장")
    print(f"초당 15장에서 회차가 난 뒤 묶음이 차기를 기다린 시간: 중앙 {statistics.median(waits):.0f}ms, "
          f"최대 {max(waits)}ms ({len(waits)}회)")
    print(f"걸린 시간 {time.monotonic() - started:.0f}초")
    print("\n".join(["", "어긋난 판", *mismatches[:20]] if mismatches else ["", "어긋난 판 없음"]))
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
