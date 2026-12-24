"""좌표 처리 시간 — 두 버전의 코드를 번갈아 돌려 «몇 배 걸리나» 를 본다.

  cd ai-server
  python tests/frame_time.py --base <비교할 저장소의 ai-server> [--head <지금 ai-server>]

GitHub 러너는 매번 속도가 달라 ms 로는 판정할 수 없다. 그래서 같은 러너에서 main 과 PR 을 한 판씩 번갈아 재고 비율만 쓴다.
재는 길은 앱과 같다: `POST /pose/frames` 의 처리 함수에 5장씩 묶어 보낸다(본문 검증·각도·횟수·싱크로율까지, Spring 전송은 막는다).
사진에서 관절을 찾는 일은 폰이 하므로 여기 없다. 관리자가 올리는 기준 영상 추출(MediaPipe)은 재지 않는다.

자료와 이 스크립트는 양쪽 모두 지금 것을 쓰고 `app` 만 갈아 끼운다.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXERCISES = {"squat": "스쿼트", "lunge": "런지"}
# Claude 선택(사용자 미확정): 30% 는 후보 문서 §3-3 의 제안값. 러너에서 흔들리는 폭을 본 뒤 정한다.
WARN_RATIO = 1.3
# Claude 선택(사용자 미확정): 전체가 1분 안에 끝나는 판 수.
ROUNDS = 15
# 한 판에 쓰는 좌표 장수의 하한. 정확도 검사용 영상이 늘어도 측정 시간은 그대로이게 한다. Claude 선택(사용자 미확정).
FRAMES_PER_RUN = 800


def _child(root: Path) -> int:
    """한 버전을 불러 두고, 표준 입력으로 종목 이름을 받을 때마다 한 판 돌려 CPU 초를 돌려준다."""
    reply, sys.stdout = sys.stdout, sys.stderr  # 앱이 찍는 글이 답에 섞이지 않게
    sys.path[0] = str(root)
    spec = importlib.util.spec_from_file_location("rep_accuracy_for_timing", HERE / "rep_accuracy.py")
    rep = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = rep
    spec.loader.exec_module(rep)

    import app
    if Path(app.__file__).resolve().parent != (root / "app").resolve():
        raise RuntimeError(f"다른 곳의 app 을 불렀다: {app.__file__}")

    cases, frames = [], 0
    for case in rep.load_cases():
        if rep.rates(case) == ("원본",):
            continue  # 초당 15장 기록만 — 앱이 보내는 속도
        cases.append(case)
        frames += rep.frame_count(case, str(rep.RATES[0]))
        if frames >= FRAMES_PER_RUN:
            break
    reference = rep.reference_from(cases[0])

    def run(exercise: str) -> float:
        started = time.process_time()
        for case in cases:
            rep.count_reps(case, str(rep.RATES[0]), exercise, reference if exercise == "squat" else ())
        return time.process_time() - started

    for exercise in EXERCISES:
        run(exercise)  # 첫 판은 파일 읽기·캐시 채우기가 섞인다
    print(json.dumps({"frames": frames}), file=reply, flush=True)
    for line in sys.stdin:
        print(json.dumps(run(line.strip())), file=reply, flush=True)
    return 0


class _Version:
    def __init__(self, root: Path):
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
        # numpy 가 여러 코어를 쓰면 CPU 시간이 흔들린다.
        env.update({k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
        self.process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--child", str(root)], cwd=root,
                                        env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                        encoding="utf-8")

    def _read(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("측정 프로세스가 끝났다 — 위 오류를 볼 것")
        return json.loads(line)

    def ready(self) -> int:
        return self._read()["frames"]

    def run(self, exercise: str) -> float:
        self.process.stdin.write(exercise + "\n")
        self.process.stdin.flush()
        return self._read()

    def close(self) -> None:
        self.process.stdin.close()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()


def measure(base: Path, head: Path, rounds: int) -> tuple[int, dict[str, list[tuple[float, float]]]]:
    """종목마다 (base 초, head 초) 짝 목록. 먼저 도는 쪽을 판마다 바꾼다 — 러너가 점점 느려져도 한쪽만 손해 보지 않게."""
    versions: list[_Version] = []
    try:
        for root in (base, head):
            versions.append(_Version(root))
        before, after = versions
        before.ready()
        frames = after.ready()
        pairs: dict[str, list[tuple[float, float]]] = {e: [] for e in EXERCISES}
        for i in range(rounds):
            for exercise, rows in pairs.items():
                if i % 2:
                    h = after.run(exercise)
                    b = before.run(exercise)
                else:
                    b = before.run(exercise)
                    h = after.run(exercise)
                rows.append((b, h))
        return frames, pairs
    finally:
        for version in versions:
            version.close()


def ratio(rows: list[tuple[float, float]]) -> float:
    """짝마다 비율을 내고 가운데 값을 쓴다 — 다른 일이 끼어 튄 몇 판에 끌려가지 않는다."""
    return statistics.median(h / b for b, h in rows)


def report(frames: int, pairs: dict[str, list[tuple[float, float]]]) -> tuple[str, list[str]]:
    """(요약 표, 기준을 넘은 종목의 경고 글)"""
    lines = ["## AI 좌표 처리 시간", "", "| 종목 | main | 이 PR | 비율 | 짝별 비율(최소~최대) |", "|---|---:|---:|---:|---:|"]
    slow = []
    for exercise, rows in pairs.items():
        r = ratio(rows)
        each = [h / b for b, h in rows]
        before, after = (statistics.median(v) * 1000 / frames for v in zip(*rows))
        name = EXERCISES[exercise]
        mark = f"**{r:.2f}배**" if r > WARN_RATIO else f"{r:.2f}배"
        lines.append(f"| {name} | {before:.3f}ms | {after:.3f}ms | {mark} | {min(each):.2f}~{max(each):.2f} |")
        if r > WARN_RATIO:
            slow.append(f"{name} 좌표 처리가 main 보다 {r:.2f}배 걸린다(기준 {WARN_RATIO}배)")
    lines += ["", f"좌표 한 장에 드는 CPU 시간. {frames}장을 {len(next(iter(pairs.values())))}번씩 번갈아 쟀다. "
                  "ms 는 러너마다 다르니 비율만 본다."]
    return "\n".join(lines), slow


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="main 과 PR 의 좌표 처리 시간을 비율로 비교한다")
    parser.add_argument("--child", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--head", type=Path, default=HERE.parent)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    args = parser.parse_args()
    if args.child:
        return _child(args.child.resolve())
    if not args.base:
        parser.error("--base 가 필요하다")
    try:
        text, slow = report(*measure(args.base.resolve(), args.head.resolve(), args.rounds))
    except RuntimeError as e:
        # 측정이 쓰는 안쪽 함수가 바뀌면 옛 코드에서는 못 돈다. 속도와 무관하므로 PR 을 막지 않는다.
        print(f"## AI 좌표 처리 시간\n\n비교하지 못했다: {e}")
        print("::warning title=AI 처리 시간::main 과 비교하지 못했다 — 실행 기록을 볼 것", file=sys.stderr)
        return 0
    print(text)
    for message in slow:
        print(f"::warning title=AI 처리 시간::{message}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
