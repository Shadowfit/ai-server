"""푸시업 영상을 앱과 같은 규칙으로 재생하고, 사람이 센 횟수와 비교한다.

python scripts/evaluate_push_up.py clip.mp4 --expected 10 [--trace out.csv]
초당 15·5·2장으로 한 번씩 센다(앱 목표 · 느린 폰 · 지원하는 가장 느린 폰). 관절은 한 번만 뽑는다. 영상은 밖으로 나가지 않는다.
팔꿈치 각도의 최소·최대를 같이 보여 준다 — 문턱(analyzer_registry 의 push_up)을 정할 때 쓴다.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from app.core.analyzer_registry import get_rule
from app.core.mediapipe_detector import PoseDetector
from app.grpc.session_state import SessionState

RATES = (15, 5, 2)
MAX_SIDE = 960  # 4K 영상도 빨리 돌게 줄인다. 관절 모델은 어차피 256px 로 줄여 본다.


def extract(path: Path):
    """(초, 관절 목록, 화면 비율) — 초당 15장."""
    video = cv2.VideoCapture(str(path))
    fps = video.get(cv2.CAP_PROP_FPS)
    if not video.isOpened() or not fps > 0:
        raise SystemExit(f"영상을 읽지 못했다: {path}")
    detector, frames, index, due = PoseDetector(), [], 0, 0.0
    try:
        while video.grab():
            t, index = index / fps, index + 1
            if t + 1e-9 < due:
                continue
            due += 1 / RATES[0]
            ok, image = video.retrieve()
            if not ok:
                break
            h, w = image.shape[:2]
            scale = min(1.0, MAX_SIDE / max(h, w))
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
            frames.append((t, detector.detect(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)) or [], w / h))
    finally:
        video.release()
        detector.close()
    return frames


def count(frames, rate: int):
    analyzer = get_rule("push_up").analyzer
    state, rows, due = SessionState(0, 0, exercise_type="push_up"), [], 0.0
    for t, landmarks, aspect in frames:
        if t + 1e-9 < due:
            continue
        due = t + 1 / rate - 1e-3
        angles = analyzer.process_frame(state, landmarks, timestamp_sec=t, image_aspect_ratio=aspect)[0]
        slope = analyzer._torso_slope(landmarks, aspect)
        rows.append((round(t, 3), round(sum(angles) / len(angles), 1) if angles else None,
                     round(slope, 1) if slope is not None else None, state.rep_count))
    return state.rep_count, rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--expected", type=int, help="사람이 센 횟수")
    parser.add_argument("--trace", type=Path, help="초당 15장 판의 시각·팔꿈치 각도·몸통 기울기·횟수 CSV")
    args = parser.parse_args()
    frames = extract(args.video)
    runs = {rate: count(frames, rate) for rate in RATES}
    rows = runs[RATES[0]][1]
    if args.trace:
        with args.trace.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([("time_sec", "elbow_deg", "torso_slope_deg", "reps"), *rows])
    elbows = [r[1] for r in rows if r[1] is not None]
    slopes = [r[2] for r in rows if r[2] is not None]
    print(json.dumps({
        "video": args.video.name, "expected": args.expected,
        "reps_by_fps": {rate: n for rate, (n, _) in runs.items()},
        "frames": len(rows), "frames_without_arm": len(rows) - len(elbows),
        "elbow_min_max": [min(elbows), max(elbows)] if elbows else None,
        "torso_slope_min_max": [min(slopes), max(slopes)] if slopes else None,
    }, ensure_ascii=False, indent=2))
    return 0 if args.expected is None or all(n == args.expected for n, _ in runs.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
