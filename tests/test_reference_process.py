"""기준 영상 추출의 프로세스 분리 (2026-12-24).

무엇을 고정하나:
    1. 실시간 워커(`app.main`)는 MediaPipe·OpenCV 를 import 하지 않는다 — 한 줄만 새도 워커마다 메모리가 다시 든다.
    2. 실패 사유가 진짜 자식 프로세스를 거쳐도 그대로 온다.
    3. 자식이 사유 없이 죽거나 멈추면 관리자용 문구로 바뀐다(예외가 새거나 영영 기다리지 않는다).
"""

from __future__ import annotations

import subprocess
import sys

import pytest

import exercise_pb2
from app.config import settings
from app.core.reference_extraction import REFERENCE_MSG_CANNOT_OPEN, ReferenceExtractionError
from app.grpc import reference_process
from app.grpc.reference_process import REFERENCE_MSG_CRASHED, REFERENCE_MSG_TIMEOUT, extract_in_child_process


def test_실시간_워커는_영상_처리_라이브러리를_올리지_않는다():
    code = "import sys, app.main; print([m for m in ('mediapipe', 'cv2') if m in sys.modules])"
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=reference_process._ROOT, capture_output=True, text=True, timeout=60
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "[]"


def test_실패_사유가_자식_프로세스를_거쳐_온다(tmp_path):
    bad = tmp_path / "not-a-video.mp4"
    bad.write_bytes(b"this is not a video at all")
    with pytest.raises(ReferenceExtractionError) as e:
        extract_in_child_process(str(bad))
    assert e.value.message == REFERENCE_MSG_CANNOT_OPEN


def _replace_child(monkeypatch, code: str) -> None:
    """추출 대신 짧은 파이썬 코드를 돌린다. sys.argv[1] = 결과 파일."""
    real = subprocess.Popen
    monkeypatch.setattr(
        reference_process.subprocess, "Popen",
        lambda args, **kw: real([sys.executable, "-c", code, args[-1]], **kw),
    )


def test_좌표가_순서대로_돌아온다(monkeypatch):
    payload = exercise_pb2.ExtractRequest(extracted_poses=[
        exercise_pb2.PoseDataRequest(timestamp_sec=t, joint_coordinates="[]") for t in (0.0, 0.1)
    ]).SerializeToString()
    _replace_child(monkeypatch, f"import sys; open(sys.argv[1], 'wb').write({payload!r})")
    assert [p.timestamp_sec for p in extract_in_child_process("/v.mp4")] == [0.0, 0.1]


@pytest.mark.parametrize("code", ["import os; os._exit(9)", "pass"])
def test_사유_없이_끝나면_비정상_종료로_알린다(monkeypatch, code):
    _replace_child(monkeypatch, code)
    with pytest.raises(ReferenceExtractionError) as e:
        extract_in_child_process("/v.mp4")
    assert e.value.message == REFERENCE_MSG_CRASHED


def test_멈추면_죽이고_시간_초과로_알린다(monkeypatch):
    monkeypatch.setattr(settings, "REFERENCE_EXTRACT_TIMEOUT_SEC", 0.5)
    _replace_child(monkeypatch, "import time; time.sleep(60)")
    with pytest.raises(ReferenceExtractionError) as e:
        extract_in_child_process("/v.mp4")
    assert e.value.message == REFERENCE_MSG_TIMEOUT
