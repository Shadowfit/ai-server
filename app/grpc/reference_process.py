"""기준 영상 추출을 **자식 프로세스**로 돌리는 쪽 (2026-12-24).

실시간 워커가 부르고, 여기서는 프로세스를 띄워 기다리기만 한다. 실제 추출은 `app/core/reference_extraction.py`.
얻는 것: 워커가 MediaPipe 를 안 올린다 · 추출이 워커의 GIL 을 안 잡는다 · 추출이 죽어도 라이브 세션은 산다 ·
끝나면 메모리가 통째로 돌아온다.
"""

from __future__ import annotations

import contextlib
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import exercise_pb2
from app.config import settings
from app.core.reference_extraction import ReferenceExtractionError
from app.grpc.correlation import get_correlation_id

try:
    import fcntl
except ImportError:  # Windows 로컬 개발 — 워커가 하나라 잠글 상대가 없다
    fcntl = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[2]
_LOCK_PATH = os.path.join(tempfile.gettempdir(), "shadowfit-reference-extraction.lock")

REFERENCE_MSG_TIMEOUT = "영상 처리가 너무 오래 걸려 멈췄어요. 더 짧은 영상을 올려주세요."
REFERENCE_MSG_CRASHED = "영상을 처리하던 프로그램이 멈췄어요. 잠시 뒤 다시 시도하고, 반복되면 더 짧은 영상을 올려주세요."


@contextlib.contextmanager
def _one_at_a_time():
    """컨테이너 안에서 추출은 한 번에 하나. Spring 이 운동 id 로 워커를 고르므로 워커 둘이 동시에 받을 수 있다.

    파일 잠금이라 잡은 워커가 죽으면 커널이 풀어 준다. 기다리는 시간은 추출 상한에 넣지 않는다.
    """
    if fcntl is None:
        yield
        return
    with open(_LOCK_PATH, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _yield_to_live_sessions(pid: int) -> None:
    """자식이 실시간 워커에 양보하게 한다. 리눅스가 아니거나 실패해도 추출은 그대로 진행한다.

    Claude 선택(사용자 미확정): nice 10 · oom_score_adj 1000. 측정해서 고른 값이 아니라 방향만 정한 것이다 —
    CPU 가 모자라면 추출이 늦어지고, 메모리가 모자라면 워커가 아니라 추출이 먼저 죽는다.
    """
    with contextlib.suppress(OSError, AttributeError):
        os.setpriority(os.PRIO_PROCESS, pid, 10)
    with contextlib.suppress(OSError):
        Path(f"/proc/{pid}/oom_score_adj").write_text("1000")


def extract_in_child_process(path: str) -> list:
    """영상 경로 → 기준 좌표 목록. 실패는 관리자에게 보여줄 문구를 담은 `ReferenceExtractionError` 로 올린다."""
    with _one_at_a_time(), tempfile.TemporaryDirectory(prefix="shadowfit-ref-") as tmp:
        result_path = os.path.join(tmp, "result.pb")
        child = subprocess.Popen(
            [sys.executable, "-m", "app.core.reference_extraction", os.path.abspath(path), result_path],
            cwd=_ROOT,
            env={**os.environ, "SHADOWFIT_CORRELATION_ID": get_correlation_id()},
        )
        _yield_to_live_sessions(child.pid)
        try:
            code = child.wait(timeout=settings.REFERENCE_EXTRACT_TIMEOUT_SEC)
        except subprocess.TimeoutExpired:
            logger.error("[#192] 기준 추출이 %.0f초를 넘겨 멈춘다 (%s)", settings.REFERENCE_EXTRACT_TIMEOUT_SEC, path)
            raise ReferenceExtractionError(REFERENCE_MSG_TIMEOUT) from None
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
        if code != 0 or not os.path.isfile(result_path):
            # 음수 코드 = 신호로 죽음(-9 면 메모리 부족으로 커널이 죽였을 가능성을 먼저 볼 것)
            logger.error("[#192] 기준 추출 프로세스가 비정상 종료했다 (code=%s, %s)", code, path)
            raise ReferenceExtractionError(REFERENCE_MSG_CRASHED)
        result = exercise_pb2.ExtractRequest.FromString(Path(result_path).read_bytes())
    if result.error_message:
        raise ReferenceExtractionError(result.error_message)
    return list(result.extracted_poses)
