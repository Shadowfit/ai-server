"""백엔드가 받았다고 답할 때까지 회차 좌표와 완료 통보를 파일로 남긴다. AI 가 죽거나 재시작해도 다시 보낼 수 있게.

설계와 비교한 안: docs/decisions/ai-result-spool.md. 다시 보내는 일은 지금 있는 재시도(pose_late_retry · spring_client)가 한다 —
이 모듈은 파일을 쓰고, 지우고, 시작할 때 읽기만 한다.

지키는 것:
1. **저장이 실패해도 운동은 멈추지 않는다.** 던지지 않고 None 을 돌려준다. 그 건은 예전처럼 메모리로만 보낸다.
2. **fsync 를 하지 않는다**(Claude 선택, 사용자 미확정 — 회차마다 소리가 늦어진다). 프로세스·컨테이너가 죽는 것이 대상이고 그때는 운영체제가 받은 내용이 남는다.
   정전까지 막지는 못한다. 그래서 읽을 때 길이와 CRC 를 확인한다(빈 파일도 protobuf 로는 정상으로 읽힌다).
3. **인증 토큰을 적지 않는다.** 다시 보낼 때 새로 붙인다. 적는 것은 추적 ID 뿐이다.

파일 이름은 `<저장 시각 ns>-<세션>-<종류>` 라 이름순이 곧 시간순이다. 좌표는 `pose`, 완료 통보는 `complete`(세션당 하나, 덮어쓴다).
"""

from __future__ import annotations

import logging
import threading
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

import exercise_pb2
from app.config import settings
from app.observability import metrics

logger = logging.getLogger(__name__)

POSE = "pose"
COMPLETE = "complete"
_TYPES = {POSE: exercise_pb2.PoseDataBatchRequest, COMPLETE: exercise_pb2.SessionCompleteRequest}


@dataclass(frozen=True)
class Saved:
    """시작할 때 읽은 파일 하나."""

    path: Path
    kind: str
    created: float  # 처음 저장한 시각(epoch 초)
    cid: str
    request: object


@dataclass(frozen=True)
class Tail:
    """그 세션이 남긴 마지막 회차 — 이어하기와 종료 요청이 «어디까지 했나» 를 여기서 안다."""

    rep_number: int
    timestamp_sec: float


class ResultSpool:
    """워커 프로세스당 하나. `root` 가 None 이면 꺼진 것이고 모든 함수가 아무 일도 하지 않는다."""

    def __init__(self, root: Path | None, worker_index: int = 0, worker_count: int = 1) -> None:
        self._root = root
        self._worker = worker_index
        self._count = max(1, worker_count)
        self._dir = None if root is None else root / str(worker_index)
        self._lock = threading.Lock()
        self._files: dict[Path, tuple[int, float]] = {}  # 경로 → (크기, 처음 저장한 시각)
        self._bytes = 0
        self._complete: dict[int, Path] = {}
        self._last_ns = 0
        # 재시작으로 되살린 것 — 파일이 지워진 뒤에도 남긴다. Spring 이 저장 직전에 읽은 횟수로 이어하기를 요청할 수 있다.
        self._tails: dict[int, Tail] = {}
        self._stopped: set[int] = set()

    @property
    def enabled(self) -> bool:
        return self._dir is not None

    # ── 저장과 삭제 ───────────────────────────────────────────────────────

    def save_pose(self, session_id: int, request, cid: str) -> Path | None:
        return self._save(session_id, POSE, request, cid)

    def save_complete(self, session_id: int, request, cid: str) -> Path | None:
        return self._save(session_id, COMPLETE, request, cid)

    def remove(self, path: Path | None) -> None:
        if path is None:
            return
        with self._lock:
            size, _ = self._files.pop(path, (0, 0.0))
            self._bytes -= size
            for sid in [s for s, p in self._complete.items() if p == path]:
                del self._complete[sid]
        try:
            path.unlink(missing_ok=True)
        except OSError as e:
            # 못 지우면 다음 시작 때 한 번 더 보낸다. 받는 쪽이 중복을 거르므로 결과는 같다.
            logger.error("[보관] 파일을 지우지 못했다 (%s): %s", path.name, e)

    def remove_complete(self, session_id: int) -> None:
        with self._lock:
            path = self._complete.get(session_id)
        self.remove(path)

    def _save(self, session_id: int, kind: str, request, cid: str) -> Path | None:
        if self._dir is None:
            return None
        try:
            body = request.SerializeToString()
            data = f"{cid} {len(body)} {zlib.crc32(body)}\n".encode() + body
            with self._lock:
                old = self._complete.get(session_id) if kind == COMPLETE else None
                old_size, created = self._files.get(old, (0, time.time())) if old else (0, time.time())
                if self._bytes - old_size + len(data) > settings.POSE_RETRY_MAX_BYTES:
                    raise OSError(f"보관 상한 {settings.POSE_RETRY_MAX_BYTES}바이트를 넘는다")
                if old is None:
                    # 같은 ns 에 둘이 오거나 시계가 뒤로 가도 이름이 겹치거나 순서가 바뀌지 않게
                    self._last_ns = max(time.time_ns(), self._last_ns + 1)
                    path = self._dir / f"{self._last_ns:020d}-{session_id}-{kind}"
                else:
                    path = old
                self._files[path] = (len(data), created)
                self._bytes += len(data) - old_size
                if kind == COMPLETE:
                    self._complete[session_id] = path
            tmp = path.with_name(path.name + ".tmp")
            try:
                tmp.write_bytes(data)
                tmp.replace(path)
            except OSError:
                tmp.unlink(missing_ok=True)
                if old is None:
                    self.remove(path)
                raise
            return path
        except Exception as e:  # noqa: BLE001 — 보관은 덤이다. 여기서 터져 프레임 응답이나 종료 처리가 깨지면 안 된다
            metrics.record_spool("save_failed")
            logger.warning("[보관] 저장 실패 — 메모리로만 보낸다 (session=%s, %s): %s", session_id, kind, e)
            return None

    # ── 시작할 때 ─────────────────────────────────────────────────────────

    def load(self) -> list[Saved]:
        """앞 프로세스가 남긴 파일을 오래된 것부터 돌려준다. 요청을 받기 전에 한 번만 부른다.

        워커 수를 줄이면 주인 없는 폴더가 생긴다 — 번호를 워커 수로 나눈 나머지가 자기인 폴더까지 맡는다.
        """
        if self._root is None or self._dir is None:
            return []
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            probe = self._dir / "probe.tmp"
            probe.write_bytes(b"")
            probe.unlink()
            dirs = [d for d in self._root.iterdir()
                    if d.is_dir() and d.name.isdigit() and int(d.name) % self._count == self._worker]
            paths = sorted((p for d in dirs for p in d.iterdir()), key=lambda p: p.name)
        except OSError as e:
            logger.error("[보관] %s 를 쓸 수 없다 — AI 가 재시작하면 못 보낸 결과를 잃는다: %s", self._dir, e)
            metrics.record_spool("unavailable")
            return []
        found: list[Saved] = []
        for path in paths:
            saved = self._read(path)
            if saved is None:
                continue
            found.append(saved)
            self._remember(saved)
        return found

    def _read(self, path: Path) -> Saved | None:
        try:
            if path.name.endswith(".tmp"):  # 쓰다가 죽은 것 — 이름을 바꾸기 전이라 믿을 수 없다
                raise ValueError("쓰다 만 파일")
            ns, _session, kind = path.name.split("-")
            head, body = path.read_bytes().split(b"\n", 1)
            cid, size, crc = head.decode().split(" ")
            if len(body) != int(size) or zlib.crc32(body) != int(crc):
                raise ValueError("길이나 CRC 가 다르다")
            return Saved(path, kind, int(ns) / 1e9, cid, _TYPES[kind].FromString(body))
        except Exception as e:  # noqa: BLE001 — 파일 하나가 깨져도 나머지는 되살린다
            logger.error("[보관] 읽을 수 없는 파일을 버린다 (%s): %s", path.name, e)
            metrics.record_spool("corrupt")
            self.remove(path)
            return None

    def _remember(self, saved: Saved) -> None:
        request = saved.request
        sid = request.session_id  # type: ignore[attr-defined]
        size = saved.path.stat().st_size
        with self._lock:
            self._files[saved.path] = (size, saved.created)
            self._bytes += size
            if saved.kind == COMPLETE:
                self._complete[sid] = saved.path
                self._stopped.add(sid)
                return
            for p in request.pose_data:  # type: ignore[attr-defined]
                t = self._tails.get(sid, Tail(0, 0.0))
                self._tails[sid] = Tail(max(t.rep_number, p.rep_number), max(t.timestamp_sec, p.timestamp_sec))

    def tail(self, session_id: int) -> Tail | None:
        """재시작 전에 끝낸 마지막 회차. 되살린 좌표가 없으면 None."""
        with self._lock:
            return self._tails.get(session_id)

    def take_over_stop(self, session_id: int) -> Tail | None:
        """세션 상태 없이 온 종료 요청을 한 번만 맡는다. 맡을 것이 없으면 None."""
        with self._lock:
            tail = self._tails.pop(session_id, None)
            if tail is not None:
                self._stopped.add(session_id)
            return tail

    def forget_tail(self, session_id: int) -> None:
        """이어하기로 세션 상태가 다시 생겼다 — 이제 횟수는 그 상태가 안다."""
        with self._lock:
            self._tails.pop(session_id, None)

    def already_stopped(self, session_id: int) -> bool:
        """재시작 전에 종료를 받아 둔(완료 통보를 되살린) 세션인가."""
        with self._lock:
            return session_id in self._stopped

    # ── 지표 ─────────────────────────────────────────────────────────────

    def file_count(self) -> int:
        with self._lock:
            return len(self._files)

    def oldest_age_sec(self) -> float:
        with self._lock:
            created = min((c for _, c in self._files.values()), default=None)
        return 0.0 if created is None else max(0.0, time.time() - created)


def _from_settings() -> ResultSpool:
    root = settings.AI_SPOOL_DIR.strip()
    if root and settings.POSE_RETRY_WINDOW_SEC <= settings.POSE_RETRY_INTERVAL_SEC:
        logger.warning("[보관] 늦은 재시도(POSE_RETRY_WINDOW_SEC)가 꺼져 있어 파일 보관도 끈다 — 되살려도 다시 보낼 줄이 없다")
        root = ""
    return ResultSpool(Path(root) if root else None, settings.AI_WORKER_INDEX, settings.AI_WORKER_COUNT)


_spool: ResultSpool | None = None
_spool_lock = threading.Lock()


def get_spool() -> ResultSpool:
    """프로세스당 하나."""
    global _spool
    if _spool is None:
        with _spool_lock:
            if _spool is None:
                _spool = _from_settings()
    return _spool


def set_spool(spool: ResultSpool | None) -> None:
    """시험용 — None 이면 다음 호출 때 설정으로 새로 만든다."""
    global _spool
    _spool = spool
