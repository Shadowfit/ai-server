"""회차 묶음이 Spring 까지 갔는지 세션마다 기억한다 — 완료 통보에 실어 «어디서 빠졌나» 를 가르는 데 쓴다(#1454).

보낸 회차는 지우고, 못 보낸 회차만 마지막 결과와 함께 남긴다. 그래서 정상 세션은 메모리를 거의 쓰지 않는다.
결정: docs/decisions/session-delivery-counts.md
"""

from __future__ import annotations

import threading
from collections import OrderedDict

# 완료 통보 없이 사라진 세션(방치 정리)의 기록이 쌓이지 않게 하는 상한. 한 프로세스가 동시에 맡는 세션보다 넉넉하다.
MAX_SESSIONS = 1000


class RepDelivery:
    def __init__(self, max_sessions: int = MAX_SESSIONS) -> None:
        self._max = max_sessions
        self._lock = threading.Lock()
        self._sessions: OrderedDict[int, dict[int, bool]] = OrderedDict()  # 세션 → {회차: Spring 이 답했는가}

    def made(self, session_id: int, rep_number: int) -> None:
        """회차 묶음을 보내기 직전. 결과가 오기 전까지는 «답 없음» 이다."""
        with self._lock:
            self._sessions.setdefault(session_id, {})[rep_number] = False
            self._sessions.move_to_end(session_id)
            while len(self._sessions) > self._max:
                self._sessions.popitem(last=False)

    def delivered(self, session_id: int, rep_number: int) -> None:
        with self._lock:
            self._sessions.get(session_id, {}).pop(rep_number, None)

    def failed(self, session_id: int, rep_number: int, answered: bool) -> None:
        """한 번의 시도가 실패했다. 다시 보내면 마지막 결과로 바뀐다."""
        with self._lock:
            reps = self._sessions.get(session_id)
            if reps is not None and rep_number in reps:
                reps[rep_number] = answered

    def no_answer(self, session_id: int) -> list[int]:
        """Spring 의 답을 받지 못한 회차. 오류라도 답이 온 회차는 뺀다 — 거기까지는 간 것이다."""
        with self._lock:
            return sorted(r for r, answered in self._sessions.get(session_id, {}).items() if not answered)

    def forget(self, session_id: int) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)


rep_delivery = RepDelivery()
