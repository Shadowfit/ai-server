"""프레임 응답이 **사실을 말하는가** (이슈 #267) — 좌표 경로 `POST /api/v1/pose/frames`.

#196 통주행이 「HTTP 전 구간 200 인데 리포트 전 필드 0」을 정상으로 읽었다. 원인은 status 가
아니라 **«판정에 들어갔는가» 가 응답에 안 담겼다는 것**이다 — 판정에 못 들어간 프레임도
`success=true` 에 `landmarks` 까지 채워 나갔고, 그래서 「검출 30/31」로 세면 멀쩡해 보였다.

사진 경로(`/pose`, 2026-12-20 삭제)는 요청 하나가 프레임 하나라 `success`·`skip_reason` 을 프레임마다 실었다.
좌표 경로는 묶음이라 축이 둘로 갈린다:

- `success=False` + `skip_reason` — **묶음 전체**를 거절했다(세션 없음·미지원 종목). 판정은 0 장이다.
- `skipped[]` — 묶음 안에서 **그 프레임만** 판정에 못 들어갔다(가시성 부족·사람 없음·상한 등). `accepted` 는 판정에
  들어간 장수다.

이 파일이 고정하는 것은 그 계약이다. ⚠️ 재는 것은 응답 계약이지 검출 품질이 아니다.
"""
import unittest

from app.api.endpoints import pose_frames
from app.grpc.session_state import SessionState, get_registry
from app.models.pose import PoseSkipReason

from tests import frames_driver
from tests.test_squat_analyzer import _frame

_STANDING_ANGLE = 172.0

# 33개 랜드마크 전부 visibility 0.01 — 좌표는 서 있는 자세 그대로지만 «가시성 부족» 갈래로 떨어진다.
_INVISIBLE = [
    type(lm)(index=lm.index, x=lm.x, y=lm.y, z=lm.z, visibility=0.01)
    for lm in _frame(_STANDING_ANGLE)
]


class FramesResponseContractTest(unittest.TestCase):
    def _session(self, session_id):
        get_registry().remove(session_id)
        state = get_registry().create(session_nonce=frames_driver.NONCE,
                                      session_id=session_id, exercise_id=1, reference_angles=[])
        self.addCleanup(get_registry().remove, session_id)
        return state

    def _reasons(self, res):
        return [s.reason for s in res.skipped]

    # ── 판정에 들어간 프레임 ────────────────────────────────────────────────

    def test_판정에_들어간_프레임은_accepted_에_세고_사유가_없다(self) -> None:
        self._session(9201)
        res = frames_driver.send(9201, _frame(_STANDING_ANGLE), 0)

        self.assertTrue(res.success)
        self.assertIsNone(res.skip_reason)
        self.assertEqual(res.accepted, 1)
        self.assertEqual(res.skipped, [])

    # ── #267 의 두 자리 ────────────────────────────────────────────────────

    def test_가시성_부족은_판정에_안_들어가고_사유가_붙는다(self) -> None:
        """#196 이 속은 바로 그 자리. 관절은 왔는데 판정은 0 이다."""
        state = self._session(9202)
        res = frames_driver.send(9202, _INVISIBLE, 0)

        self.assertEqual(res.accepted, 0, "판정에 못 들어갔는데 accepted 로 셌다 (#267 재발)")
        self.assertEqual(self._reasons(res), [PoseSkipReason.LOW_VISIBILITY])
        self.assertEqual(state.visibility_skip_count, 1, "세션 요약이 셀 근거가 안 쌓인다")

    def test_정상_드롭과_입력_문제는_사유로_갈린다(self) -> None:
        """«판정에 못 들어감» 한 축으로는 못 가르는 것 — 사유가 존재하는 이유다."""
        state = self._session(9204)
        # 초당 수락 장수 상한이 이미 찬 상태로 만든다(남용 방어, 서버가 «의도적으로» 자른다).
        state.device_window_start_mono = 1000.0
        state.device_window_count = pose_frames.DEVICE_RATE_MAX_FRAMES
        dropped = frames_driver.send(9204, _frame(_STANDING_ANGLE), 0)
        state.device_window_count = 0
        invisible = frames_driver.send(9204, _INVISIBLE, 333)

        self.assertEqual(self._reasons(dropped), [PoseSkipReason.RATE_LIMITED])
        self.assertEqual(self._reasons(invisible), [PoseSkipReason.LOW_VISIBILITY])

    def test_사람_없음은_NO_POSE_다(self) -> None:
        self._session(9207)
        res = frames_driver.send(9207, None, 0)

        self.assertTrue(res.success)
        self.assertEqual(res.accepted, 0)
        self.assertEqual(self._reasons(res), [PoseSkipReason.NO_POSE])

    # ── 묶음 전체 거절 ──────────────────────────────────────────────────────

    def test_세션_미시작은_묶음째_SESSION_NOT_FOUND_다(self) -> None:
        get_registry().remove(9206)
        res = frames_driver.send(9206, _frame(_STANDING_ANGLE), 0)

        self.assertFalse(res.success)
        self.assertEqual(res.skip_reason, PoseSkipReason.SESSION_NOT_FOUND)
        self.assertEqual(res.accepted, 0)

    # ── 계약 자체 ──────────────────────────────────────────────────────────

    def test_success_와_skip_reason_은_같이_움직인다(self) -> None:
        """둘이 어긋나면 축을 나눈 의미가 없다. 의도한 갈래를 실제로 밟았는지부터 고정한다."""
        self._session(9208)
        self._session(9210)
        get_registry().remove(9209)
        cases = [
            frames_driver.send(9208, _frame(_STANDING_ANGLE), 0),  # 판정됨
            frames_driver.send(9210, _INVISIBLE, 0),               # 가시성 부족 — 묶음은 성공, 프레임만 스킵
            frames_driver.send(9209, _frame(_STANDING_ANGLE), 0),  # 세션 없음 — 묶음째 거절
        ]
        self.assertEqual(
            [(c.skip_reason, self._reasons(c)) for c in cases],
            [(None, []), (None, [PoseSkipReason.LOW_VISIBILITY]), (PoseSkipReason.SESSION_NOT_FOUND, [])],
            "케이스가 의도한 갈래를 안 밟았다",
        )
        for res in cases:
            self.assertEqual(res.success, res.skip_reason is None,
                             f"success={res.success} 인데 skip_reason={res.skip_reason} 이다")


class FrameIntakeDiagnosticTest(unittest.TestCase):
    """세션 종료 때 「판정 0」을 알아보는가 (#267 곁가지).

    StopAnalysis 자체는 gRPC 스텁이 필요해 이 저장소가 단위 테스트하지 않는다
    (`test_stop_idempotency` 머리말). 그래서 **판단만** 상태 속성으로 빼서 여기서 고정한다 —
    로그 문구는 servicer 에 남고, 「무엇을 경고할 것인가」는 이 테스트가 지킨다.
    """

    def _state(self, *, accepted=0, dropped=0, visibility=0):
        state = SessionState(session_id=1, exercise_id=1)
        state.accepted_frame_count = accepted
        state.dropped_frame_count = dropped
        state.visibility_skip_count = visibility
        return state

    def test_사람을_아예_못_찾은_세션도_경고한다(self) -> None:
        """🔴 리뷰가 잡은 자리 (2026-08-20).

        NO_POSE 는 수락 **앞에서** 반환하므로 카운터가 전부 0 이다. 처음 판에서는
        경고를 `visibility_skip_count` 로 걸어서, 정작 이 경우 — 리포트가 전 필드 0 으로
        끝나는 #196 그 상태 — 에 StopAnalysis 가 아무 말도 안 했다.
        """
        state = self._state()  # 수락 0 · 드롭 0 · 가시성 0

        self.assertEqual(state.judged_frame_count, 0)
        self.assertTrue(
            state.needs_intake_warning,
            "카운터가 전부 0 인 세션이 조용히 끝난다 — 이게 제일 나쁜 경우다",
        )

    def test_가시성으로_전부_떨어진_세션을_경고한다(self) -> None:
        state = self._state(accepted=30, visibility=30)

        self.assertEqual(state.judged_frame_count, 0)
        self.assertTrue(state.needs_intake_warning)

    def test_일부만_떨어져도_경고한다(self) -> None:
        """판정이 살아 있어도 스킵이 있으면 알려준다 — 조용한 손실을 막는 쪽이다."""
        state = self._state(accepted=30, visibility=10)

        self.assertEqual(state.judged_frame_count, 20)
        self.assertTrue(state.needs_intake_warning)

    def test_건강한_세션은_조용하다(self) -> None:
        """상한 드롭만 있는 것은 정상 동작이라 이 경고의 대상이 아니다(#143 로그가 따로 있다)."""
        state = self._state(accepted=30, dropped=12)

        self.assertEqual(state.judged_frame_count, 30)
        self.assertFalse(state.needs_intake_warning)


if __name__ == "__main__":
    unittest.main()
