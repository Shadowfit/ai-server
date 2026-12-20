"""세션 소유권 대조 — 남의 session_id 로 프레임을 꽂을 수 있는가 (이슈 #187 안 (d)).

`session_id` 는 AUTO_INCREMENT 순차 정수라 추측된다. 예전 프레임 경로 인증은 앱 번들에 든 공유
토큰 하나였고(누구나 꺼낼 수 있다), 그 토큰마저 없앤 지금(B-4) 프레임 경로(`/pose/frames`)를 지키는 것은
세션마다 다른 이 비밀값 **하나**다. 이게 없으면 번호만 바꿔 가며 남의 세션에 프레임을 넣을 수 있고,
그 데이터는 AI 를 거쳐 Spring DB 까지 간다.

2026-12-20 사진 경로(`/pose`)를 걷어내면서 같은 시험을 좌표 경로로 옮겼다. («디코딩 전에 대조하는가» 시험은
디코딩이 없어져 함께 지웠다 — 좌표 경로는 첫 줄에서 대조한다.)

이 파일이 고정하는 것:
    1. 값이 다르면 프레임이 판정에 못 들어간다
    2. 그 거절이 **«세션 없음» 과 구분되지 않는다** — 구분되면 공격자가 session_id 를 훑어
       살아있는 세션을 열거할 수 있다. 막으려던 것의 절반을 응답으로 되돌려주는 셈이다
    3. **값을 안 보내면 막힌다**(2단계 강제)
    4. 세션에 보관값이 없어도 막힌다(B-4). 예전에는 V8 이전 옛 세션을 위해 통과시켰다
"""
import unittest
from unittest import mock

from app.api.endpoints import frame_common, pose_frames
from app.grpc.session_state import SessionStateRegistry, get_registry
from app.models.pose import PoseFramesRequest, PoseSkipReason

from tests.test_pose_frames import _request, _standing_lm

_REF = [[90.0, 170.0], [80.0, 165.0]]

_OWNER_NONCE = "9Xk2QwErTyUiOpAsDfGhJk"
_ATTACKER_NONCE = "aaaaaaaaaaaaaaaaaaaaaa"


class SessionNonceOwnershipTest(unittest.TestCase):
    """대조가 실제로 프레임을 막는가 — 엔드포인트 층."""

    def setUp(self):
        # 판정이 rep 을 만들어도 Spring 으로 나가지 않게 막는다.
        for target, attr in ((frame_common.spring_client, "report_pose_data_batch"),
                             (frame_common.spring_client, "send_rejected_attempt"),
                             (frame_common, "flush_pending_feedback")):
            patcher = mock.patch.object(target, attr, lambda *a, **k: None)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _session(self, session_id, session_nonce):
        get_registry().remove(session_id)
        get_registry().create(
            session_id=session_id,
            exercise_id=1,
            reference_angles=_REF,
            session_nonce=session_nonce,
        )
        self.addCleanup(get_registry().remove, session_id)

    def _post(self, session_id, session_nonce):
        req = PoseFramesRequest(
            session_id=session_id, session_nonce=session_nonce, pose_model="blazepose_full",
            image_aspect_ratio=0.5625, frames=[{"t_ms": 0, "lm": _standing_lm()}],
        )
        return pose_frames.detect_pose_frames(req, _request())

    def test_맞는_값이면_판정에_들어간다(self):
        self._session(9001, _OWNER_NONCE)

        res = self._post(9001, _OWNER_NONCE)

        self.assertTrue(res.success)
        self.assertIsNone(res.skip_reason)

    def test_다른_값이면_프레임이_버려진다(self):
        self._session(9002, _OWNER_NONCE)

        res = self._post(9002, _ATTACKER_NONCE)

        self.assertFalse(res.success)
        self.assertEqual(res.skip_reason, PoseSkipReason.SESSION_NOT_FOUND)

    def test_거절이_없는_세션과_구분되지_않는다(self):
        """🔴 이 테스트가 이 파일의 핵심이다.

        «세션은 있는데 네 것이 아니다» 를 알려주면, 공격자는 session_id 를 훑는 것만으로
        **어느 번호가 살아있는지** 알아낸다. 두 응답이 한 글자라도 다르면 그 채널이 열린다.
        """
        self._session(9003, _OWNER_NONCE)
        get_registry().remove(9999)

        rejected = self._post(9003, _ATTACKER_NONCE)
        missing = self._post(9999, _ATTACKER_NONCE)   # 만든 적 없는 세션

        self.assertEqual(rejected.success, missing.success)
        self.assertEqual(rejected.skip_reason, missing.skip_reason)
        # 메시지는 session_id 만 다르다 — 그 번호는 공격자가 이미 아는 값이라 새 정보가 아니다.
        self.assertEqual(
            rejected.message.replace("9003", "N"), missing.message.replace("9999", "N")
        )

    def test_값을_안_보내면_막힌다_2단계_강제(self):
        """«안 보냄» 과 «틀림» 이 같은 응답이어야 한다 — 다르면 «이 세션은 nonce 를 요구한다»
        는 사실이 새어 나가고, 그것만으로도 살아있는 세션을 가려낼 수 있다.
        """
        self._session(9004, _OWNER_NONCE)

        missing = self._post(9004, None)
        wrong = self._post(9004, _ATTACKER_NONCE)

        self.assertFalse(missing.success)
        self.assertEqual(missing.skip_reason, PoseSkipReason.SESSION_NOT_FOUND)
        self.assertEqual(missing.skip_reason, wrong.skip_reason)
        self.assertEqual(missing.message, wrong.message)

    def test_보관값이_없는_세션은_무엇을_보내도_막힌다(self):
        """보관값이 없는 세션(V8 이전 옛 세션의 재부착)은 거절한다 (B-4).

        공개 토큰을 없애면 프레임 경로를 지키는 것이 이 대조뿐이라, «보관값 없음 = 통과» 는
        «session_id 만 맞히면 통과» 가 된다. 거절 응답은 «세션 없음» 과 같아야 한다(열거 방지).
        """
        self._session(9005, None)
        self._session(9006, None)
        get_registry().remove(9999)

        guessed = self._post(9005, _ATTACKER_NONCE)
        empty = self._post(9006, None)
        missing = self._post(9999, None)   # 만든 적 없는 세션

        for res in (guessed, empty):
            self.assertFalse(res.success)
            self.assertEqual(res.skip_reason, missing.skip_reason)


class SessionNonceRegistryTest(unittest.TestCase):
    """재부착이 보관값을 어떻게 다루는가 — 레지스트리 층."""

    def test_재부착이_배포_전_세션에_값을_채운다(self):
        """배포 전에 시작돼 배포 후 재부착으로 돌아온 세션이 이 경로로 신원을 얻는다."""
        reg = SessionStateRegistry()
        reg.create(session_id=1, exercise_id=1, reference_angles=_REF, session_nonce=None)

        state, already_active = reg.create_if_absent(
            session_id=1, exercise_id=1, reference_angles=_REF, session_nonce=_OWNER_NONCE
        )

        self.assertTrue(already_active)
        self.assertEqual(state.session_nonce, _OWNER_NONCE)

    def test_이미_있는_값은_덮지_않는다(self):
        """Spring 은 같은 DB 행에서 읽으므로 같은 값을 보낸다. 다르다면 둘 중 하나가 틀린
        것이지 «새 값이 맞다» 가 아니다 — 조용히 덮으면 재부착이 신원 교체 수단이 된다."""
        reg = SessionStateRegistry()
        reg.create(session_id=1, exercise_id=1, reference_angles=_REF,
                   session_nonce=_OWNER_NONCE)

        state, _ = reg.create_if_absent(
            session_id=1, exercise_id=1, reference_angles=_REF,
            session_nonce=_ATTACKER_NONCE,
        )

        self.assertEqual(state.session_nonce, _OWNER_NONCE)

    def test_새_세션은_받은_값을_보관한다(self):
        reg = SessionStateRegistry()

        state, already_active = reg.create_if_absent(
            session_id=2, exercise_id=1, reference_angles=_REF, session_nonce=_OWNER_NONCE
        )

        self.assertFalse(already_active)
        self.assertEqual(state.session_nonce, _OWNER_NONCE)


if __name__ == "__main__":
    unittest.main()
