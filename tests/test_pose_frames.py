"""좌표 입력 `POST /pose/frames` (2026-12-10) — 설계 docs/decisions/on-device-landmarks-input-design.md §8 의 시험.

자료: `frontend/lib/motion/fixtures/*.json` — 실촬영 영상에서 뽑은 33관절 좌표(스쿼트 4·런지 3, ~2.7fps).
"""
import json
import unittest
from pathlib import Path
from unittest import mock

from starlette.requests import Request

from app.api.endpoints import pose as pose_endpoint
from app.api.endpoints import pose_frames
from app.core.analyzer_registry import get_analyzer
from app.grpc.session_state import SessionState, get_registry
from app.models.pose import Landmark, PoseFramesRequest, PoseRequest, PoseSkipReason

_FIXTURES = Path(__file__).resolve().parents[2] / "frontend" / "lib" / "motion" / "fixtures"
_RECORDINGS = [
    "squat_normal_01.json", "squat_normal_02.json", "squat_shallow_01.json", "squat_side_01.json",
    "lunge_normal_01.json", "lunge_sallow_01.json", "lunge_walking_01.json",
]
_NONCE = "owner-nonce"


def _load(name: str) -> dict:
    return json.loads((_FIXTURES / name).read_text(encoding="utf-8"))


def _request(headers: dict[str, str] | None = None) -> Request:
    raw = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    return Request({"type": "http", "method": "POST", "path": "/api/v1/pose/frames", "headers": raw})


def _standing_lm() -> list[list[float]]:
    """정면 선 자세 33점 — 시각·세션 규칙 시험용(판정 결과는 보지 않는다)."""
    lm = [[0.5, 0.5, 0.0, 0.1] for _ in range(33)]
    for i, (x, y) in {11: (0.45, 0.3), 12: (0.55, 0.3), 23: (0.46, 0.55), 24: (0.54, 0.55),
                      25: (0.46, 0.72), 26: (0.54, 0.72), 27: (0.46, 0.9), 28: (0.54, 0.9)}.items():
        lm[i] = [x, y, 0.0, 0.99]
    return lm


class _SpringMocks:
    """Spring 전송을 가로채 «무엇을 보냈나» 를 기록한다 — 두 경로의 전송 내용을 비교하려고."""

    def __init__(self, test: unittest.TestCase):
        self.batches: list[list] = []
        self.rejected: list[dict] = []
        for target, attr, fn in (
            (pose_endpoint.spring_client, "report_pose_data_batch", self._batch),
            (pose_endpoint.spring_client, "send_rejected_attempt", self._rejected),
            (pose_endpoint, "flush_pending_feedback", lambda _state: None),
        ):
            patcher = mock.patch.object(target, attr, fn)
            patcher.start()
            test.addCleanup(patcher.stop)

    def _batch(self, _session_id, frames):
        self.batches.append([(f.rep_number, round(f.timestamp_sec, 3), f.joint_coordinates) for f in frames])
        return True

    def _rejected(self, **kwargs):
        self.rejected.append({k: kwargs[k] for k in ("attempt_number", "reason", "timestamp_sec")})


class _Base(unittest.TestCase):
    _next_id = 97000

    def _session(self, exercise: str = "squat") -> SessionState:
        _Base._next_id += 1
        sid = _Base._next_id
        get_registry().remove(sid)
        state = get_registry().create(session_id=sid, exercise_id=1, reference_angles=[],
                                      exercise_type=exercise, session_nonce=_NONCE)
        self.addCleanup(get_registry().remove, sid)
        return state

    def _send(self, state: SessionState, frames: list[dict], *, aspect: float = 0.5625,
              nonce: str | None = _NONCE, headers: dict | None = None):
        req = PoseFramesRequest(session_id=state.session_id, session_nonce=nonce, pose_model="blazepose_full",
                                image_aspect_ratio=aspect, frames=frames)
        return pose_frames.detect_pose_frames(req, _request(headers))

    def _replay_frames(self, rec: dict, batch: int, exercise: str):
        state = self._session(exercise)
        spring = _SpringMocks(self)
        frames = [{"t_ms": round(f["t"] * 1000), "lm": f["lm"]} for f in rec["frames"]]
        events, last = [], None
        for i in range(0, len(frames), batch):
            chunk = frames[i:i + batch]
            # 서버 도착 시각을 «묶음 마지막 프레임을 찍은 직후» 로 흉내 낸다 — 녹화를 순식간에 다 보내면 남용 방어
            # (도착 기준 초당 장수 상한)에 걸린다. 실제 앱은 찍는 속도로 보낸다.
            with mock.patch.object(pose_frames.time, "monotonic", return_value=1000 + chunk[-1]["t_ms"] / 1000):
                last = self._send(state, chunk, aspect=rec["aspect"])
            self.assertTrue(last.success, last.message)
            self.assertFalse([s for s in last.skipped if s.reason == PoseSkipReason.RATE_LIMITED])
            events.extend((e.type, e.t_ms, e.rep_count, e.reason) for e in last.events)
        return state, last, events, spring


class EquivalenceTest(_Base):
    """§8-1 — 좌표 경로가 분석기를 직접 부른 것과 같은 판정·같은 Spring 전송을 내는가."""

    def _direct(self, rec: dict, exercise: str):
        """분석기를 촬영 시각 그대로 직접 부른다 — 좌표 경로가 흉내 내야 할 기준."""
        state = SessionState(session_id=1, exercise_id=1)
        state.exercise_type = exercise
        analyzer = get_analyzer(exercise)
        for f in rec["frames"]:
            lms = [Landmark(index=i, x=x, y=y, z=z, visibility=v) for i, (x, y, z, v) in enumerate(f["lm"])]
            analyzer.process_frame(state, lms, timestamp_sec=round(f["t"], 3), image_aspect_ratio=rec["aspect"])
        return state

    def test_same_counts_as_direct_analyzer(self) -> None:
        for name in _RECORDINGS:
            rec = _load(name)
            exercise = rec["exercise"]
            with self.subTest(recording=name):
                direct = self._direct(rec, exercise)
                state, last, events, spring = self._replay_frames(rec, 3, exercise)
                self.assertEqual(last.rep_count, direct.rep_count)
                self.assertEqual(state.rejected_count, direct.rejected_count)
                self.assertEqual(len(spring.batches), direct.rep_count, "rep 마다 Spring 배치가 한 번씩 나가야 한다")
                self.assertEqual(sum(1 for e in events if e[0] == "REP_COMPLETED"), direct.rep_count)
                self.assertEqual(len(spring.rejected), direct.rejected_count)

    def test_recordings_actually_count_something(self) -> None:
        """전제 확인 — 자료가 0회만 내면 위 비교가 아무것도 시험하지 않는다."""
        total = 0
        for name in _RECORDINGS:
            rec = _load(name)
            _, last, _, _ = self._replay_frames(rec, 3, rec["exercise"])
            total += last.rep_count
        self.assertGreater(total, 5)

    def test_spring_payload_matches_photo_path_shape(self) -> None:
        """rep 번호가 1부터 차례로, 각 배치 안 시각이 단조 증가, 세션 첫 프레임이 0초."""
        rec = _load("squat_normal_01.json")
        state, _, _, spring = self._replay_frames(rec, 3, "squat")
        self.assertTrue(spring.batches)
        for n, batch in enumerate(spring.batches, start=1):
            self.assertTrue(all(rep == n for rep, _, _ in batch))
            times = [t for _, t, _ in batch]
            self.assertEqual(times, sorted(times))
        self.assertEqual(state.device_t0_ms, 0)


class BatchBoundaryTest(_Base):
    """§8-2 — 1장씩·3장씩·10장씩 보내도 결과(사건 목록 포함)와 Spring 전송이 같다."""

    def test_batch_size_does_not_change_outcome(self) -> None:
        for name in ("squat_normal_01.json", "squat_shallow_01.json", "lunge_normal_01.json"):
            rec = _load(name)
            with self.subTest(recording=name):
                runs = [self._replay_frames(rec, size, rec["exercise"]) for size in (1, 3, 10)]
                base_events = runs[0][2]
                base_batches = runs[0][3].batches
                for _, last, events, spring in runs[1:]:
                    self.assertEqual(events, base_events)
                    self.assertEqual(spring.batches, base_batches)
                    self.assertEqual(last.rep_count, runs[0][1].rep_count)

    def test_two_reps_in_one_batch_are_both_reported_in_order(self) -> None:
        """사진 경로의 한 칸짜리 응답이라면 하나를 잃는 경우 — 사건 목록은 둘 다 순서대로 싣는다."""
        rec = _load("squat_normal_01.json")
        state = self._session("squat")
        spring = _SpringMocks(self)
        frames = [{"t_ms": round(f["t"] * 1000), "lm": f["lm"]} for f in rec["frames"]]
        all_events = []
        for i in range(0, len(frames), 10):
            chunk = frames[i:i + 10]
            with mock.patch.object(pose_frames.time, "monotonic", return_value=1000 + chunk[-1]["t_ms"] / 1000):
                all_events.extend(self._send(state, chunk, aspect=rec["aspect"]).events)
        reps = [e.rep_count for e in all_events if e.type == "REP_COMPLETED"]
        self.assertEqual(reps, list(range(1, len(reps) + 1)))
        self.assertEqual(len(spring.batches), len(reps))
        self.assertEqual([e.t_ms for e in all_events], sorted(e.t_ms for e in all_events))


class TimeRuleTest(_Base):
    """§8-3 — 촬영 시각 규칙."""

    def setUp(self) -> None:
        _SpringMocks(self)

    def test_out_of_order_duplicate_and_too_dense(self) -> None:
        state = self._session()
        lm = _standing_lm()
        res = self._send(state, [{"t_ms": 1000, "lm": lm}, {"t_ms": 1000, "lm": lm}, {"t_ms": 900, "lm": lm},
                                 {"t_ms": 1010, "lm": lm}, {"t_ms": 1067, "lm": lm}])
        reasons = [(s.t_ms, s.reason) for s in res.skipped]
        self.assertEqual(reasons, [(1000, PoseSkipReason.OUT_OF_ORDER), (900, PoseSkipReason.OUT_OF_ORDER),
                                   (1010, PoseSkipReason.TOO_DENSE)])
        self.assertEqual(state.device_t0_ms, 1000)

    def test_order_is_checked_across_batches(self) -> None:
        state = self._session()
        lm = _standing_lm()
        self._send(state, [{"t_ms": 5000, "lm": lm}])
        res = self._send(state, [{"t_ms": 4000, "lm": lm}])
        self.assertEqual([s.reason for s in res.skipped], [PoseSkipReason.OUT_OF_ORDER])

    def test_missing_person_invalidates_attempt(self) -> None:
        state = self._session()
        lm = _standing_lm()
        self._send(state, [{"t_ms": 0, "lm": lm}, {"t_ms": 100, "lm": lm}])
        state.current_rep_frames.append(state.current_rep_frames[-1])
        res = self._send(state, [{"t_ms": 200, "lm": None}])
        self.assertEqual([s.reason for s in res.skipped], [PoseSkipReason.NO_POSE])
        self.assertEqual(len(state.current_rep_frames), 0)
        self.assertEqual(state.squat_counter.stage, "waiting_for_standing")

    def test_aspect_change_is_skipped(self) -> None:
        state = self._session()
        lm = _standing_lm()
        self._send(state, [{"t_ms": 0, "lm": lm}], aspect=0.5625)
        res = self._send(state, [{"t_ms": 100, "lm": lm}], aspect=1.7778)
        self.assertEqual([s.reason for s in res.skipped], [PoseSkipReason.ASPECT_CHANGED])

    def test_timestamps_shift_to_session_zero(self) -> None:
        """앱 시계의 기준점은 아무거나 — 서버가 첫 프레임을 0초로 옮긴다."""
        state = self._session()
        lm = _standing_lm()
        self._send(state, [{"t_ms": 987_654_000, "lm": lm}, {"t_ms": 987_654_100, "lm": lm}])
        self.assertEqual([f.timestamp_sec for f in state.current_rep_frames][-1], 0.1)


class ResendAndGapTest(_Base):
    """#643 — 앱이 실패한 묶음을 다시 보내도 안전한가(이미 처리된 묶음이면 통째로 OUT_OF_ORDER), 빈 구간을 세는가."""

    def test_resending_a_processed_batch_changes_nothing(self) -> None:
        """응답만 잃은 경우 — 서버는 이미 처리했고 앱은 실패로 보고 다시 보낸다. 횟수·Spring 전송이 늘면 안 된다."""
        rec = _load("squat_normal_01.json")
        state, last, _events, spring = self._replay_frames(rec, 3, "squat")
        self.assertGreater(last.rep_count, 0)
        frames = [{"t_ms": round(f["t"] * 1000), "lm": f["lm"]} for f in rec["frames"]]
        tail = frames[-3:]
        batches_before = len(spring.batches)
        with mock.patch.object(pose_frames.time, "monotonic", return_value=1000 + tail[-1]["t_ms"] / 1000):
            again = self._send(state, tail, aspect=rec["aspect"])
        self.assertTrue(again.success)
        self.assertEqual([s.reason for s in again.skipped], [PoseSkipReason.OUT_OF_ORDER] * 3)
        self.assertEqual(again.events, [])
        self.assertEqual(again.rep_count, last.rep_count)
        self.assertEqual(len(spring.batches), batches_before)

    def test_gaps_over_one_second_are_counted(self) -> None:
        state = self._session()
        lm = _standing_lm()
        self._send(state, [{"t_ms": 0, "lm": lm}, {"t_ms": 67, "lm": lm}, {"t_ms": 134, "lm": lm}])
        self.assertEqual(state.device_gap_count, 0)
        # 묶음 하나(~0.7초)가 빠지면 1초 미만이라 안 센다 — 세는 것은 1초 넘는 구멍이다.
        self._send(state, [{"t_ms": 800, "lm": lm}])
        self.assertEqual(state.device_gap_count, 0)
        self._send(state, [{"t_ms": 2300, "lm": lm}, {"t_ms": 2367, "lm": lm}])
        self._send(state, [{"t_ms": 4000, "lm": None}])  # 사람이 안 잡힌 프레임도 시각은 이어진다
        self.assertEqual(state.device_gap_count, 2)
        self.assertEqual(state.device_gap_total_ms, 1500 + 1633)


class RateLimitTest(_Base):
    """§4 — 남용 방어: 서버 도착 기준 2초 창에 60장. 판정 상수가 아니다."""

    def test_burst_beyond_window_cap_is_rate_limited(self) -> None:
        _SpringMocks(self)
        state = self._session()
        lm = _standing_lm()
        skipped = []
        with mock.patch.object(pose_frames.time, "monotonic", return_value=50.0):
            for b in range(7):
                res = self._send(state, [{"t_ms": (b * 10 + i) * 30, "lm": lm} for i in range(10)])
                skipped += [s.reason for s in res.skipped]
        self.assertEqual(skipped, [PoseSkipReason.RATE_LIMITED] * 10)
        self.assertEqual(state.dropped_frame_count, 10)


class SessionRuleTest(_Base):
    """§8-4·§8-6 — 입력 방식 섞기 거절, 소유권, 검출기 풀 미사용."""

    def setUp(self) -> None:
        _SpringMocks(self)

    def _assert_not_found(self, res) -> None:
        self.assertFalse(res.success)
        self.assertEqual(res.skip_reason, PoseSkipReason.SESSION_NOT_FOUND)

    def test_photo_session_rejects_frames(self) -> None:
        state = self._session()
        state.input_source = "server"
        res = self._send(state, [{"t_ms": 0, "lm": _standing_lm()}])
        self.assertEqual(res.skip_reason, PoseSkipReason.SESSION_NOT_FOUND)

    def test_device_session_rejects_photos(self) -> None:
        state = self._session()
        self._send(state, [{"t_ms": 0, "lm": _standing_lm()}])
        self.assertEqual(state.input_source, "device")
        req = PoseRequest(image="", session_nonce=_NONCE, session_id=state.session_id, exercise_type="squat")
        with mock.patch.object(pose_endpoint, "base64_to_image", side_effect=AssertionError("디코딩까지 가면 안 된다")):
            res = pose_endpoint.detect_pose(req)
        self.assertFalse(res.success)
        self.assertEqual(res.skip_reason, PoseSkipReason.SESSION_NOT_FOUND)

    def test_wrong_or_missing_nonce_looks_like_missing_session(self) -> None:
        state = self._session()
        for nonce in (None, "someone-else"):
            with self.subTest(nonce=nonce):
                res = self._send(state, [{"t_ms": 0, "lm": _standing_lm()}], nonce=nonce)
                self._assert_not_found(res)
                missing = pose_frames._session_not_found(state.session_id)
                self.assertEqual(res.model_dump(exclude={"message"}), missing.model_dump(exclude={"message"}))
        self.assertIsNone(state.input_source, "남의 요청이 입력 방식을 정해 버렸다")

    def test_unknown_session(self) -> None:
        req = PoseFramesRequest(session_id=987654321, session_nonce=_NONCE, pose_model="blazepose_full",
                                image_aspect_ratio=0.5625, frames=[{"t_ms": 0, "lm": _standing_lm()}])
        self._assert_not_found(pose_frames.detect_pose_frames(req, _request()))

    def test_does_not_use_detector_pool(self) -> None:
        state = self._session()
        with mock.patch.object(pose_endpoint, "lease_detector", side_effect=AssertionError("검출기 풀을 쓰면 안 된다")):
            res = self._send(state, [{"t_ms": 0, "lm": _standing_lm()}])
        self.assertTrue(res.success)

    def test_body_limit(self) -> None:
        state = self._session()
        res = self._send(state, [{"t_ms": 0, "lm": _standing_lm()}], headers={"content-length": str(64 * 1024 + 1)})
        self.assertEqual(res.status_code, 413)
        self.assertIsNone(state.input_source)

    def test_records_pose_model_and_clock_lead(self) -> None:
        state = self._session()
        with mock.patch.object(pose_frames.time, "monotonic", return_value=100.0):
            self._send(state, [{"t_ms": 0, "lm": _standing_lm()}])
        # 도착은 0.1초 흘렀는데 촬영 시각은 30초가 흘렀다 — 판정은 막지 않고 기록만 한다.
        with mock.patch.object(pose_frames.time, "monotonic", return_value=100.1):
            res = self._send(state, [{"t_ms": 30_000, "lm": _standing_lm()}])
        self.assertTrue(res.success)
        self.assertEqual(state.pose_model, "blazepose_full")
        self.assertGreater(state.device_clock_lead_max_sec, 29)


class RequestValidationTest(unittest.TestCase):
    def _make(self, **over):
        body = {"session_id": 1, "pose_model": "blazepose_full", "image_aspect_ratio": 0.5625,
                "frames": [{"t_ms": 0, "lm": _standing_lm()}]}
        body.update(over)
        return PoseFramesRequest(**body)

    def test_rejects_bad_shapes_and_values(self) -> None:
        lm = _standing_lm()
        for label, over in {
            "프레임 11장": {"frames": [{"t_ms": i * 70, "lm": lm} for i in range(11)]},
            "프레임 0장": {"frames": []},
            "관절 32개": {"frames": [{"t_ms": 0, "lm": lm[:32]}]},
            "x 범위 밖": {"frames": [{"t_ms": 0, "lm": [[2.0, 0.5, 0, 1]] * 33}]},
            "visibility 범위 밖": {"frames": [{"t_ms": 0, "lm": [[0.5, 0.5, 0, 1.5]] * 33}]},
            "모르는 모델": {"pose_model": "movenet"},
            "모르는 출처": {"source": "server"},
            "화면비 0": {"image_aspect_ratio": 0},
        }.items():
            with self.subTest(label), self.assertRaises(ValueError):
                self._make(**over)


class _FakeDetector:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class DetectorSeatTest(_Base):
    """좌표 세션은 첫 묶음에서 검출기 풀 자리를 돌려준다(2026-12-16) — 안 그러면 동시 세션 상한이 메모리 공식에 묶인다."""

    def setUp(self) -> None:
        _SpringMocks(self)

    def _pool(self, capacity: int):
        from app.core import mediapipe_detector
        pool = mediapipe_detector.DetectorPool(capacity=capacity)
        for target, attr, value in ((mediapipe_detector, "PoseDetector", _FakeDetector),
                                    (mediapipe_detector, "_pool", pool)):
            patcher = mock.patch.object(target, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        return pool

    def test_first_batch_releases_seat(self) -> None:
        pool = self._pool(capacity=1)
        state = self._session()
        self.assertTrue(pool.acquire(state.session_id))   # StartAnalysis 가 잡은 자리
        self.assertEqual(pool.status(), (1, 1))
        self.assertTrue(self._send(state, [{"t_ms": 0, "lm": _standing_lm()}]).success)
        self.assertEqual(pool.status(), (0, 1))
        # 두 번째 묶음은 놓을 자리가 없어도 그대로 처리한다
        self.assertTrue(self._send(state, [{"t_ms": 100, "lm": _standing_lm()}]).success)

    def test_device_sessions_are_not_capped_by_pool(self) -> None:
        pool = self._pool(capacity=1)
        for _ in range(3):
            state = self._session()
            self.assertTrue(pool.acquire(state.session_id), "앞 좌표 세션이 자리를 안 놓았다")
            self._send(state, [{"t_ms": 0, "lm": _standing_lm()}])

    def test_photo_session_keeps_seat(self) -> None:
        pool = self._pool(capacity=1)
        state = self._session()
        pool.acquire(state.session_id)
        state.input_source = "server"
        res = self._send(state, [{"t_ms": 0, "lm": _standing_lm()}])
        self.assertEqual(res.skip_reason, PoseSkipReason.SESSION_NOT_FOUND)
        self.assertEqual(pool.status(), (1, 1))

    def test_release_waits_for_lease_in_use(self) -> None:
        import threading
        pool = self._pool(capacity=1)
        pool.acquire(5)
        lease = pool.lease(5)
        detector = lease.__enter__()
        done = threading.Event()
        threading.Thread(target=lambda: (pool.release_unused(5), done.set()), daemon=True).start()
        self.assertFalse(done.wait(0.2), "쓰는 중인 검출기를 기다리지 않고 닫았다")
        self.assertFalse(detector.closed)
        lease.__exit__(None, None, None)
        self.assertTrue(done.wait(2.0))
        self.assertTrue(detector.closed)


class StartAndReattachSeatTest(_Base):
    """좌표로 돌고 있는 세션에 StartAnalysis·ReattachAnalysis 가 다시 와도 자리를 잡지 않는다 — 놓을 곳이 없다."""

    def test_duplicate_start_does_not_take_seat(self) -> None:
        import exercise_pb2
        from app.grpc import exercise_servicer
        state = self._session()
        state.input_source = "device"
        pool = mock.Mock()
        pool.status.return_value = (0, 1)
        pool.acquire.side_effect = AssertionError("좌표 세션이 자리를 다시 잡았다")
        with mock.patch.object(exercise_servicer, "get_pool", return_value=pool):
            exercise_servicer.ExerciseServicer().StartAnalysis(
                exercise_pb2.AnalyzeRequest(exercise_id=1, session_id=state.session_id, persona="BEGINNER",
                                            session_nonce=_NONCE), mock.Mock())
        pool.acquire.assert_not_called()

    def _start(self, session_id: int, input_source: str, pool) -> mock.Mock:
        import exercise_pb2
        from app.grpc import exercise_servicer
        from app.grpc.session_state import get_registry
        get_registry().remove(session_id)
        self.addCleanup(get_registry().remove, session_id)
        ctx = mock.Mock()
        ctx.abort.side_effect = RuntimeError("abort")
        with mock.patch.object(exercise_servicer, "get_pool", return_value=pool):
            exercise_servicer.ExerciseServicer().StartAnalysis(
                exercise_pb2.AnalyzeRequest(exercise_id=1, session_id=session_id, persona="BEGINNER",
                                            session_nonce=_NONCE, input_source=input_source), ctx)
        return ctx

    def test_declared_device_start_takes_no_seat_even_when_pool_is_full(self) -> None:
        """앱이 좌표 입력을 밝히면 풀이 꽉 차 있어도 시작한다 — 좌표 세션은 서버 검출기를 안 쓴다."""
        pool = mock.Mock()
        pool.status.return_value = (2, 2)
        pool.acquire.return_value = False
        ctx = self._start(9101, "device", pool)
        pool.acquire.assert_not_called()
        ctx.abort.assert_not_called()
        from app.grpc.session_state import get_registry
        self.assertIsNotNone(get_registry().get(9101))

    def test_undeclared_start_still_takes_seat_and_is_refused_when_full(self) -> None:
        """밝히지 않은 세션(구버전 앱·사진 방식)은 예전처럼 자리를 잡고, 없으면 거절한다."""
        for source in ("", "server"):
            pool = mock.Mock()
            pool.status.return_value = (2, 2)
            pool.acquire.return_value = False
            with self.assertRaises(RuntimeError):
                self._start(9102, source, pool)
            pool.acquire.assert_called_once_with(9102)

    def test_runs_on_device(self) -> None:
        from app.grpc.exercise_servicer import _runs_on_device
        state = self._session()
        self.assertFalse(_runs_on_device(state.session_id))
        state.input_source = "device"
        self.assertTrue(_runs_on_device(state.session_id))
        self.assertFalse(_runs_on_device(-1))


if __name__ == "__main__":
    unittest.main()
