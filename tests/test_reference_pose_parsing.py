"""기준 좌표 JSON 에 깨진 값이 섞여도 그 프레임만 버린다 — Landmark 는 값을 검사하지 않아 읽는 쪽이 한다."""
import json
from types import SimpleNamespace

from app.grpc.exercise_servicer import _parse_reference_poses


def _ref(x):
    return SimpleNamespace(joint_coordinates=json.dumps(
        [{"index": i, "x": x if i == 25 else 0.5, "y": 0.1 + i * 0.02, "z": 0.0, "visibility": 0.9} for i in range(33)]))


def test_null_좌표가_든_프레임은_건너뛴다():
    assert len(_parse_reference_poses([_ref(None), _ref("abc"), _ref(0.6)], "squat")) == 1
