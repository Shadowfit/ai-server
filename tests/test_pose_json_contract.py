"""관절 좌표 JSON 의 형식 (#1445) — docs/23-pose-json-format.md.

표본은 `samples/pose-json/` 에 있고 백엔드(PoseJsonSamplesTest)·앱(poseJsonSamples.test)도 같은 파일을 읽는다.
쓰는 쪽이 이름을 바꾸면 여기서 걸린다. 형식을 일부러 바꿀 때는 표본을 «더하고» 옛 표본은 남긴다 — DB 에 옛 행이 남아 있다.
"""
import json
from pathlib import Path

import pytest

import exercise_pb2
from app.api.endpoints.frame_common import _landmarks_to_json
from app.grpc.exercise_servicer import _parse_reference_poses
from app.models.pose import Landmark

SAMPLES = Path(__file__).resolve().parents[2] / "samples" / "pose-json"
NAMES = sorted(p.stem for p in SAMPLES.glob("*.json"))


def _read(name: str) -> str:
    return (SAMPLES / f"{name}.json").read_text(encoding="utf-8")


def test_samples_exist():
    assert {"user-frame", "reference-video", "reference-video-no-marker", "reference-mannequin"} <= set(NAMES)


@pytest.mark.parametrize("name,aspect", [("user-frame", None), ("reference-video", 0.5625)])
def test_writer_output_matches_sample(name, aspect):
    sample = json.loads(_read(name))
    landmarks = [Landmark(**item) for item in sample if item["index"] >= 0]
    assert json.loads(_landmarks_to_json(landmarks, aspect)) == sample


@pytest.mark.parametrize("name", NAMES)
def test_reader_reads_every_sample(name):
    pose = exercise_pb2.PoseDataRequest(joint_coordinates=_read(name))
    sequences = _parse_reference_poses([pose], "squat")
    assert len(sequences) == 1
    assert all(0.0 <= angle <= 180.0 for angle in sequences[0])


def test_NaN과_무한대는_null로_실린다() -> None:
    """Spring·MySQL 은 JSON 에 없는 NaN·Infinity 를 못 읽는다."""
    lm = Landmark(index=0, x=float("nan"), y=float("inf"), z=float("-inf"), visibility=1.0)
    assert _landmarks_to_json([lm]) == '[{"index":0,"x":null,"y":null,"z":null,"visibility":1.0}]'

