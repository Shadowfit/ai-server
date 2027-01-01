"""학습과 서비스가 같은 계산을 쓰는지 (#1457). 모델의 정확도는 보지 않는다 — 라벨이 아직 없다."""
import json
from functools import lru_cache
from unittest import mock

import pytest

from app.core import squat_analyzer
from app.core.squat_analyzer import analyze_squat_frames
from app.models.pose import DeviceFrame
from tests import rep_accuracy as rep
from tests import rep_model

# 2027-01-01 에 잰 차이는 회차가 있는 영상 15개 모두 0 이었다. 반올림 한 자리만 봐준다. Claude 선택(사용자 미확정).
TOLERANCE_DEG = 0.01

CASES = {c.clip: c for c in rep.load_cases()}
# 촬영 안내를 따랐고 세지는 회차가 있는 영상 중 방향이 다른 셋.
CLIPS = ("normal_01", "stock_09", "stock_11")


@lru_cache(maxsize=None)
def _all_rows():
    return tuple(rep_model.build_rows(rep.load_cases()))


def _at_once(case: rep.Case) -> dict[float, tuple[float, float]]:
    """좌표 전체를 한꺼번에 계산한 값 — {시각: (평활한 무릎각, 체간 기울기)}."""
    rec = rep._recording(case.path)
    sampled = rep._sample(rec["frames"], rep.rates(case)[0])
    frames = [DeviceFrame(t_ms=round(f["t"] * 1000), lm=f["lm"]) for f in sampled]
    times = [(f.t_ms - frames[0].t_ms) / 1000 for f in frames]
    metrics, _ = analyze_squat_frames([f.landmarks() for f in frames], timestamps_sec=times, image_aspect_ratio=rec["aspect"])
    return {round(t, 3): (m.knee_angle, m.torso_tilt) for t, m in zip(times, metrics, strict=True) if m is not None}


def _largest_gap(case: rep.Case) -> float:
    whole = _at_once(case)
    gaps = [abs(got - want)
            for frames in rep_model.rep_frames(case, rep.rates(case)[0]) for f in frames
            for got, want in zip((f.smoothed_knee_angle, f.torso_tilt_deg), whole[f.timestamp_sec], strict=True)]
    assert gaps, f"{case.clip}: 비교할 회차가 없다"
    return max(gaps)


@pytest.mark.parametrize("clip", CLIPS)
def test_한_장씩_넣은_값과_한꺼번에_계산한_값이_같다(clip):
    assert _largest_gap(CASES[clip]) <= TOLERANCE_DEG


def test_서비스_쪽_계산만_바뀌면_위_비교가_잡는다():
    original = squat_analyzer.StreamingSquatAnalyzer.process_frame

    def shifted(self, *args, **kwargs):
        angles, knee, event, tilt, stagger = original(self, *args, **kwargs)
        return angles, None if knee is None else knee + 1.0, event, tilt, stagger

    with mock.patch.object(squat_analyzer.StreamingSquatAnalyzer, "process_frame", shifted):
        assert _largest_gap(CASES["normal_01"]) > TOLERANCE_DEG


@pytest.mark.parametrize("clip", CLIPS)
def test_묶음_크기가_달라도_특징이_같다(clip):
    case = CASES[clip]
    five = rep_model.build_rows([case])
    with mock.patch.object(rep, "BATCH", 1):
        assert rep_model.build_rows([case]) == five


@pytest.mark.parametrize("clip", CLIPS)
def test_회차가_끝난_뒤의_프레임은_특징에_들어가지_않는다(clip):
    """첫 회차가 끝난 순간에 기록을 잘라도 첫 회차의 특징이 같아야 한다."""
    case = CASES[clip]
    rec, rate = rep._recording(case.path), rep.rates(case)[0]
    whole = rep_model.build_rows([case])
    end = rep_model.rep_frames(case, rate)[0][-1].timestamp_sec
    start = round(rec["frames"][0]["t"] * 1000)
    cut = {**rec, "frames": [f for f in rec["frames"] if round(f["t"] * 1000) - start <= round(end * 1000)]}
    assert len(cut["frames"]) < len(rec["frames"])
    with mock.patch.object(rep, "_recording", return_value=cut):
        assert rep_model.build_rows([case]) == whole[:1]


def _write_labels(path, rows, value):
    lines = [f"{r.clip},{r.rep},{value(r)},{r.clip}" for r in rows]
    path.write_text("\n".join(["clip,rep,label,person", *lines]), encoding="utf-8")
    return path


def test_두_번_돌리면_같은_모델_파일이_나온다(tmp_path):
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    for out in (first, second):
        assert rep_model.main(["--fake-labels", "--min-score", "0.5", "--out", str(out)]) == 0
    assert first.read_bytes() == second.read_bytes()
    saved = json.loads(first.read_text(encoding="utf-8"))
    assert saved["fake_labels"] is True
    assert {"data", "rule", "commit", "config", "seed", "features_hash", "labels_hash"} <= saved["made_from"].keys()


def test_계산이나_라벨이_달라지면_저장된_모델과_다르다고_알린다():
    rows = list(_all_rows())
    labels = rep_model.fake_labels(rows)
    options = {"seed": 0, "min_score": 0.0, "fake": True}
    saved = rep_model.train(rows, labels, **options)
    assert rep_model.differences(saved, rep_model.train(rows, labels, **options)) == []

    moved = [rep_model.Row(r.clip, r.rep, {**r.features, "max_tilt": r.features["max_tilt"] + 1}) for r in rows]
    assert "made_from.features_hash" in rep_model.differences(saved, rep_model.train(moved, labels, **options))

    key = next(iter(labels))
    flipped = {**labels, key: rep_model.Label(1 - labels[key].value, labels[key].person)}
    assert "made_from.labels_hash" in rep_model.differences(saved, rep_model.train(rows, flipped, **options))


def test_기준에_못_미치면_모델_파일을_만들지_않는다(tmp_path):
    """특징과 무관한 라벨(회차 번호의 홀짝)이라 1.0 을 넘을 수 없다."""
    labels = _write_labels(tmp_path / "labels.csv", _all_rows(), lambda r: r.rep % 2)
    out = tmp_path / "model.json"
    assert rep_model.main(["--labels", str(labels), "--min-score", "0.99", "--out", str(out)]) == 1
    assert not out.exists()


def test_같은_사람이_학습과_평가에_함께_들어가지_않는다():
    people = [f"p{i % 5}" for i in range(40)]
    for seed in range(20):
        held_out = rep_model.split_people(people, seed)
        assert held_out and held_out < set(people)
    with pytest.raises(ValueError):
        rep_model.split_people(["p0", "p0"], 0)


@pytest.mark.parametrize("line", ["normal_01,1,2,p0", "normal_01,1,1,", "normal_01,1,1,p0\nnormal_01,1,0,p0"])
def test_잘못된_라벨은_거절한다(tmp_path, line):
    path = tmp_path / "labels.csv"
    path.write_text("clip,rep,label,person\n" + line, encoding="utf-8")
    with pytest.raises(ValueError):
        rep_model.read_labels(path)


def test_서비스가_세지_않은_회차의_라벨은_거절한다():
    rows = list(_all_rows())
    labels = {**rep_model.fake_labels(rows), ("normal_01", 99): rep_model.Label(1, "p0")}
    with pytest.raises(ValueError, match="99"):
        rep_model.train(rows, labels, seed=0, min_score=0.0, fake=True)
