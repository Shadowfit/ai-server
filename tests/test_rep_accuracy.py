"""횟수 정확도가 기준보다 나빠지면 막는다. 자료·측정은 `rep_accuracy.py`, 자료 설명은 `fixtures/rep_accuracy/README.md`."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from app.core.squat_counter import VIEW_HIDDEN_MESSAGE, SquatCounter
from app.models.pose import DeviceFrame
from scripts import accuracy_report
from tests import rep_accuracy as ra

_UPDATE = "cd ai-server && python -m tests.rep_accuracy --update"


class RepAccuracyTest(unittest.TestCase):
    def test_not_worse_than_baseline(self) -> None:
        now, base = ra.measure(), ra.load_baseline()
        self.assertEqual({c: set(r) for c, r in now.items()}, {c: set(r) for c, r in base.items()},
                         f"영상 목록과 기준이 다르다 — 영상을 더했으면 기준을 다시 저장한다: {_UPDATE}")
        for case, rate, before, after, verdict in ra.compare(now, base):
            with self.subTest(clip=case.clip, fps=rate):
                detail = f"{case.clip}({rate}): 정답 {case.truth}회, 기준 {before}회 → 지금 {after}회"
                self.assertNotEqual(verdict, "나빠짐", f"횟수 정확도가 나빠졌다 — {detail}")
                # 나아진 값을 저장하지 않으면 다음 변경이 그만큼 되돌려도 안 걸린다.
                self.assertNotEqual(verdict, "나아짐", f"좋아졌다! 새 기준을 저장해 커밋한다 — {detail}. {_UPDATE}")

    def test_view_cue_only_on_front_clips(self) -> None:
        """«45도로 서서» 안내가 정면 영상에서만 나온다 — 안내대로 찍은 사람에게 방향을 바꾸라고 하지 않는다."""
        told = set()
        for case in ra.load_cases():
            rec = ra._recording(case.path)
            for rate in ra.rates(case):
                counter = SquatCounter()
                for f in ra._sample(rec["frames"], rate):
                    lm = DeviceFrame(t_ms=round(f["t"] * 1000), lm=f["lm"]).landmarks()
                    counter.update(lm, f["t"], rec["aspect"])
                    if counter.coaching_event == VIEW_HIDDEN_MESSAGE:
                        told.add((case.clip, rate))
        # stock_05(정면)는 골반이 내려가지 않은 것으로 잡혀 이 신호로는 못 잡는다.
        self.assertEqual(told, {("stock_16", "15"), ("stock_16", "5"), ("stock_16", "2"), ("stock_03", "5")})

    def test_heel_and_fold_defects(self) -> None:
        """뒤꿈치 들림은 영상에서 실제로 들린 회차(stock_07 의 1회)에만, 상체 접힘은 어디에도 붙지 않는다."""
        found = {(c.clip, r, e.rep_count, e.feedback_type) for c in ra.load_cases() for r in ra.rates(c)
                 for e in ra.replay(c, r)[1] if e.feedback_type in ("HEEL_LIFT", "TRUNK_FOLD")}
        # 초당 2장에서는 바닥 장면이 적어 놓친다.
        self.assertEqual(found, {("stock_07", "15", 1, "HEEL_LIFT"), ("stock_07", "5", 1, "HEEL_LIFT")})

    def test_trunk_fold_on_recorded_wrong_form(self) -> None:
        """상체만 접은 실제 동작 4회에는 붙고, 뒤이어 상체를 세우고 얕게 앉은 2회에는 안 붙는다."""
        # 정답 횟수를 정하기 어려운 영상이라 cases.csv 에는 넣지 않는다 — 자세 판정에만 쓴다.
        clip = ra.Case("fold_01", ra.DATA / "fold_01.json.gz", True, "45deg", 0)
        for rate in ("15", "5"):
            with self.subTest(fps=rate):
                told = [e.feedback_type for e in ra.replay(clip, rate)[1] if e.type == "REP_COMPLETED"]
                self.assertEqual(told, ["TRUNK_FOLD"] * 4 + [None] * 2)

    def test_eval_is_scored_apart_from_dev(self) -> None:
        cases = [ra.Case("a", ra.DATA, True, "side", 5, "eval"), ra.Case("b", ra.DATA, True, "side", 3, "eval")]
        self.assertEqual(ra.score(cases, {"a": {"15": 5, "5": 4}, "b": {"15": 4}, "dev": {"15": 0}}), (2, 3, 1, 2))
        # 두 묶음이 다 비어 있지 않고, 직접 찍어 고치는 데 쓴 영상은 평가용에 없다.
        # «같음» 이 아니라 «포함» — 평가용을 보고 기준을 고치면 그 영상도 개발용으로 옮긴다.
        splits = {c.clip: c.split for c in ra.load_cases()}
        self.assertLessEqual({"normal_01", "normal_02", "shallow_01", "side_01"}, {c for c, s in splits.items() if s == "dev"})
        self.assertIn("eval", splits.values())

    def test_data_version_is_current(self) -> None:
        facts, saved = ra.clip_facts(ra.load_cases()), ra.load_dataset()
        self.assertEqual(ra.data_changes(saved["clips"], facts), [], "영상이나 정답이 바뀌었다 — 자료 버전을 올린다: "
                         'cd ai-server && python -m tests.rep_accuracy --new-data "바꾼 이유"')
        self.assertEqual(ra._digest(facts), saved["history"][-1]["hash"])
        self.assertTrue(all(c.pose_model for c in ra.load_cases()), "cases.csv 의 pose_model 이 비었다")

    def test_changing_one_answer_makes_a_new_data_version(self) -> None:
        cases, saved = list(ra.load_cases()), ra.load_dataset()
        with self.assertRaises(ValueError):
            ra.new_data_version(saved, ra.clip_facts(cases), "그대로", "2026-12-31")
        cases[0] = replace(cases[0], truth=4)
        entry = ra.new_data_version(saved, ra.clip_facts(cases[:-1]), "다시 셈", "2026-12-31")["history"][-1]
        self.assertEqual(entry["version"], f"d{len(saved['history']) + 1}")
        self.assertNotEqual(entry["hash"], saved["history"][-1]["hash"])
        self.assertEqual(entry["changes"], [f"{ra.load_cases()[-1].clip} 제외", f"{cases[0].clip} 정답 5 → 4"])

    def test_verify_explains_a_different_number(self) -> None:
        made = {"data": "d1", "pose_model": "m", "rule": "r1", "commit": "a"}
        old = {"provenance": made, "counts": {"a": {"15": 5}}}
        self.assertEqual(ra.verify(old, {"a": {"15": 5}}, {**made, "commit": "b"}), [])
        self.assertEqual(ra.verify(old, {"a": {"15": 4}}, {**made, "rule": "r2"}),
                         ["a: {'15': 5} → {'15': 4}", "판정 규칙: r1 → r2"])

    def test_interval_counts_clips_not_runs(self) -> None:
        cases = [ra.Case(n, ra.DATA, True, "side", 1) for n in "ab"]
        # 한 영상의 세 판이 함께 틀리면 구간은 0~100% 다. 여섯 판을 따로 셌다면 훨씬 좁게 나온다.
        self.assertEqual(ra.interval(cases, {"a": dict.fromkeys("123", 1), "b": dict.fromkeys("123", 0)}), (0.0, 1.0))
        self.assertIsNone(ra.interval(cases[:1], {"a": {"1": 1}}))

    def test_results_csv_is_readable_by_the_report(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "results.csv"
            ra.write_results(path, {"a": {"15": 3, "5": 2}})
            self.assertEqual(accuracy_report.load_results(path), {"a": {"count": 3, "reps": {}, "status": "ok"}})

    def test_verdict(self) -> None:
        for truth, before, now, expected in ((5, 5, 5, "같음"), (5, 3, 4, "나아짐"), (5, 4, 3, "나빠짐"), (0, 0, 1, "나빠짐"),
                                             (5, 4, 6, "나빠짐"), (5, 5, 6, "나빠짐")):
            with self.subTest(truth=truth, before=before, now=now):
                self.assertEqual(ra.verdict(truth, before, now), expected)


if __name__ == "__main__":
    unittest.main()
