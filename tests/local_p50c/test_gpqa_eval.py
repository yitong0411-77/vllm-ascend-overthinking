"""Offline contract tests for the paired GPQA collection."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "local_p50c"))
import run_gpqa_eval as run
import validate_edit_gpqa as gpqa


class GPQAEvalTest(unittest.TestCase):
    def setUp(self):
        self.row = {
            "record_id": "recOffline", "domain": "Physics", "question": "Choose a letter.",
            "options": dict(zip("ABCD", ["one", "two", "three", "four"])), "gold": "C",
        }
        self.output = {
            "id": "test-id", "model": "dsv", "finish_reason": "stop", "content": "Final answer: C",
            "reasoning": "Consider A and C.", "usage": {"completion_tokens": 42, "prompt_tokens": 99},
        }

    def test_only_last_content_line_counts(self):
        for text, expected in (
            ("Discussion.\nFinal answer: a.\n \n", "A"), ("**Answer: B**.", "B"),
            ("**Final answer:** **c**.", "C"), (r"\boxed{D}", "D"),
            ("D", "D"), ("Final answer: C or D", None),
            ("Final answer: C\nMaybe", None), ("A is wrong. C is correct.", None),
            ("", None), ("**B", None),
        ):
            with self.subTest(text=text):
                self.assertEqual(gpqa.extract_answer(text), expected)
        metrics = gpqa.grade(self.output | {"content": "", "reasoning": "Final answer: C"}, self.row)
        self.assertTrue(metrics["unparseable"])
        self.assertFalse(metrics["correct"])

    def test_cap_is_part_of_normal_evaluation(self):
        capped = self.output | {"finish_reason": "length",
                                "usage": self.output["usage"] | {"completion_tokens": 131072}}
        metrics = gpqa.grade(capped, self.row)
        self.assertTrue(metrics["correct"])
        self.assertTrue(metrics["length_finish"])
        self.assertEqual(metrics["completion_tokens"], 131072)
        with self.assertRaises(ValueError):
            gpqa.grade(capped | {"finish_reason": None}, self.row)
        with self.assertRaises(ValueError):
            gpqa.unpack_completion({"choices": [{"message": {}}]})

    def test_http_retry_checkpoint_and_resume(self):
        identity = {"pid": 123, "checkpoint": "/mock/w4a8", "start_ticks": 1}
        epoch = gpqa.fingerprint(identity)
        qid = self.row["record_id"]
        manifest = {"request_sha256": {qid: gpqa.fingerprint(gpqa.request_body(self.row))},
                    "models": {"w4a8": {"checkpoint": identity["checkpoint"]}}}
        budget = {"request_sha256": manifest["request_sha256"], "prompt_tokens": {qid: 99}}
        failure = HTTPError("http://localhost", 503, "offline", {}, None)
        result = (self.output, gpqa.grade(self.output, self.row))
        with TemporaryDirectory() as tmp, patch.object(run, "RUN", Path(tmp)), \
                patch.object(run, "live_identity", return_value=identity), \
                patch.object(gpqa, "collect", side_effect=[failure, result]) as call:
            stage = run.samples_dir("w4a8")
            gpqa.write_json(stage / "epochs" / f"{epoch}.json", identity)
            gpqa.write_json(stage / "tokenizer-budget.json", budget)
            gpqa.write_json(run.RUN / "tokenizer-budget.json", budget)
            stop = Mock(spec=Event)
            stop.is_set.return_value = stop.wait.return_value = False
            self.assertFalse(run.load_records("w4a8", {qid: self.row}, manifest, "group"))
            path = run.collect_one("w4a8", self.row, manifest | budget, identity, epoch, "group", stop)
            self.assertEqual(call.call_count, 2)
            done = run.load_records("w4a8", {qid: self.row}, manifest, "group")
            self.assertFalse({qid: self.row}.keys() - done.keys())
            self.assertTrue(done[qid]["metrics"]["correct"])
            gpqa.write_json(path, gpqa.read_json(path) | {"request_sha256": "tampered"})
            with self.assertRaises(run.Conflict):
                run.load_records("w4a8", {qid: self.row}, manifest, "group")

    def test_service_identity_change_quarantines_output(self):
        identity = {"pid": 123, "checkpoint": "/mock/w4a8", "start_ticks": 1}
        result = (self.output, gpqa.grade(self.output, self.row))
        with TemporaryDirectory() as tmp, patch.object(run, "RUN", Path(tmp)), \
                patch.object(run, "live_identity", side_effect=[identity, identity | {"pid": 124}]), \
                patch.object(gpqa, "collect", return_value=result):
            with self.assertRaises(run.Conflict):
                run.collect_one("w4a8", self.row, {}, identity, "epoch", "group", Event())
            stage = run.samples_dir("w4a8")
            self.assertFalse(list(stage.glob("question-*.json")))
            self.assertEqual(len(list((stage / "quarantine").glob("*.json"))), 1)

    def test_watchdog_distinguishes_long_work_from_a_stall(self):
        state = {"phase": "collecting", "service": {"pid": 123}}
        service = {"health": "ready", "identity": {"pid": 123}, "running": 1, "waiting": 0}
        with TemporaryDirectory() as tmp, patch.object(
            run, "PAUSE", Path(tmp) / "watchdog.pause"
        ):
            self.assertEqual(run.choose_action(state, service, True, 479, 0)[0], "healthy")
            self.assertEqual(run.choose_action(state, service, True, 480, 0)[0], "replace")
            self.assertEqual(run.choose_action(state, {"health": "conflict"}, True, 999, 0)[0], "conflict")
            self.assertEqual(run.choose_action(state, {"health": "absent"}, True, 999, 120)[0], "resume")

    def test_worker_runs_both_arms_then_restores(self):
        qid = self.row["record_id"]
        models = {arm: {"checkpoint": f"/mock/{arm}"} for arm in run.ARMS}
        manifest = {"models": models, "request_sha256": {
            qid: gpqa.fingerprint(gpqa.request_body(self.row)),
        }}
        rotations = []

        def rotate(label, checkpoint, allowed, transition):
            rotations.append((label, checkpoint))
            return len(rotations)

        def identity(pid, checkpoint):
            return {"pid": pid, "checkpoint": checkpoint, "start_ticks": pid}

        with TemporaryDirectory() as tmp, patch.object(run, "RUN", Path(tmp)), \
                patch.object(run, "sweep", SimpleNamespace(rotate=rotate), create=True), \
                patch.object(run, "checked_service", return_value=None), \
                patch.object(run, "assert_npu_owned"), \
                patch.object(run, "live_identity", side_effect=identity), \
                patch.object(run, "process_identity", side_effect=identity), \
                patch.object(gpqa, "token_budget", return_value={qid: 99}), \
                patch.object(gpqa, "collect", return_value=(self.output, gpqa.grade(self.output, self.row))), \
                patch.object(gpqa, "SAMPLES", 1), patch.object(gpqa, "report") as report:
            run.run_worker({qid: self.row}, manifest)
            self.assertEqual(rotations, [("w4a8", "/mock/w4a8"), ("alpha5", "/mock/alpha5"),
                                         ("restore", "/mock/w4a8")])
            report.assert_called_once()
            self.assertEqual(run.read_status()["phase"], "complete")
            self.assertEqual(run.read_status()["verified_groups"], list(run.ARMS))
            self.assertEqual(run.read_status()["service"]["checkpoint"], "/mock/w4a8")
            self.assertTrue(all(run.record_path(arm, qid).exists() for arm in run.ARMS))

    def test_report_requires_full_pairs_and_writes_three_artifacts(self):
        rows = {}
        results = {"w4a8": {}, "alpha5": {}}
        ids = iter([*sorted(gpqa.SOURCE_DUPLICATES), *(f"recSynthetic{i}" for i in range(196))])
        for domain, count in gpqa.DOMAINS.items():
            for _ in range(count):
                qid = next(ids)
                rows[qid] = self.row | {"record_id": qid, "domain": domain}
                for arm, tokens in (("w4a8", 30), ("alpha5", 20)):
                    results[arm][qid] = {"metrics": gpqa.grade(
                        self.output | {"usage": {"completion_tokens": tokens, "prompt_tokens": 99}},
                        rows[qid],
                    )}
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(ValueError):
                gpqa.report(folder, {}, rows, results | {"alpha5": {}})
            self.assertFalse((folder / "REPORT.md").exists())
            gpqa.report(folder, {}, rows, results)
            self.assertEqual(len((folder / "paired.csv").read_text().splitlines()), 199)
            self.assertTrue((folder / "REPORT.md").exists())
            report = gpqa.read_json(folder / "report.json")
            self.assertTrue(report["observed_benefit"])
            self.assertEqual(report["intervals"]["mean_delta_tokens_95"], [-10, -10])


if __name__ == "__main__":
    unittest.main()
