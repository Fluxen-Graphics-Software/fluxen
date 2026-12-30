import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "index_handoffs.py"


class HandoffIndexTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.repo = Path(temporary.name).resolve()
        self.use_audit(".planning/example/general")

    def use_audit(self, relative_path):
        self.root = self.repo / relative_path
        self.root.mkdir(parents=True)
        self.write_json("task.json", {"task_id": "example"})
        self.index = self.root / "INDEX.json"

    def write_json(self, name, value):
        (self.root / name).write_text(json.dumps(value), encoding="utf-8")

    def submit(self, round_name="r01", *, status="complete", task_id="example",
               evidence=None, role="analyst", fields=None):
        directory = f"handoffs/{role}/w01/{round_name}"
        (self.root / directory).mkdir(parents=True, exist_ok=True)
        report = f"{directory}/REPORT.md"
        (self.root / report).write_text("Review evidence.\n", encoding="utf-8")
        manifest = f"{directory}/handoff.json"
        self.write_json(manifest, {
            "version": 1,
            "task_id": task_id,
            "entries": [{
                "id": "w01-analysis",
                "status": status,
                "decision": None,
                "decisionFile": None,
                "evidence": [report] if evidence is None else evidence,
                **(fields or {}),
            }],
        })
        return manifest

    def run_index(self, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPT), str(self.root), *args],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )

    def accept(self, manifest):
        result = self.run_index("--record", manifest)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_accepts_each_gsd_pipeline(self):
        for pipeline in ("bugfix", "optimization", "feature"):
            with self.subTest(pipeline=pipeline):
                self.use_audit(f".planning/example/{pipeline}")
                self.accept(self.submit())

    def test_rejects_unknown_pipeline_and_legacy_audit_scope(self):
        for scope in (".planning/example/unknown", "session/audits/2026-12-16/example"):
            with self.subTest(scope=scope):
                self.use_audit(scope)
                result = self.run_index("--record", self.submit())
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(".planning/<task-key>/<pipeline>", result.stderr)
                self.assertFalse(self.index.exists())

    def test_accepts_a_wave_in_order_or_publishes_nothing(self):
        first = self.submit(status="answered", role="investigator")
        second = self.submit(status="reviewed", role="independent-reviewer")
        wrong = self.submit(status="verified", task_id="other", role="validator")
        failed = self.run_index("--record", wrong, "--record", first)
        self.assertEqual(failed.returncode, 1, failed.stderr)
        self.assertFalse(self.index.exists())
        accepted = self.run_index("--record", first, "--record", second, "--record", first,
                                  "--expect", "w01-analysis=reviewed")
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        entries = json.loads(self.index.read_text())["entries"]
        self.assertEqual([item["handoff"] for item in entries], [first, second])
        before = self.index.read_bytes()
        last = self.submit(status="verified", role="coordinator")
        failed = self.run_index("--record", last, "--record", wrong)
        self.assertEqual(failed.returncode, 1, failed.stderr)
        self.assertEqual(self.index.read_bytes(), before)

    def test_records_retry_in_order_and_replay_is_idempotent(self):
        first = self.submit(status="blocked")
        self.accept(first)
        second = self.submit("r02")
        self.accept(second)
        before = self.index.read_bytes()
        self.accept(first)
        self.assertEqual(self.index.read_bytes(), before)
        entries = json.loads(before)["entries"]
        self.assertEqual([item["handoff"] for item in entries], [first, second])
        self.assertEqual([item["status"] for item in entries], ["blocked", "complete"])
        self.assertEqual({item["id"] for item in entries}, {"w01-analysis"})
        result = self.run_index()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_rejects_wrong_task_and_escaping_evidence_without_changing_index(self):
        self.accept(self.submit())
        before = self.index.read_bytes()
        for options, diagnostic in [
            ({"task_id": "different"}, "Wrong task"),
            ({"evidence": ["../outside.md"]}, "Unsafe evidence path"),
            ({"evidence": ["task.json"]}, "Missing local Markdown report"),
        ]:
            with self.subTest(diagnostic=diagnostic):
                rejected = self.submit("r02", **options)
                result = self.run_index("--record", rejected)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(diagnostic, result.stderr)
                self.assertEqual(self.index.read_bytes(), before)

    def test_resume_rejects_a_rewritten_manifest(self):
        manifest = self.submit()
        self.accept(manifest)
        self.submit(status="blocked")
        result = self.run_index()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("Index differs from accepted handoffs", result.stderr)

    def test_resume_rejects_a_missing_report(self):
        manifest = self.submit()
        self.accept(manifest)
        (self.root / manifest).with_name("REPORT.md").unlink()
        result = self.run_index()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("Missing or empty evidence", result.stderr)

    def test_resume_checks_latest_stage_across_roles(self):
        self.use_audit(".planning/example/bugfix")
        red = self.submit(status="red", role="test-implementer")
        self.accept(red)
        green = self.submit(status="green", role="validator")
        self.accept(green)
        before = self.index.read_bytes()
        self.assertEqual(self.run_index("--expect", "w01-analysis=green").returncode, 0)
        for expectation in ("w01-analysis=red", "w01-missing=green"):
            with self.subTest(expectation=expectation):
                result = self.run_index("--expect", expectation)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(expectation.split("=")[0], result.stderr)
        review = self.submit(status="reviewed", role="reviewer")
        result = self.run_index("--record", review, "--expect", "w01-analysis=verified")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(self.index.read_bytes(), before)
        self.assertEqual([item["handoff"] for item in json.loads(before)["entries"]], [red, green])

    def test_optimization_candidate_must_match_work_id(self):
        self.use_audit(".planning/example/optimization")
        path = "handoffs/analyst/w01/r01/candidates.json"
        manifest = self.submit(status="discovered", fields={"candidateFile": path})
        for candidates in ([{"id": "other"}], [{"id": "w01-analysis"}, {"id": "w01-analysis"}]):
            self.write_json(path, {"version": 1, "candidates": candidates})
            result = self.run_index("--record", manifest)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertFalse(self.index.exists())
        self.write_json(path, {"version": 1, "candidates": [{"id": "w01-analysis"}]})
        self.accept(manifest)
        before = self.index.read_bytes()
        for invalid_path in ("../candidates.json", "handoffs/absent.json"):
            bad = self.submit("r02", status="discovered", fields={"candidateFile": invalid_path})
            result = self.run_index("--record", bad)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertEqual(self.index.read_bytes(), before)

    def test_rejects_a_candidate_file_in_general(self):
        path = "handoffs/analyst/w01/r01/candidates.json"
        manifest = self.submit(fields={"candidateFile": path})
        self.write_json(path, {"version": 1, "candidates": [{"id": "w01-analysis"}]})
        result = self.run_index("--record", manifest)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("optimization", result.stderr)
        self.assertFalse(self.index.exists())


if __name__ == "__main__":
    unittest.main()
