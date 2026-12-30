"""Exercise the session launcher with actual bounded local checks and disposable state."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest


class LauncherTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.home = Path(directory.name).resolve()
        self.root = self.home / "checkout"
        self.test = "tests/scripts/test_demo.py"
        self.source = self.root / self.test
        self.source.parent.mkdir(parents=True)
        self.source.write_text("import unittest\nclass Test(unittest.TestCase):\n def test_demo(self): pass\n")
        shutil.copytree(Path(__file__).resolve().parents[2] / "scripts", self.root / "scripts")

    def cli(self, *args, session="a", code=0, script="agent_checks"):
        result = subprocess.run([sys.executable, "-B", f"scripts/{script}.py", *args],
                                env=dict(os.environ, HOME=str(self.home), CODEX_THREAD_ID=session),
                                cwd=self.root, timeout=10, capture_output=True, text=True)
        self.assertEqual(result.returncode, code, result.stderr + result.stdout)
        return json.loads(result.stdout) if result.stdout else None

    def request(self, stage="green", **kwargs):
        return self.cli("request", "--stage", stage, "demo", "python", self.test, **kwargs)["id"]

    def test_python_pair_preflight_and_recovery(self):
        pair = ["demo", self.test]
        self.cli("request-python", *pair, "other", "missing.py", code=2)
        store = self.home / ".cache/fluxen/checks"
        self.assertFalse(store.exists())
        self.assertEqual(self.cli("recover-python", *pair)["matches"], [])
        self.assertFalse(store.exists())
        result = self.cli("request-python", *pair, "other", self.test)
        self.assertEqual(len(result["handles"]), 2)
        self.source.unlink()
        matches = self.cli("recover-python", *pair)["matches"]
        self.assertEqual([item["id"] for item in matches], result["handles"][:1])
        self.assertEqual(self.cli("recover-python", *pair, session="other")["matches"], [])

    def test_busy_run_submits_and_only_runs_the_approved_turn(self):
        before = self.request()
        lock = self.home / ".cache/fluxen/checks/dispatcher.lock"
        with lock.open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            handle = self.cli("run", "demo", "python", self.test, code=75)["id"]
        self.cli("drain", "--only", handle)
        self.cli("status", before, code=75)
        run = self.cli("status", handle, "--compact")["attempts"][0]
        self.assertGreaterEqual(run["queue_seconds"], 0)
        self.assertGreaterEqual(run["input_seconds"], 0)
        self.assertGreaterEqual(run["verification_seconds"], 0)

    def test_local_digest_and_private_record(self):
        script = self.root / ".planning/demo/feature/probe.py"
        script.parent.mkdir(parents=True)
        script.write_text("import sys\nprint(sys.argv[1])")
        args = ["local", "--reason", "probe", "--sha256", hashlib.sha256(script.read_bytes()).hexdigest(),
                "demo", str(script.relative_to(self.root)), "sample"]
        result = self.cli(*args)
        self.assertEqual(Path(result["log"]).read_text().strip(), "sample")
        self.assertEqual(self.cli("status"), [])
        script.write_text("raise SystemExit(4)")
        self.cli(*args, code=2)

    def test_restored_input_cannot_revalidate_pinned_green(self):
        handle = self.request()
        initial = self.source.read_text()
        self.source.write_text("# temporary change")
        self.source.write_text(initial)
        self.cli("drain", "--only", handle, code=1)
        self.assertEqual(self.cli("status", handle, code=1)["status"], "changed")

    def test_existing_report_export_and_first_error(self):
        self.source.write_text(self.source.read_text().replace("pass", "self.fail('contract')"))
        handle = self.cli("run", "demo", "python", self.test, code=1)["id"]
        run = self.cli("status", handle, "--compact", code=1)["attempts"][0]
        self.assertIn("FAIL:", run["first"])
        self.assertGreaterEqual(run["first_seconds"], 0)
        report = self.root / ".planning/demo/feature/handoffs/validator/w01/r01/REPORT.md"
        report.parent.mkdir(parents=True)
        report.write_text("Review")
        args = ["export", handle, str(report), "--id", "w01-F01"]
        result = self.cli(*args)
        self.assertEqual(self.cli(*args), result)
        self.assertEqual(report.read_text(), "Review")
        self.assertEqual(json.loads(Path(result["draft"]).read_text())["entries"][0]["status"], "needs-review")
        self.cli(*args[:-1], "different", code=2)

    def test_approved_recipes_and_keep_going(self):
        for target in ("architecture-check", "test-affected", "test-budget", "test-inventory",
                       "boundary-check", "review-lint"):
            self.cli("request", "demo", "make", target)
        handle = self.cli("request", "--keep-going", "demo", "cargo", "fluxen", "fluxen-core")["id"]
        self.assertEqual(self.cli("status", handle, code=75)["kind"], "cargo-keep-going")
        self.cli("request", "--keep-going", "demo", "python", self.test, code=2)

    def test_successful_check_cleans_its_background_process(self):
        marker = self.root / ".planning" / "leaked"
        marker.parent.mkdir()
        self.source.write_text(self.source.read_text().replace("pass", f"""
  import subprocess, sys
  subprocess.Popen([sys.executable, "-c", "import pathlib,time; time.sleep(0.5); "
                    "pathlib.Path({str(marker)!r}).touch()"], stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
"""))
        self.cli("run", "demo", "python", self.test, code=1)
        time.sleep(0.6)
        self.assertFalse(marker.exists())

    def test_bound_receipt_and_handoff(self):
        handle = self.request()
        self.cli("status", handle, code=75)
        self.cli("drain", "--only", handle)
        receipt = self.cli("status", handle)
        self.assertEqual(receipt["status"], "passed")
        run = receipt["attempts"][0]["result"]
        self.assertIn("Ran 1 test", Path(run["log"]).read_text())
        self.assertGreater(run["timeout_seconds"], 0)
        self.assertIn(self.source.name, run["command"])
        evidence = ".planning/demo/feature/handoffs/validator/w01/r01"
        self.cli("export", handle, evidence, "--id", "w01-F01")
        folder = self.root / evidence
        self.assertEqual(json.loads((folder / "receipt.json").read_text()), receipt)
        self.assertIn(handle, (folder / "REPORT.md").read_text())
        self.cli("export", handle, evidence, "--id", "w01-F01", code=2)

        draft = json.loads((folder / "handoff.json").read_text())
        self.assertEqual(draft["entries"][0]["status"], "needs-review")
        self.assertEqual(draft["entries"][0]["evidence"][1],
                         "handoffs/validator/w01/r01/receipt.json")

        audit = folder.parents[3]
        (audit / "task.json").write_text(json.dumps({"task_id": "demo"}))
        index = [sys.executable, "scripts/index_handoffs.py", str(audit), "--record",
                 "handoffs/validator/w01/r01/handoff.json"]
        result = subprocess.run(index, cwd=self.root, timeout=5, capture_output=True)
        self.assertIn(b"Invalid status", result.stderr)
        draft["entries"][0]["status"] = "verified"
        (folder / "handoff.json").write_text(json.dumps(draft))
        result = subprocess.run([*index, "--expect", "w01-F01=verified"], cwd=self.root,
                                timeout=5, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_skip_is_visible_and_unexecuted_module_fails(self):
        initial = self.source.read_text()
        self.source.write_text(initial.replace("pass", "self.skipTest('no adapter')"))
        skipped = self.request()
        self.cli("drain", "--only", skipped, code=1)
        result = self.cli("status", skipped, "--failures", code=1)
        self.assertIn("skipped=1", str(result))
        self.source.write_text(initial)
        pending = self.request()
        self.cli("cancel", pending)
        self.cli("export", pending, ".planning/demo/feature/handoffs/validator/w01/r01",
                 "--id", "w01-F01", code=2)

    def test_empty_test_run_cannot_pass(self):
        self.source.write_text("# Empty test module")
        handle = self.request()
        self.cli("drain", "--only", handle, code=1)
        receipt = self.cli("status", handle, code=1)
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual(receipt["attempts"][0]["result"]["exit"], 0)

    def test_timeout_remains_a_failed_gate(self):
        self.source.write_text("import time\ntime.sleep(10)\n")
        timeout = ["--timeout-seconds", "0.3"]
        handle = self.cli("request", *timeout, "demo", "python", self.test)["id"]
        self.cli("drain", "--only", handle, code=2)
        self.cli("drain", *timeout, "--only", handle, code=124)
        receipt = self.cli("status", handle, code=1)
        self.assertEqual(receipt["attempts"][0]["result"]["exit"], 124)
        self.assertEqual(receipt["status"], "failed")

    def test_changed_before_and_during_execution(self):
        stale = self.request()
        self.source.write_text(self.source.read_text().replace("pass", "open('new.py','w').close()"))
        self.cli("drain", "--only", stale, code=1)
        self.assertEqual(self.cli("status", stale, code=1)["attempts"], [])
        drift = self.request("final")
        self.cli("drain", "--only", drift, code=1)
        self.assertEqual(self.cli("status", drift, code=1)["status"], "changed")

    def test_no_arbitrary_dispatch_and_sender_only_cancellation(self):
        for kind, target in (("python", "../test_other.py"), ("cargo", "--workspace"),
                             ("make", "clean"), ("integration", "bad:--all")):
            self.cli("request", "demo", kind, target, code=2)
        handle = self.request()
        self.cli("cancel", handle, session="b", code=2)
        self.cli("cancel", handle)
        self.assertEqual(self.cli("status", handle, code=1)["status"], "cancelled")

    def test_failed_red_and_fresh_green(self):
        initial = self.source.read_text()
        self.source.write_text(initial.replace("pass", "self.fail('missing contract')"))
        red = self.request("red")
        self.cli("drain", "--only", red, code=1)
        self.assertEqual(self.cli("status", red, code=1)["status"], "failed")
        self.source.write_text(initial)
        green = self.request()
        self.cli("drain", "--only", green)
        self.assertEqual(self.cli("status", green)["status"], "passed")

    def test_explicit_and_session_queues_share_one_user_slot(self):
        handle = self.request()
        with (self.home / ".cache/fluxen/checks/dispatcher.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.cli("drain", "--only", handle, code=75)
            self.cli("run", "--wave", "test", "--batch", "x", "--input", "a",
                     "--timeout-seconds", "2", "--", "true", script="check_queue", code=75)
        self.assertEqual(self.cli("status", handle, code=75)["status"], "pending")
