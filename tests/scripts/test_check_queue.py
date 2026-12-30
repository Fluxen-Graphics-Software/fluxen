"""Integration contracts for the local check dispatcher."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path


@unittest.skipUnless(os.name == "posix", "the check queue uses POSIX advisory locks")
class CheckQueueTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        scripts = Path(__file__).resolve().parents[2] / "scripts"
        (self.root / "scripts").mkdir()
        for name in ("run_with_timeout.py", "check_queue.py"):
            if (scripts / name).exists():
                shutil.copy(scripts / name, self.root / "scripts")

    def cli(self, *args, expected=0):
        result = subprocess.run(
            [sys.executable, "scripts/check_queue.py", *args], cwd=self.root, env=dict(os.environ, HOME=str(self.root)), timeout=8,
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, expected, result.stderr)
        return json.loads(result.stdout) if result.stdout else None

    def job(self, batch="cpu", code="print('ok')", timeout="5"):
        return ["--wave", "w01", "--batch", batch, "--input", "rev-1",
                "--timeout-seconds", timeout, "--", sys.executable, "-c", code]

    def test_exact_approval_and_single_result_per_batch(self):
        job = self.job()
        self.cli("run", *job, expected=2)
        for subscriber in ("a", "b", "b"):
            self.cli("submit", "--subscriber", subscriber, *job)
        for changed in (self.job(code="pass"), self.job(timeout="10")):
            self.cli("run", *changed, expected=2)
        wrong_input = job.copy()
        wrong_input[5] = "rev-2"
        self.cli("run", *wrong_input, expected=2)
        self.assertEqual(self.cli("status")[0]["status"], "queued")
        result = self.cli("run", *job)
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["subscribers"], ["a", "b"])
        self.assertEqual((self.root / result["log"]).read_text().strip(), "ok")
        self.assertGreater(result["elapsed_seconds"], 0)
        self.cli("run", *job, expected=2)
        for subscriber in ("a", "b"):
            self.assertEqual(self.cli("status", "--subscriber", subscriber), [result])
        self.assertEqual(self.cli("status", "--subscriber", "c"), [])

    def test_exit_timeout_and_bad_inputs(self):
        for job, code, status in (
            (self.job("fail", "raise SystemExit(7)"), 7, "failed"),
            (self.job("slow", "import time; time.sleep(10)", "0.15"), 124, "timeout"),
        ):
            self.cli("submit", "--subscriber", "a", *job)
            result = self.cli("run", *job, expected=code)
            self.assertEqual((result["exit_code"], result["status"]), (code, status))
        for bad in (self.job("../bad"), self.job(timeout="nan"), self.job(timeout="0")):
            self.cli("submit", "--subscriber", "a", *bad, expected=2)
        self.assertEqual(len(self.cli("status")), 2)

    def wait_for_marker(self, name):
        deadline = time.monotonic() + 3
        while not (self.root / name).exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertTrue((self.root / name).exists(), name)

    def test_contention_and_interruption(self):
        first = self.job("first", """
import pathlib, signal, time
def clean_up(*args):
    pathlib.Path("stopping").touch()
    time.sleep(0.6)
    raise SystemExit(0)
signal.signal(signal.SIGTERM, clean_up)
pathlib.Path("ready").touch()
time.sleep(10)
""")
        second = self.job("second")
        self.cli("submit", "--subscriber", "a", *first)
        with subprocess.Popen([sys.executable, "scripts/check_queue.py", "run", *first],
                              cwd=self.root, env=dict(os.environ, HOME=str(self.root)), stdout=subprocess.PIPE, text=True) as worker:
            try:
                self.wait_for_marker("ready")
                self.cli("submit", "--subscriber", "b", *first)
                self.cli("submit", "--subscriber", "a", *second)
                self.cli("run", *second, expected=75)
                worker.terminate()
                self.wait_for_marker("stopping")
            finally:
                worker.terminate()
                worker.wait(timeout=5)
        self.assertEqual(worker.returncode, 143)
        self.assertEqual(self.cli("status", "--subscriber", "b")[0]["status"], "interrupted")
        self.cli("run", *first, expected=2)
        self.assertEqual(self.cli("run", *second)["status"], "passed")

    def test_dispatcher_crash_requires_explicit_recovery(self):
        job = self.job("crash", """
import pathlib, time
pathlib.Path("ready").touch()
while not pathlib.Path("release").exists():
    time.sleep(0.02)
""")
        successor = self.job("after")
        for request in (job, successor):
            self.cli("submit", "--subscriber", "a", *request)
        with subprocess.Popen([sys.executable, "scripts/check_queue.py", "run", *job],
                              cwd=self.root, env=dict(os.environ, HOME=str(self.root)), stdout=subprocess.PIPE) as worker:
            try:
                self.wait_for_marker("ready")
            finally:
                worker.kill()
                worker.wait(timeout=5)
        try:
            self.cli("abandon", *job, expected=75)
        finally:
            (self.root / "release").touch()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            result = subprocess.run(
                [sys.executable, "scripts/check_queue.py", "run", *successor],
                cwd=self.root, env=dict(os.environ, HOME=str(self.root)), timeout=5, capture_output=True,
            )
            if result.returncode != 75:
                break
            time.sleep(0.05)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(self.cli("abandon", *job)["status"], "interrupted")
        self.assertEqual(self.cli("run", *successor)["status"], "passed")


if __name__ == "__main__":
    unittest.main()
