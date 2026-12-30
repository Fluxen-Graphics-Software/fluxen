import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "scripts" / "run_with_timeout.py"


class RunWithTimeoutTests(unittest.TestCase):
    def run_runner(self, *args, timeout=3, env=None):
        return subprocess.run(
            [sys.executable, str(RUNNER), *map(str, args)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )

    def test_forwards_exit_code_and_environment(self):
        result = self.run_runner(
            "--timeout-seconds", "2", "--", sys.executable, "-c",
            "import os,sys; print(os.environ['BATCH_MARKER']); sys.exit(7)",
            env={**os.environ, "BATCH_MARKER": "preserved"},
        )
        self.assertEqual(result.returncode, 7, result.stderr)
        self.assertEqual(result.stdout.strip(), "preserved")

    def test_timeout_terminates_the_command(self):
        result = self.run_runner(
            "--timeout-seconds", "0.2", "--", sys.executable, "-c", "import time; time.sleep(5)"
        )
        self.assertEqual(result.returncode, 124, result.stderr)
        self.assertIn("timed out after 0.2 seconds", result.stderr)

    @unittest.skipUnless(os.name == "posix", "process group cleanup requires POSIX")
    def test_timeout_kills_descendant_that_ignores_term(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            marker = Path(temp_dir) / "child-survived"
            child_code = (
                "import pathlib,signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                f"time.sleep(0.5); pathlib.Path({str(marker)!r}).touch()"
            )
            parent_code = (
                "import subprocess,sys,time; "
                f"subprocess.Popen([sys.executable, '-c', {child_code!r}]); "
                "time.sleep(5)"
            )
            result = self.run_runner(
                "--timeout-seconds", "0.25", "--termination-grace-seconds", "0.1", "--",
                sys.executable, "-c", parent_code,
            )
            time.sleep(0.6)
            self.assertEqual(result.returncode, 124, result.stderr)
            self.assertFalse(marker.exists(), "timed-out command left its descendant running")

    @unittest.skipUnless(os.name == "posix", "process group cleanup requires POSIX")
    def test_nested_supervisor_stops_grandchild_before_release(self):
        for timeout in ("0.3", "6"):
            with self.subTest(inner_timeout=timeout):
                self.check_nested_timeout(timeout)

    def check_nested_timeout(self, timeout):
        with tempfile.TemporaryDirectory() as temp_dir:
            marker = Path(temp_dir) / "survived"
            child = ("import pathlib,signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                     f"time.sleep(0.9); pathlib.Path({str(marker)!r}).touch()")
            inner = [sys.executable, str(RUNNER), "--timeout-seconds", timeout, "--",
                     sys.executable, "-c", child]
            parent = f"import subprocess; subprocess.run({inner!r}, timeout=8)"
            result = self.run_runner("--timeout-seconds", "0.5", "--termination-grace-seconds",
                                     "0.2", "--", sys.executable, "-c", parent)
            self.assertEqual(result.returncode, 124, result.stderr)
            time.sleep(0.7)
            self.assertFalse(marker.exists())

    def test_rejects_non_positive_timeout(self):
        result = self.run_runner("--timeout-seconds", "0", "--", sys.executable, "-c", "pass")
        self.assertEqual(result.returncode, 2)
        self.assertIn("must be finite and greater than zero", result.stderr)


if __name__ == "__main__":
    unittest.main()
