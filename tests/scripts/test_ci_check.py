"""Protect Make-based release checks and the repository agent entry points."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import ci_check


class WiringTests(unittest.TestCase):
    def setUp(self):
        self.source = (ROOT / "Makefile").read_text()

    def test_real_pipeline(self):
        ci_check.check(self.source)
        ci_check.check_agents(ROOT)

    def test_missing_or_unordered_gates_are_rejected(self):
        for bad in ("", "\t-$(MAKE) test\n", "\t$(MAKE) test || true\n",
                    "\t$(MAKE) test &\n", "\t$(MAKE) test lint\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ci_check.check(self.source.replace("\t$(MAKE) test\n", bad))
        with self.assertRaises(ValueError):
            ci_check.check(self.source.replace("ci: ##", "ci: test ##"))

    def test_unbounded_or_ineffective_checks_are_rejected(self):
        for needle in ("$(BOUNDED_COMMAND) $(CARGO) clippy", "scripts/run_with_timeout.py",
                       "scripts/architecture_map.py", "verify-examples", "MOTIONFORGE_REQUIRE_GPU=1",
                       "unittest discover", "--all-targets"):
            with self.subTest(needle=needle), self.assertRaises(ValueError):
                ci_check.check(self.source.replace(needle, "echo"))

    def test_exact_gate_commands_and_visible_skips(self):
        import agent_checks
        for kind, targets in (("cargo", ["fixture"]), ("integration", ["fixture:smoke"])):
            with self.subTest(kind=kind):
                self.assertIn("--show-output", agent_checks.command(kind, targets))
        for gate in ("test", "test-gpu-required"):
            with self.subTest(gate=gate):
                self.assertIn("--show-output", ci_check._recipe(self.source, gate))
        for path in ("scripts/architecture_map.py", "scripts/test_plan.py --run --fast"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                ci_check.check(self.source.replace(path, path + " || echo ignored"))

    def test_required_gpu_rejects_successful_process_with_skip(self):
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            fixture = Path(folder) / "cargo"
            for diagnostics, success in (("SKIP no device", False), ("", True)):
                fixture.write_text("#!/bin/sh\ncat <<'EOF'\nrunning 1 test\ntest adapter ... ok\n"
                                   + diagnostics + "\ntest result: ok. 1 passed; 0 failed; 0 ignored; "
                                   "0 measured; 0 filtered out; finished in 0.01s\nEOF\n")
                fixture.chmod(0o755)
                result = subprocess.run(["make", "test-gpu-required", f"CARGO={fixture}",
                                         "TEST_TIMEOUT_SECONDS=5"], cwd=ROOT, timeout=10,
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
                self.assertIn("test adapter ... ok", result.stdout, result.stderr)
                if not success:
                    self.assertIn("Required test coverage: skipped", result.stderr)
