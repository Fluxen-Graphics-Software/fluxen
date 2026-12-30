"""Contract fixtures for affected checks, test diagnostics and native replay."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import test_budget
import test_diagnostics
import test_inventory
import test_plan


OUTPUT = """running 2 tests
test one ... ok
test two ... ok

test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s
"""


class TestEvidence(unittest.TestCase):
    def test_partial_and_changed_results_block_replay(self):
        expected = test_diagnostics.parse(OUTPUT)
        self.assertEqual(expected["rows"], ["one", "two"])
        for bad in (OUTPUT.split("test result")[0], OUTPUT.replace("2 passed", "1 passed"),
                    OUTPUT.replace("2 tests", "0 tests"), OUTPUT.replace("2 passed", "0 passed")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                test_diagnostics.parse(bad)
        with self.assertRaisesRegex(ValueError, "changed"):
            test_diagnostics.compare("lib", test_diagnostics.parse(OUTPUT.replace("two", "one")), expected)

    def test_skipped_gpu_and_zero_python_cases(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "output.log"
            log.write_text(OUTPUT + "skipping GPU fixture: no adapter\n")
            result = test_diagnostics.summarize(log, 0, 1)
            self.assertEqual(result["classification"], "skipped")
            self.assertEqual(result["skipped"], 1)
            log.write_text("Ran 0 tests in 0.001s\n\nOK\n")
            self.assertEqual(test_diagnostics.summarize(log, 0, 0)["classification"], "incomplete")
            self.assertEqual(test_diagnostics.summarize(log, 124, 1)["classification"], "timeout")

    def test_assertions_preserve_first_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "output.log"
            log.write_text("test one ... FAILED\nthread 'one' panicked at src/lib.rs:34:2:\n"
                           "assertion failed: output == expected\n")
            failure = test_diagnostics.summarize(log, 101, 2)
            self.assertEqual(failure["classification"], "failed")
            self.assertIn("src/lib.rs:34:2", failure["failures"][0])


class TestSelection(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.metadata = {"workspace_root": folder.name, "workspace_members": ["a", "b"], "packages": []}
        for name in ("a", "b"):
            directory = self.root / name
            directory.mkdir()
            source = directory / "lib.rs"
            source.touch()
            target = dict(name=name, kind=["lib"], src_path=str(source), test=True)
            dependencies = [{"path": str(self.root / "a")}] if name == "b" else []
            self.metadata["packages"].append(dict(id=name, name=name, targets=[target],
                                                  manifest_path=str(directory / "Cargo.toml"),
                                                  dependencies=dependencies))
        self.impact = (["processes/A.json"], ["contracts/B.json"])

    def test_transitive_and_unknown_paths(self):
        plan = test_plan.make_plan(self.metadata, ["a/lib.rs"], self.impact)
        self.assertEqual(plan["affected_packages"], ["a", "b"])
        self.assertEqual(plan["contracts"], ["contracts/B.json"])
        for path in ("a/removed.rs", "unknown.dat"):
            self.assertEqual(test_plan.make_plan(self.metadata, [path], self.impact)["scope"], "workspace")

    def test_documentation_and_tooling_are_separate(self):
        for path, scope in (("docs/guide.md", "docs"), ("scripts/test_budget.py", "tooling")):
            file = self.root / path
            file.parent.mkdir()
            file.touch()
            self.assertEqual(test_plan.make_plan(self.metadata, [path], ([], []))["scope"], scope)

    def test_inventory_rejects_missing_and_duplicate_harnesses(self):
        selected = test_inventory.selection(self.metadata)
        self.assertEqual(sorted(selected), ["a:a", "b:b"])
        artifact = {"reason": "compiler-artifact", "package_id": "a", "profile": {"test": True},
                    "target": self.metadata["packages"][0]["targets"][0], "executable": sys.executable}
        with self.assertRaisesRegex(ValueError, "Missing"):
            test_inventory.materialize(self.metadata, selected, [artifact])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            test_inventory.materialize(self.metadata, selected, [artifact, artifact])

    def test_native_reference_rejects_missing_target(self):
        binary = self.root / "test-a"
        log = f"     Running unittests lib.rs ({binary})\n{OUTPUT}"
        programs = {"a:a": binary, "b:b": self.root / "test-b"}
        with self.assertRaisesRegex(ValueError, "Missing"):
            test_budget.reference(programs, log)

    def test_failed_lap_stops_before_next_run(self):
        with patch.object(test_inventory, "fingerprint", return_value="fixed"), patch.object(
                test_budget, "run_suite", side_effect=ValueError("budget")) as suite:
            with self.assertRaisesRegex(ValueError, "budget"):
                test_budget.measure({}, {}, self.root, 3, 60)
            self.assertEqual(suite.call_count, 1)


if __name__ == "__main__":
    unittest.main()


class LauncherEvidence(unittest.TestCase):
    def test_receipt_requires_complete_harnesses(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "output.log"
            for partial in (OUTPUT.splitlines()[-1], OUTPUT.replace("test one ... ok", ""),
                            OUTPUT + "running 1 test\n", OUTPUT.replace("running 2", "running 1")):
                log.write_text(partial)
                with self.subTest(partial=partial):
                    self.assertEqual(test_diagnostics.summarize(log, 0, 0)["classification"], "incomplete")
            log.write_text(OUTPUT.replace("two ... ok", "two ... ignored")
                           .replace("0 ignored", "1 ignored").replace("2 passed", "1 passed"))
            result = test_diagnostics.summarize(log, 0, 0)
            self.assertEqual((result["executed"], result["skipped"]), (1, 1))

            log.write_text(OUTPUT + "SKIP no adapter\nFluxen tests: 2 passed, 0 skipped\n")
            self.assertEqual(test_diagnostics.summarize(log, 0, 0, aggregate=True)["classification"], "skipped")
            log.write_text("Fluxen tests: 2 passed, 0 skipped\n")
            self.assertEqual(test_diagnostics.summarize(log, 0, 0)["classification"], "incomplete")

    def test_long_probe_has_complete_receipt(self):
        import contextlib
        import io
        def successful_run(command, log, **kwargs):
            log.write_text(OUTPUT.replace("one", "a" * 5000))
            return 0
        with tempfile.TemporaryDirectory() as folder, patch.object(test_inventory, "execute", successful_run):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(test_budget.probe(["x:y"], {"x:y": "path"}, Path(folder), {"x": folder}), 0)
            log = Path(folder) / "combined.log"
            log.write_text(output.getvalue())
            result = test_diagnostics.summarize(log, 0, 0, aggregate=True)
            self.assertEqual((result["classification"], result["executed"]), ("passed", 2))
