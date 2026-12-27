import importlib.util
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("affected_checks", ROOT / "scripts/select_affected_checks.py")
impact = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(impact)


def package(name, directory, deps=(), tests=()):
    return {
        "name": name,
        "manifest_path": f"/work/{directory}/Cargo.toml",
        "dependencies": [{"name": n, "path": f"/work/{d}", "kind": k, "optional": o} for n, d, k, o in deps],
        "targets": [{"name": n, "kind": ["test"], "src_path": f"/work/{directory}/tests/{n}.rs"} for n in tests],
    }


METADATA = {
    "workspace_root": "/work",
    "packages": [
        package("base", "crates/base", tests=("format",)),
        package("gpu", "crates/gpu", [("base", "crates/base", None, True)]),
        package("app", "crates/app", [("gpu", "crates/gpu", "dev", False)]),
        package("other", "crates/other"),
    ],
}


class AffectedChecksTests(unittest.TestCase):
    def test_source_change_includes_transitive_optional_and_dev_dependents(self):
        result = impact.plan(METADATA, ["crates/base/src/lib.rs"])
        self.assertEqual(result["scope"], "targeted")
        self.assertEqual(result["direct_packages"], ["base"])
        self.assertEqual(result["dependent_packages"], ["app", "gpu"])
        self.assertTrue(result["manual_review"])
        self.assertNotIn("other", result["affected_packages"])

    def test_integration_test_only_does_not_expand_reverse_dependencies(self):
        result = impact.plan(METADATA, ["crates/base/tests/format.rs"])
        self.assertEqual(result["test_targets"], {"base": ["format"]})
        self.assertEqual(result["dependent_packages"], [])
        self.assertEqual(result["affected_packages"], ["base"])

    def test_test_and_source_in_same_package_require_package_level_tests(self):
        result = impact.plan(METADATA, ["crates/base/tests/format.rs", "crates/base/src/lib.rs"])
        self.assertNotIn("base", result["test_targets"])
        self.assertEqual(result["dependent_packages"], ["app", "gpu"])

    def test_dependent_test_target_is_not_mistaken_for_full_coverage(self):
        data = {"workspace_root": "/work", "packages": [
            package("base", "crates/base"),
            package("app", "crates/app", [("base", "crates/base", None, False)], tests=("graph",)),
        ]}
        result = impact.plan(data, ["crates/base/src/lib.rs", "crates/app/tests/graph.rs"])
        self.assertEqual(result["affected_packages"], ["app", "base"])
        self.assertNotIn("app", result["test_targets"])

    def test_known_workflow_script_selects_its_tool_test(self):
        result = impact.plan(METADATA, ["scripts/select_affected_checks.py"])
        self.assertEqual(result["scope"], "tooling")
        self.assertEqual(result["tooling_tests"], ["tests/scripts/test_select_affected_checks.py"])
        self.assertTrue(result["manual_review"])
        self.assertEqual(result["affected_packages"], [])

    def test_workflow_test_file_does_not_select_workspace_runtime_tests(self):
        result = impact.plan(METADATA, ["tests/scripts/test_run_with_timeout.py"])
        self.assertEqual(result["scope"], "tooling")
        self.assertEqual(result["tooling_tests"], ["tests/scripts/test_run_with_timeout.py"])
        self.assertEqual(result["affected_packages"], [])

    def test_readme_only_never_requires_runtime_tests(self):
        result = impact.plan(METADATA, ["crates/base/README.md", "docs/guide.md"])
        self.assertEqual(result["scope"], "docs")
        self.assertEqual(result["affected_packages"], ["base"])
        self.assertEqual(result["dependent_packages"], [])

    def test_markdown_fixture_is_not_treated_as_documentation_only(self):
        result = impact.plan(METADATA, ["crates/base/tests/fixtures/sample.md"])
        self.assertEqual(result["scope"], "targeted")
        self.assertEqual(result["affected_packages"], ["base"])
        self.assertEqual(result["test_targets"], {})
        self.assertTrue(result["manual_review"])

    def test_non_documentation_markdown_input_is_not_ignored(self):
        result = impact.plan(METADATA, ["crates/base/fixtures/input.md"])
        self.assertEqual(result["scope"], "targeted")
        self.assertEqual(result["dependent_packages"], ["app", "gpu"])
        self.assertTrue(result["manual_review"])

    def test_absolute_workspace_path_is_scoped(self):
        result = impact.plan(METADATA, ["/work/crates/base/tests/format.rs"])
        self.assertEqual(result["test_targets"], {"base": ["format"]})

    def test_root_configuration_is_workspace_wide(self):
        result = impact.plan(METADATA, ["Cargo.lock"])
        self.assertEqual(result["scope"], "workspace")
        self.assertEqual(result["affected_packages"], ["app", "base", "gpu", "other"])

    def test_unrecognized_file_is_not_silently_ignored(self):
        result = impact.plan(METADATA, ["scripts/unknown.py"])
        self.assertEqual(result["scope"], "workspace")
        self.assertTrue(result["unmapped_paths"])

    def test_manifest_change_expands_dependents_and_requires_manual_review(self):
        result = impact.plan(METADATA, ["crates/base/Cargo.toml"])
        self.assertEqual(result["dependent_packages"], ["app", "gpu"])
        self.assertTrue(result["manual_review"])

    def test_sapling_status_parses_nul_records_and_preserves_spaces(self):
        self.assertEqual(impact.parse_status(b"M crates/base/src/lib.rs\0? crates/base/tests/a b.rs\0! crates/gpu/deleted.rs\0"),
                         ["crates/base/src/lib.rs", "crates/base/tests/a b.rs", "crates/gpu/deleted.rs"])

    def test_empty_selection_is_explicit(self):
        result = impact.plan(METADATA, [])
        self.assertEqual(result["scope"], "none")
        self.assertEqual(result["affected_packages"], [])

    def test_paths_outside_workspace_are_rejected(self):
        with self.assertRaises(ValueError):
            impact.plan(METADATA, ["../outside.rs"])


if __name__ == "__main__":
    unittest.main()
