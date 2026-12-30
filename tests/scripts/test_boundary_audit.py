"""Contract tests for the workspace boundary CLI using synthetic Cargo metadata."""

import io
import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts import boundary_audit


class BoundaryAuditTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.baseline = self.root / ".agents/boundaries.json"
        self.baseline.parent.mkdir()
        self.logo = self.root / "assets/logo.jpg"
        self.logo.parent.mkdir()
        self.logo.write_bytes(b"\xff\xd8\xffmock")
        (self.root / "README.md").write_text("# Fluxen\nassets/logo.jpg\n")
        (self.root / "Makefile").write_text(
            "test-gpu-required:\n\tMOTIONFORGE_REQUIRE_GPU=1 cargo test\n")
        self.packages = {}
        self.package("fluxen-core", "neutral")
        self.package("fluxen-wgpu", "backend", "fluxen-core")
        self.package("fluxen", "facade", "fluxen-core", "fluxen-wgpu")
        self.package("fluxen-cli", "application", "fluxen")
        self.policy = {
            "version": 1,
            "repository": "https://example.test/fluxen",
            "packages": {name: package["role"] for name, package in self.packages.items()},
            "executables": ["mforge"],
            "limits": {},
        }
        self.baseline.write_text(json.dumps(self.policy))
        self.source = self.root / "fluxen-cli/main.rs"
        self.source.write_text('const NAME: &str = "MotionForge";\n')

    def package(self, name, role, *dependencies):
        folder = self.root / name
        folder.mkdir()
        manifest = folder / "Cargo.toml"
        manifest.write_text("[package]\n")
        self.packages[name] = {
            "id": name, "name": name, "role": role, "manifest_path": str(manifest),
            "repository": "https://example.test/fluxen",
            "targets": [{"name": "mforge", "kind": ["bin"]}] if role == "application"
            else [{"name": name.replace("-", "_"), "kind": ["lib"]}],
            "dependencies": [{"name": dep, "kind": None} for dep in dependencies],
        }

    def audit(self, *args, status=0):
        metadata = {"workspace_members": list(self.packages),
                    "packages": list(self.packages.values())}
        output = io.StringIO()
        with patch.object(boundary_audit, "cargo_metadata", return_value=metadata), \
                redirect_stdout(output), redirect_stderr(output):
            result = boundary_audit.main(args, root=self.root)
        self.assertEqual(result, status, output.getvalue())
        return output.getvalue()

    def test_graph_report_and_deterministic_ratchet(self):
        self.audit("--update-baseline")
        initial = self.baseline.read_bytes()
        self.audit("--update-baseline")
        self.assertEqual(self.baseline.read_bytes(), initial)
        report = self.audit("--check", "--package", "fluxen-cli")
        self.assertIn("fluxen-cli -> fluxen -> fluxen-wgpu -> fluxen-core", report)
        self.assertEqual(json.loads(initial)["limits"]["max_depth"], 3)
        self.source.write_text("motionforge MotionForge")
        self.assertIn("legacy:fluxen-cli", self.audit("--check", status=1))
        self.source.write_text("")
        self.assertIn("legacy:fluxen-cli", self.audit("--check"))
        self.assertEqual(self.baseline.read_bytes(), initial)

    def test_hard_boundaries_survive_baseline_refresh(self):
        self.packages["fluxen-cli"]["dependencies"].append(
            {"name": "fluxen-core", "rename": "hidden", "kind": "dev", "target": "cfg(unix)"})
        self.packages["fluxen-core"]["dependencies"].append(
            {"name": "wgpu", "kind": "build"})
        before = self.baseline.read_bytes()
        output = self.audit("--update-baseline", status=1)
        self.assertIn("fluxen-cli -> fluxen-core", output)
        self.assertIn("fluxen-core -> wgpu", output)
        self.assertEqual(self.baseline.read_bytes(), before)

    def test_cycle_and_unknown_package(self):
        self.packages["fluxen-core"]["dependencies"].append({"name": "fluxen-wgpu"})
        self.assertIn("cycle", self.audit("--check", status=1))
        self.package("fluxen-new", "neutral")
        self.assertIn("fluxen-new", self.audit("--check", status=1))

    def test_graph_growth_and_transitive_backend(self):
        self.package("fluxen-bridge", "adapter")
        self.policy["packages"]["fluxen-bridge"] = "adapter"
        self.baseline.write_text(json.dumps(self.policy))
        self.audit("--update-baseline")
        self.packages["fluxen-core"]["dependencies"].append({"name": "fluxen-bridge"})
        self.assertIn("max_depth", self.audit("--check", status=1))
        self.packages["fluxen-wgpu"]["dependencies"].clear()
        self.packages["fluxen-bridge"]["dependencies"].append({"name": "fluxen-wgpu"})
        self.assertIn("transitive", self.audit("--update-baseline", status=1))

    def test_repository_identity_and_documentation_snippets(self):
        self.audit("--update-baseline")
        self.packages["fluxen"]["repository"] = "https://example.test/other"
        (self.root / "README.md").write_text(
            "# Fluxen\nassets/logo.jpg\n\x60\x60\x60rust\nuse fluxen_core::Thing;\n\x60\x60\x60\n")
        output = self.audit("--check", status=1)
        self.assertIn("repository identity", output)
        self.assertIn("internal crate in code block", output)

    def test_source_leak_and_release_artifact(self):
        self.audit("--update-baseline")
        self.source.write_text("use fluxen_core::{Thing};")
        self.assertIn("fluxen-cli/main.rs", self.audit("--check", status=1))
        self.source.write_text("use fluxen::prelude::*;")
        artifact = self.root / "mforge"
        artifact.write_bytes(b"\x00motionforge.shader\x00MOTIONFORGE_REQUIRE_GPU")
        self.audit("--check", "--artifact", str(artifact))
        artifact.write_bytes(b"\x00MotionForge\x00")
        self.assertIn("mforge", self.audit("--check", "--artifact", str(artifact), status=1))

    def test_resource_growth_and_missing_required_gate(self):
        self.audit("--update-baseline")
        self.logo.write_bytes(self.logo.read_bytes() + b"more")
        self.assertIn("logo_bytes", self.audit("--check", status=1))
        self.logo.unlink()
        (self.root / "Makefile").write_text("cargo test")
        output = self.audit("--check", status=1)
        self.assertIn("assets/logo.jpg", output)
        self.assertIn("MOTIONFORGE_REQUIRE_GPU", output)

    def test_compressed_release_member_with_wide_identity(self):
        self.audit("--update-baseline")
        bundle = self.root / "release"
        bundle.mkdir()
        with zipfile.ZipFile(bundle / "release.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("data/banner", "MotionForge".encode("utf-16-le"))
        output = self.audit("--check", "--artifact", str(bundle), status=1)
        self.assertIn("release.zip:data/banner", output)

    def test_missing_and_malformed_limits_fail_closed(self):
        self.assertIn("baseline", self.audit("--check", status=1))
        self.audit("--update-baseline")
        policy = json.loads(self.baseline.read_bytes())
        policy["limits"]["max_depth"] = True
        self.baseline.write_text(json.dumps(policy))
        self.assertIn("max_depth", self.audit("--check", status=1))
