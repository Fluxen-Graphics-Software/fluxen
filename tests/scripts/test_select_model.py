"""Offline contract checks for tier boundaries and repository role coverage."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SKILL = Path(__file__).resolve().parents[2] / ".agents/skills/agent-models"
sys.path.insert(0, str(SKILL / "scripts"))

from plan_probe import tier_for
from select_model import FAMILIES, PROFILES, select


PIPELINES = SKILL.parents[1] / "pipelines"
CATALOG = {
    f"gpt-1-{family}": {"efforts": ["low", "medium", "high", "ultra"]}
    for family in ("luna", "terra", "sol", "astra")
}


class RoutingTests(unittest.TestCase):
    def test_refresh_remembers_withdrawn_latest_release(self):
        with tempfile.TemporaryDirectory() as name:
            canonical = Path(name) / "canonical.json"
            fresh = Path(name) / "fresh.json"
            canonical.write_text(json.dumps({
                "gpt-1-sol": {"efforts": ["high"]},
                "gpt-2-sol": {"efforts": ["high"]},
                "gpt-1-terra": {"efforts": ["high"]},
            }))
            fresh.write_text(json.dumps({
                "gpt-1-sol": {"efforts": ["high"]},
                "gpt-1-terra": {"efforts": ["high"]},
            }))
            command = [sys.executable, str(SKILL / "scripts/select_model.py"),
                       "--profile", "judgment", "--tier", "plus", "--catalog", str(canonical),
                       "--refresh", str(fresh)]
            for _ in range(2):
                result = subprocess.run(command, timeout=10, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                choice = json.loads(result.stdout)["preferences"]["specialist"]
                self.assertEqual(choice["model"], "gpt-1-terra")
                self.assertFalse(json.loads(canonical.read_text())["gpt-2-sol"]["available"])
            for version in (2, 3):
                fresh.write_text(json.dumps({f"gpt-{version}-sol": {"efforts": ["high"]}}))
                result = subprocess.run(command, timeout=10, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout)["preferences"]["specialist"]["model"],
                                 f"gpt-{version}-sol")

    def test_invalid_fresh_latest_does_not_change_canonical_catalog(self):
        with tempfile.TemporaryDirectory() as name:
            canonical = Path(name) / "canonical.json"
            fresh = Path(name) / "fresh.json"
            original = json.dumps({"gpt-1-sol": {"efforts": ["high"]}})
            command = [sys.executable, str(SKILL / "scripts/select_model.py"),
                       "--profile", "judgment", "--tier", "plus", "--catalog", str(canonical),
                       "--refresh", str(fresh)]
            for family in ("sol", "astra"):
                with self.subTest(family=family):
                    canonical.write_text(original)
                    fresh.write_text(json.dumps({f"gpt-2-{family}": {"efforts": "invalid"}}))
                    result = subprocess.run(command, timeout=10, capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(canonical.read_text(), original)

    def test_inherited_model_must_match_available_latest_selection(self):
        with tempfile.TemporaryDirectory() as name:
            catalog = Path(name) / "catalog.json"
            catalog.write_text(json.dumps({
                "gpt-1-sol": {"efforts": ["high"]},
                "gpt-2-sol": {"efforts": ["high"]},
                "gpt-1-terra": {"efforts": ["high"]},
            }))
            command = [sys.executable, str(SKILL / "scripts/select_model.py"),
                       "--profile", "judgment", "--tier", "plus", "--catalog", str(catalog),
                       "--inherited-model"]
            for model, accepted in (("gpt-2-sol", True), ("gpt-1-sol", False),
                                    ("gpt-1-terra", False), ("gpt-9-sol", False),
                                    ("", False), ("  ", False)):
                with self.subTest(model=model):
                    result = subprocess.run([*command, model], timeout=10, capture_output=True, text=True)
                    self.assertEqual(result.returncode == 0, accepted, result.stderr)
            catalog.write_text(json.dumps({"gpt-2-sol": {"available": False}}))
            result = subprocess.run([*command, "gpt-2-sol"], timeout=10, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)

    def test_account_classification(self):
        for plan in ("prolite", "pro", "promax"):
            self.assertEqual(tier_for(plan), "pro")
        self.assertEqual(tier_for("plus"), "plus")
        for plan in (None, "team", "enterprise", "free", "api"):
            self.assertEqual(tier_for(plan), "unknown")

    def test_role_maps_cover_each_pipeline_and_respect_both_tiers(self):
        directories = list(PIPELINES.glob("*/roles"))
        self.assertEqual({d.parent.name for d in directories}, {"bugfix", "feature", "general", "optimization"})
        for roles in directories:
            with self.subTest(pipeline=roles.parent.name):
                mapping = json.loads((roles.parent / "models.json").read_text())
                self.assertEqual(set(mapping), {path.stem for path in roles.glob("*.md")})
                self.assertEqual(mapping["visual-validator"], "visual")
                self.assertEqual(mapping["segmentation-visual-validator"], "visual")
                self.assertIn("coordinator", mapping)
                for profile in mapping.values():
                    for tier in FAMILIES:
                        result = select(tier, profile, CATALOG)
                        self.assertIn(result["model"].split("-")[-1], FAMILIES[tier])

    def test_documented_assignments(self):
        guide = (SKILL / "SKILL.md").read_text().lower()
        catalog = CATALOG.copy()
        catalog["gpt-1-astra"] = {"efforts": ["high"], "persistent": True}
        for profile, (plus, pro) in PROFILES.items():
            self.assertIn(f"| {profile} | {plus} | {pro} |", guide)
            for tier, expected in (("plus", plus), ("pro", pro)):
                choice = select(tier, profile, catalog)
                self.assertEqual(choice["requested"], expected)
                self.assertFalse(choice["fallback"])

    def test_latest_stable_release_is_selected_before_effort(self):
        catalog = {
            "gpt-1.9-sol": {"efforts": ["high"]},
            "gpt-1.10-sol": {"efforts": ["medium"]},
            "gpt-2-sol": {"hidden": True},
            "gpt-3-sol": {"preview": True},
            "gpt-5-sol-preview": {"efforts": ["high"]},
        }
        result = select("plus", "judgment", catalog)
        self.assertEqual((result["model"], result["mode"]), ("gpt-1.10-sol", "medium"))
        self.assertTrue(result["fallback"])

    def test_persistent_only_latest_astra_requires_another_family_for_ordinary_work(self):
        catalog = CATALOG.copy()
        catalog["gpt-2-astra"] = {"efforts": [], "persistent": True}
        result = select("pro", "critical", catalog)
        self.assertEqual((result["model"], result["mode"]), ("gpt-1-sol", "high"))
        deep = select("pro", "deep", catalog)
        self.assertEqual((deep["model"], deep["mode"]), ("gpt-2-astra", "persistent"))

    def test_unavailable_latest_release_disallows_older_family_versions(self):
        examples = (
            ("plus", "evidence", "luna"),
            ("pro", "evidence", "terra"),
            ("pro", "engineering", "sol"),
            ("pro", "critical", "astra"),
        )
        for tier, profile, family in examples:
            with self.subTest(family=family):
                old = f"gpt-1-{family}"
                latest = f"gpt-2-{family}"
                catalog = CATALOG.copy()
                catalog[latest] = {"available": False}
                result = select(tier, profile, catalog)
                self.assertIn(result["model"].split("-")[-1], FAMILIES[tier])
                self.assertNotEqual(result["model"], old)
                self.assertTrue(result["fallback"])
                result = select(tier, profile, {old: catalog[old], latest: catalog[latest]})
                self.assertIsNone(result["model"])

    def test_second_optimization_pass_uses_ordinary_effort_by_default(self):
        mapping = json.loads((PIPELINES / "optimization" / "models.json").read_text())
        catalog = CATALOG.copy()
        catalog["gpt-1-astra"] = {"efforts": ["high"], "persistent": True}
        result = select("pro", mapping["deep-analyst"], catalog)
        self.assertEqual((result["model"], result["mode"]), ("gpt-1-astra", "high"))

    def test_latest_astra_uses_strongest_effort_without_persistent(self):
        catalog = CATALOG.copy()
        catalog["gpt-0-astra"] = {"efforts": [], "persistent": True}
        choice = select("pro", "deep", catalog)
        self.assertTrue(choice["fallback"])
        self.assertEqual((choice["model"], choice["mode"]), ("gpt-1-astra", "ultra"))
        sol = select("pro", "deep", {"gpt-1-sol": CATALOG["gpt-1-sol"]})
        self.assertEqual((sol["model"], sol["mode"]), ("gpt-1-sol", "high"))

    def test_ties_prefer_stronger_family_and_lower_effort(self):
        catalog = {"gpt-1-sol": CATALOG["gpt-1-sol"], "gpt-1-luna": CATALOG["gpt-1-luna"]}
        self.assertEqual(select("plus", "engineering", catalog)["model"], "gpt-1-sol")
        catalog = {"gpt-1-sol": {"efforts": ["high", "low"]}}
        self.assertEqual(select("plus", "scout", catalog)["mode"], "low")

    def test_routine_effort_search_cannot_select_an_older_release(self):
        catalog = {
            "gpt-1-luna": {"efforts": ["low"]},
            "gpt-2-luna": {"efforts": ["high"]},
            "gpt-3-luna": {"efforts": ["low"], "preview": True},
            "gpt-1-terra": {"efforts": ["low"]},
        }
        result = select("plus", "evidence", catalog)
        self.assertEqual((result["model"], result["mode"]), ("gpt-1-terra", "low"))
        del catalog["gpt-1-terra"]
        result = select("plus", "evidence", catalog)
        self.assertEqual((result["model"], result["mode"]), ("gpt-2-luna", "high"))

    def test_routine_effort_can_use_another_in_tier_family(self):
        catalog = {
            "gpt-1-terra": {"efforts": ["high"]},
            "gpt-1-sol": {"efforts": ["medium"]},
            "gpt-2-luna": {"efforts": ["low"]},
        }
        result = select("pro", "evidence", catalog)
        self.assertEqual((result["model"], result["mode"]), ("gpt-1-sol", "medium"))
        self.assertTrue(result["fallback"])

    def test_routine_effort_reports_an_unavoidable_wider_fallback(self):
        catalog = {"gpt-1-sol": {"efforts": ["high"]}}
        result = select("pro", "engineering", catalog)
        self.assertEqual((result["model"], result["mode"]), ("gpt-1-sol", "high"))
        self.assertTrue(result["fallback"])
        self.assertEqual(result["reason"], "No selectable in-tier model with routine effort")

    def test_unknown_and_out_of_tier(self):
        evidence = select("unknown", "evidence", CATALOG)
        self.assertEqual((evidence["model"], evidence["mode"]), ("gpt-1-terra", "low"))
        for tier, family in (("plus", "astra"), ("pro", "luna"), ("unknown", "astra"), ("unknown", "luna")):
            model = f"gpt-1-{family}"
            result = select(tier, "deep", {model: CATALOG[model]})
            self.assertIsNone(result["model"])
            self.assertIsNone(result["mode"])
            self.assertTrue(result["fallback"])
