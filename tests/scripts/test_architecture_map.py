"""Exercise map integrity, closed dispatch surfaces and impact propagation."""

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import architecture_map as mapping


class ArchitectureMapTest(unittest.TestCase):
    def setUp(self):
        self.records = mapping.load_records()
        self.quick = "systems/cli/quick-commands.json"
        self.progress = "systems/cli/progress-phases.json"

    def test_workspace_map(self):
        mapping.validate(self.records)

    def test_duplicate_fields_and_invalid_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "idef").mkdir()
            (root / "idef/index.json").write_text('{"lookup": [], "lookup": []}')
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                mapping.load_records(root)
        for path in ("/tmp/file", "../file", "crates/../file", "a\\b", ""):
            with self.subTest(path=path), self.assertRaises(ValueError):
                mapping.affected_processes(self.records, [path])

    def test_cycles_and_orphans(self):
        shared = self.records["processes/render/graph.json"]
        shared["steps"].append({"action": "Recurse", "process": "processes/render/quick.json"})
        with self.assertRaisesRegex(ValueError, "cycle"):
            mapping.validate(self.records)
        shared["steps"].pop()
        self.records["processes/orphan.json"] = shared
        with self.assertRaisesRegex(ValueError, "Unindexed"):
            mapping.validate(self.records)

    def test_broken_references_and_stale_symbols(self):
        self.records["index.json"]["lookup"].append({"when": "API", "record": "missing.json"})
        with self.assertRaisesRegex(ValueError, "missing.json"):
            mapping.validate(self.records)
        self.records["index.json"]["lookup"].pop()
        self.records["systems/cli.json"]["evidence"]["symbol"] = "nonexistent"
        with self.assertRaisesRegex(ValueError, "nonexistent"):
            mapping.validate(self.records)

    def test_route_changes_and_unknown_behavior(self):
        for key in (self.quick, self.progress):
            record = self.records[key]
            routes = record["routes"]
            original = routes.copy()
            for change in (
                {**original, "Extra": "extra"},
                dict(list(original.items())[1:]),
                {**original, next(iter(routes)): "wrong"},
            ):
                with self.subTest(key=key, change=change):
                    record["routes"] = change
                    with self.assertRaisesRegex(ValueError, "routes"):
                        mapping.validate(self.records)
            record["routes"] = original
        self.records[self.quick]["unknown"] = "ignore"
        with self.assertRaisesRegex(ValueError, "unknown"):
            mapping.validate(self.records)

    def test_dispatcher_shape_changes_fail_closed(self):
        source = (mapping.ROOT / self.records[self.quick]["source"]).read_text()
        for change in (
            source.replace("process(args),", "blend(args),"),
            source.replace("_ => unreachable!", "_ => panic!"),
            source.replace("Command::Blend(args)", "Command::Blend(other)"),
            source.replace("Command::Blend(args)", "Command::Other(args)"),
            source.replace('Some("process" |', 'Some("added" | "process" |'),
        ):
            self.assertNotEqual(change, source)
            with self.subTest(change=change[:60]), self.assertRaises(ValueError):
                mapping.quick_routes(change)

    def test_impact_includes_all_callers_for_deleted_and_renamed_paths(self):
        paths = ["crates/cli/headless_progress.rs", "crates/cli/status.rs"]
        expected = [
            "processes/render/graph.json",
            "processes/render/panorama.json",
            "processes/render/progress.json",
            "processes/render/quick.json",
        ]
        self.assertEqual(mapping.affected_processes(self.records, paths),
                         ["processes/quality/visual.json", *expected])
        self.assertEqual(mapping.affected_contracts(self.records, paths), [self.progress])
        self.assertEqual(mapping.affected_processes(self.records, ["idef/" + self.progress]), expected)
        self.assertEqual(mapping.affected_processes(self.records, ["README.md"]), [])
        self.assertIn("processes/render/quick.json",
                      mapping.affected_processes(self.records, ["crates/cli/args.rs"]))

    def test_map_edits_select_all_contracts(self):
        for path in ("idef/index.json", "scripts/architecture_map.py"):
            self.assertEqual(mapping.affected_contracts(self.records, [path]),
                             sorted([self.quick, self.progress]))

    def test_visual_gate_covers_shader_and_oracle(self):
        for path in ("crates/algorithms/shaders/new.wgsl", "examples/verify.rs",
                     ".agents/skills/motionforge-visual-oracle/SKILL.md"):
            self.assertIn("processes/quality/visual.json",
                          mapping.affected_processes(self.records, [path]))
