"""Replay isolated executables against the scientific CLI contract."""

from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import replay_artifacts as replay


FIXTURE = """#!/usr/bin/env python3
from pathlib import Path
import sys

args = sys.argv[1:]
assert args[:2] == ["scientific", "regions"]
def option(name):
    return args[args.index(name) + 1]

source = Path(option("-i"))
output = Path(option("-o"))
assert not output.exists()
assert option("--connectivity") == "4"
assert option("--spacing-x-um") == option("--spacing-y-um") == "0.5"
samples = source.read_text().split()
header = "region_id,pixel_area,physical_area,centroid_x,centroid_y,min_x,min_y,max_x,max_y,perimeter,circularity"
if option("--width") == "2":
    assert option("--height") == "2" and samples == ["1", "0", "0", "1"]
    row = "1,1,0.250000,0.000000,0.000000,0,0,1,1,4.000000,0.785398"
    rows = [row, "2,1,0.250000,1.000000,1.000000,1,1,2,2,4.000000,0.785398"]
elif option("--width") == "30":
    assert option("--height") == "40"
    assert [i for i, pixel in enumerate(samples) if pixel == "1"] == [
        83, 84, 85, 86, 113, 114, 115, 116, 143, 144, 145, 146, 173, 174, 175, 176
    ]
    rows = ["1,16,4.000000,24.500000,3.500000,23,2,27,6,16.000000,0.785398"]
    if SHIFT:
        rows = ["1,16,4.000000,25.500000,3.500000,24,2,28,6,16.000000,0.785398"]
else:
    assert option("--width") == "40" and option("--height") == "30"
    assert [i for i, pixel in enumerate(samples) if pixel == "1"] == [
        122, 123, 124, 125, 162, 163, 164, 165, 202, 203, 204, 205, 242, 243, 244, 245
    ]
    rows = ["1,16,4.000000,3.500000,4.500000,2,3,6,7,16.000000,0.785398"]
    if SHIFT:
        rows = ["1,16,4.000000,4.500000,4.500000,3,3,7,7,16.000000,0.785398"]
output.write_text(chr(10).join([header, *rows, ""]))
"""


class ReplayTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.args = []
        for label, shift in (("baseline", True), ("candidate", False)):
            path = self.root / label
            path.write_text(FIXTURE.replace("SHIFT", str(shift)))
            path.chmod(0o700)
            self.args.extend([f"--{label}", str(path), f"--{label}-sha256",
                              sha256(path.read_bytes()).hexdigest(), f"--{label}-source", str(self.root)])

    def run_replay(self, args, state):
        with redirect_stdout(io.StringIO()) as output:
            code = replay.main(args)
        evidence = json.loads(output.getvalue())
        self.assertEqual(evidence["state"], state, evidence)
        self.assertEqual(code, 0 if state in ("scenario_saved", "verified_fix") else 1)
        return evidence

    def test_equal_area_translation_and_stable_control(self):
        evidence = self.run_replay(self.args, "verified_fix")
        self.assertFalse(evidence["source_verified"])
        self.assertTrue(evidence["baseline"]["checks"]["calibrated_area"])
        self.assertFalse(evidence["baseline"]["checks"]["sensor_position"])
        self.assertTrue(evidence["candidate"]["checks"]["stable_retry"])

    def test_requires_distinct_artifacts_and_complete_pairs(self):
        self.run_replay(self.args[:6], "inconclusive")
        self.run_replay(self.args[:9] + [self.args[3]] + self.args[10:], "inconclusive")
        self.run_replay(self.args + ["--baseline-build-record", "single.json"], "inconclusive")

    def test_mutation_and_bad_control_cannot_verify_a_fix(self):
        path = self.root / "candidate"
        fixture = path.read_text()
        for suffix in ("Path(__file__).write_text('changed')", "output.write_text('broken')",
                       "if len(samples) == 4: output.write_text(header + chr(10) + row + chr(10))"):
            with self.subTest(suffix=suffix):
                path.write_text(fixture + suffix + "\n")
                self.args[9] = sha256(path.read_bytes()).hexdigest()
                self.run_replay(self.args, "inconclusive")

    def test_scenario_round_trip_and_strict_validation(self):
        path = self.root / "scenario.json"
        args = ["--rotate", "--write-scenario", str(path)]
        evidence = self.run_replay(args, "scenario_saved")
        self.run_replay(args, "inconclusive")
        scenario = replay.read_scenario(path)
        self.assertTrue(scenario.rotate)
        self.assertEqual(scenario.fingerprint(), evidence["scenario_sha256"])
        self.run_replay(self.args + ["--scenario", str(path)], "verified_fix")
        for change in ({"version": True}, {"rotate": 1}, {"bounds": [39, 3, 4, 4]},
                       {"expected_bounds": [False, 1, 1, 2]}, {"other": 1}):
            path.write_text(json.dumps({**scenario.record(), **change}))
            with self.assertRaises(ValueError):
                replay.read_scenario(path)
        path.write_text('{"version": 1, "version": 1}')
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            replay.read_scenario(path)

    def test_controls_retry_and_new_regressions(self):
        def result(position, area=True, control=True, retry=True):
            return {"checks": {"sensor_position": position, "calibrated_area": area,
                               "control": control, "stable_retry": retry}}

        baseline = result(False)
        self.assertEqual(replay.compare(baseline, baseline), "reproduced")
        self.assertEqual(replay.compare(result(True), result(True)), "no_baseline_failure")
        for candidate in (result(True, control=False), result(True, retry=False), result(True, area=False)):
            self.assertEqual(replay.compare(baseline, candidate), "inconclusive")

    def test_source_record_is_rechecked_and_cannot_escape_checkout(self):
        inputs = {}
        for name in replay.REPLAY_SOURCES:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
            inputs[name] = sha256(path.read_bytes()).hexdigest()
        for label, index in (("baseline", 3), ("candidate", 9)):
            manifest = self.root / f"{label}.json"
            record = {"version": 1, "revision": "a" * 40, "inputs": inputs,
                      "artifact_sha256": self.args[index]}
            manifest.write_text(json.dumps(record))
            self.args.extend([f"--{label}-build-record", str(manifest)])
        with patch.object(replay, "revision", return_value="a" * 40):
            self.assertTrue(self.run_replay(self.args, "verified_fix")["source_verified"])
            with patch.object(replay, "revision", side_effect=["a" * 40, "a" * 40, "b" * 40]):
                result = self.run_replay(self.args, "inconclusive")
                self.assertIn("revision mismatch", result["reason"])
            inputs["../outside"] = "b" * 64
            manifest.write_text(json.dumps(record))
            self.run_replay(self.args, "inconclusive")

    def test_timeout_and_oversized_csv_are_inconclusive(self):
        path = self.root / "baseline"
        fixture = path.read_text()
        with patch.object(replay, "CHECK_TIMEOUT", 0.1):
            path.write_text(fixture + "import time\ntime.sleep(10)\n")
            self.args[3] = sha256(path.read_bytes()).hexdigest()
            result = self.run_replay(self.args, "inconclusive")
            self.assertIn("timed out", result["reason"])
        path.write_text(fixture + "output.write_bytes(b'0' * 600000)\n")
        self.args[3] = sha256(path.read_bytes()).hexdigest()
        result = self.run_replay(self.args, "inconclusive")
        self.assertIn("exceeds", result["reason"])
