import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
VALIDATOR = ROOT / "scripts" / "validate_task_contract.py"


class TaskContractBatchTests(unittest.TestCase):
    def validate(self, contract):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp_dir:
            contract_path = Path(temp_dir) / "task.json"
            contract_path.write_text(json.dumps(contract), encoding="utf-8")
            return subprocess.run(
                [sys.executable, str(VALIDATOR), str(contract_path)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )

    def base_contract(self):
        return {
            "schema_version": 1,
            "task_id": "batch-contract-test",
            "risk_tier": "T0",
            "classification": ["documentation"],
            "goal": "Validate batch checkpoints.",
            "non_goals": [],
            "files_scope": ["AGENTS.md"],
            "acceptance_criteria": ["Each gate declares bounded execution."],
            "risk_flags": [],
            "integration_boundary": {"kind": "none", "rationale": "Workflow-only."},
            "decision": "in_progress",
            "blocker": "",
            "gates": [
                {
                    "id": "scope_review",
                    "status": "planned",
                    "command": "",
                    "result": "",
                    "evidence": [],
                    "reason": "",
                    "batch_id": "review",
                    "timeout_seconds": 60,
                },
                {
                    "id": "relevant_checks",
                    "status": "planned",
                    "command": "",
                    "result": "",
                    "evidence": [],
                    "reason": "",
                    "batch_id": "final",
                    "timeout_seconds": 120,
                },
            ],
        }

    def test_accepts_declared_batch_and_timeout(self):
        result = self.validate(self.base_contract())
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_rejects_gate_without_batch_id(self):
        contract = self.base_contract()
        del contract["gates"][0]["batch_id"]
        result = self.validate(contract)
        self.assertEqual(result.returncode, 1)
        self.assertIn("batch_id must be a non-empty string", result.stderr)

    def test_rejects_unbounded_gate_timeout(self):
        contract = self.base_contract()
        contract["gates"][0]["timeout_seconds"] = 0
        result = self.validate(contract)
        self.assertEqual(result.returncode, 1)
        self.assertIn("timeout_seconds must be finite and greater than zero", result.stderr)


if __name__ == "__main__":
    unittest.main()
