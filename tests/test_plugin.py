import json
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flaggems_triton_ascend_generator.validator import validate_case


class PluginContractTests(unittest.TestCase):
    def test_atanh_case_is_contract_valid_but_runtime_blocked_without_stack(self):
        case = ROOT / "examples" / "atanh"
        report = validate_case(case)
        self.assertIn(report.status, {"blocked", "pass"})
        names = {check.name for check in report.checks}
        self.assertIn("manifest.required", names)
        self.assertIn("kernel.triton", names)
        self.assertIn("reference.entry", names)

    def test_manifest_is_json(self):
        data = json.loads((ROOT / "examples" / "atanh" / "manifest.json").read_text())
        self.assertEqual(data["schema"], 1)
        self.assertEqual(data["targets"]["routes"], ["a1"])


if __name__ == "__main__":
    unittest.main()
