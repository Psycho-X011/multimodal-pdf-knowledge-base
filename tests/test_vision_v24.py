import json
import unittest
from pathlib import Path
from unittest.mock import Mock

from tools.benchmark_vision_v24 import (
    _canonical_latex,
    equivalent_latex,
    qwen3_vl_pull_decision,
    run,
    storage_first_decision,
)


class VisionV24Tests(unittest.TestCase):
    def test_equivalence_is_conservative_and_alias_aware(self):
        self.assertEqual(_canonical_latex(r"\sum x = 1"), r"\Sigma x=1")
        self.assertTrue(equivalent_latex(r"\Sigma x = 1", r"\sum x = 1"))
        self.assertFalse(equivalent_latex(r"x = 1", r"x = 2"))

    def test_uninstalled_qwen3_is_reported_without_chat_or_pull(self):
        client = Mock()
        client.list.return_value = {"models": [{"name": "qwen2.5vl:7b", "size": 1}]}
        client.show.return_value = {"capabilities": ["vision"], "details": {"families": ["qwen25vl"]}}
        report = run(["qwen3-vl:8b"], client=client)
        self.assertEqual(report["summary"]["qwen3-vl:8b"]["available_cases"], 0)
        client.chat.assert_not_called()

    def test_storage_preflight_is_required_before_any_pull_decision(self):
        decision = storage_first_decision({"disk_free_bytes": 9 * 1024**3})
        self.assertTrue(decision["checked_before_pull"])
        self.assertTrue(decision["sufficient"])
        inventory = {"installed": [], "inspections": []}
        pull = qwen3_vl_pull_decision(inventory, {"disk_free_bytes": 9 * 1024**3})
        self.assertFalse(pull["attempted"])
        self.assertEqual(pull["decision"], "not_downloaded")
        self.assertIn("not installed", pull["reason"])

    def test_incompatible_installed_tag_is_not_pulled(self):
        inventory = {
            "installed": [{"name": "qwen3-vl:8b"}],
            "inspections": [{"model": "qwen3-vl:8b", "show_ok": True, "vision": False}],
        }
        pull = qwen3_vl_pull_decision(inventory, {"disk_free_bytes": 20 * 1024**3})
        self.assertFalse(pull["compatible_local"])
        self.assertFalse(pull["attempted"])
        self.assertIn("not vision-capable", pull["reason"])

    def test_report_has_verified_case_kinds_and_no_production_path(self):
        client = Mock()
        client.list.return_value = {"models": []}
        report = run([], client=client)
        kinds = {case["kind"] for case in report["cases"]}
        self.assertEqual(kinds, {"formula", "table", "chart", "page"})
        self.assertTrue(all("production" not in str(case["image_path"]).casefold() for case in report["cases"]))
        self.assertTrue(all("ground_truth_verified" in case for case in report["cases"]))


if __name__ == "__main__":
    unittest.main()
