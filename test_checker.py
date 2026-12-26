"""Unit and CLI tests for the deterministic grounding checker."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

from checker import (
    CONTRADICTED,
    OFF_TOPIC,
    PARTIAL,
    SUPPORTED,
    UNSUPPORTED,
    check_grounding,
)

REPO_ROOT = Path(__file__).parent
EXAMPLES_PATH = REPO_ROOT / "examples.json"


class TestBundledCases(unittest.TestCase):
    """Run every example case from examples.json against expected verdicts."""

    @classmethod
    def setUpClass(cls) -> None:
        data = json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))
        cls.reference: str = data["reference"]
        cls.cases: dict[str, dict] = {c["id"]: c for c in data["cases"]}

    def _assert_case(self, case_id: str) -> None:
        case = self.cases[case_id]
        report = check_grounding(self.reference, case["answer"], case.get("required_facts"))
        actual_verdicts = [c.verdict for c in report.claims]

        self.assertEqual(
            report.overall_verdict,
            case["expected_overall"],
            msg=f"[{case_id}] summary={report.summary}",
        )
        self.assertEqual(
            actual_verdicts,
            case["expected_claim_verdicts"],
            msg=f"[{case_id}] claims={[(c.verdict, c.reason) for c in report.claims]}",
        )
        self.assertEqual(
            len(report.omitted_facts),
            case["expected_omitted_count"],
            msg=f"[{case_id}] omitted={report.omitted_facts}",
        )

    def test_supported_case(self) -> None:
        self._assert_case("supported")

    def test_unsupported_case(self) -> None:
        self._assert_case("unsupported")

    def test_partial_case(self) -> None:
        self._assert_case("partial")

    def test_contradicted_case(self) -> None:
        self._assert_case("contradicted")

    def test_off_topic_case(self) -> None:
        self._assert_case("off_topic")

    def test_omitted_facts_case(self) -> None:
        self._assert_case("omitted_facts")


class TestEdgeCases(unittest.TestCase):
    """Focused checks for specific failure modes and edge cases."""

    def test_empty_answer_is_ungrounded(self) -> None:
        report = check_grounding("Returns are allowed within 30 days.", "   ")
        self.assertEqual(report.overall_verdict, "ungrounded")
        self.assertEqual(report.claims, [])

    def test_spelled_out_number_matches_digits(self) -> None:
        report = check_grounding(
            "Refunds are allowed within 30 days of delivery.",
            "Refunds are allowed within thirty days of delivery.",
        )
        self.assertEqual(report.claims[0].verdict, SUPPORTED)

    def test_invented_email_is_flagged(self) -> None:
        report = check_grounding(
            "Damaged items must be reported by emailing support@brightleaf.example.",
            "Damaged items must be reported by emailing helpdesk@fake.example.",
        )
        self.assertIn(report.claims[0].verdict, {PARTIAL, UNSUPPORTED})

    def test_range_match_and_mismatch(self) -> None:
        ref = "Refunds take 5 to 7 business days."
        ok = check_grounding(ref, "Refunds take 6 business days.")
        bad = check_grounding(ref, "Refunds take 2 business days.")
        self.assertEqual(ok.claims[0].verdict, SUPPORTED)
        self.assertEqual(bad.claims[0].verdict, CONTRADICTED)

    def test_non_prefix_contradiction(self) -> None:
        report = check_grounding(
            "Final-sale items are non-refundable.",
            "Final-sale items are refundable.",
        )
        self.assertEqual(report.claims[0].verdict, CONTRADICTED)

    def test_cli_json_output(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "checker.py"), "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        ids = {item["id"] for item in data}
        self.assertTrue({"supported", "unsupported", "partial", "contradicted", "off_topic", "omitted_facts"} <= ids)


if __name__ == "__main__":
    unittest.main()
