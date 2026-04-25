from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kid_pipeline.extractor import extract_records, to_dict_list
from kid_pipeline.pipeline import evaluate_records
from kid_pipeline.qa import build_answers


class KidPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.records = to_dict_list(extract_records(ROOT_DIR / "sample_files", llm_fallback_mode="off"))
        cls.record_map = {record["source_file"]: record for record in cls.records}

    def test_extracts_all_documents(self) -> None:
        self.assertEqual(len(self.records), 3)

    def test_multi_fund_extraction_for_238(self) -> None:
        record = self.record_map["238595764.pdf"]
        funds = record["funds"]
        self.assertEqual(len(funds), 2)

        classes = {fund["class_name"] for fund in funds}
        self.assertSetEqual(classes, {"Founder Net Income Shares", "Class A Net Income Shares"})

        isins = {fund["isin"] for fund in funds}
        self.assertSetEqual(isins, {"GB00BYZZBM62", "GB00BQKRG713"})

    def test_fee_breakdown_for_ab_china(self) -> None:
        record = self.record_map["239038469.pdf"]
        funds = {fund["class_name"]: fund for fund in record["funds"]}

        self.assertIn("I CNH", funds)
        cnh_costs = funds["I CNH"]["costs"]
        self.assertEqual(cnh_costs["max_entry_charge"], "1.50%")
        self.assertEqual(cnh_costs["exit_charge"], "none")
        self.assertEqual(cnh_costs["ongoing_charge"], "1.19%")
        self.assertEqual(cnh_costs["performance_fee"], "none")
        self.assertTrue(cnh_costs["notes"])

    def test_notes_and_text_readability(self) -> None:
        yfs_record = self.record_map["238595764.pdf"]
        first_fund = yfs_record["funds"][0]

        self.assertIn("*The OCF is the total expenses paid by the fund", " ".join(first_fund["costs"]["notes"]))
        self.assertIn("*Please note as of the 23rd of February 2026", " ".join(first_fund["costs"]["notes"]))

        strategy = first_fund["investment_strategy"]
        self.assertNotIn("Kno x", strategy)
        self.assertNotIn("w ill", strategy)
        self.assertNotIn("g lobal", strategy)

        for source in ["239038469.pdf", "239040875.pdf"]:
            notes = self.record_map[source]["funds"][0]["costs"]["notes"]
            normalized = [" ".join(note.lower().split()) for note in notes]
            self.assertEqual(len(normalized), len(set(normalized)))

    def test_primary_class_selection_for_ab_china(self) -> None:
        record = self.record_map["239038469.pdf"]
        self.assertEqual(record["primary_share_class"], "I CNH")

        funds = record["funds"]
        primary = [fund for fund in funds if fund.get("is_primary")]

        self.assertEqual(len(primary), 1)
        self.assertEqual(primary[0]["class_name"], "I CNH")
        self.assertEqual(len(funds), 1)
        self.assertEqual(primary[0].get("relevance"), "covered")

    def test_fee_breakdown_for_ab_emerging(self) -> None:
        record = self.record_map["239040875.pdf"]
        funds = record["funds"]
        self.assertEqual(len(funds), 1)

        costs = funds[0]["costs"]
        self.assertEqual(costs["max_entry_charge"], "1.50%")
        self.assertEqual(costs["exit_charge"], "none")
        self.assertEqual(costs["ongoing_charge"], "1.05%")
        self.assertEqual(costs["performance_fee"], "none")

    def test_visual_risk_point_extraction(self) -> None:
        china_risk_values = {fund["risk_indicator"] for fund in self.record_map["239038469.pdf"]["funds"]}
        em_risk_values = {fund["risk_indicator"] for fund in self.record_map["239040875.pdf"]["funds"]}

        self.assertSetEqual(china_risk_values, {"SRI 4/7"})
        self.assertSetEqual(em_risk_values, {"SRRI 6/7"})

    def test_answers_shape(self) -> None:
        answers = build_answers(self.records)
        self.assertEqual(len(answers), 3)

        expected_questions = {
            "What is the ISIN?",
            "What does the fund invest in?",
            "What is the holding period?",
            "What are the fees?",
        }

        for document in answers:
            self.assertIn("fund_answers", document)
            for fund_answer in document["fund_answers"]:
                self.assertSetEqual(set(fund_answer["answers"].keys()), expected_questions)
                self.assertIn("risk_indicator", fund_answer)
                self.assertTrue(bool(fund_answer.get("is_primary", True)))
                self.assertEqual(fund_answer.get("relevance"), "covered")

        ab_doc = next(item for item in answers if item["source_file"] == "239038469.pdf")
        self.assertEqual(len(ab_doc["fund_answers"]), 1)
        self.assertEqual(ab_doc["fund_answers"][0]["class_name"], "I CNH")

    def test_evaluation_reasonable_completeness(self) -> None:
        evaluation = evaluate_records(self.records)
        self.assertGreaterEqual(evaluation["overall_completeness"], 0.85)
        self.assertGreaterEqual(evaluation["covered_overall_completeness"], 0.90)
        self.assertEqual(evaluation["funds_count"], 4)
        self.assertEqual(evaluation["covered_funds_count"], 4)


if __name__ == "__main__":
    unittest.main()
