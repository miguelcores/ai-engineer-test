from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .extractor import extract_records, to_dict_list
from .qa import build_answers

REQUIRED_FIELDS = [
    "isin",
    "fund_name",
    "investment_strategy",
    "holding_period",
    "risk_indicator",
    "costs",
]


def _costs_present(fund: dict[str, Any]) -> bool:
    costs = fund.get("costs") if isinstance(fund.get("costs"), dict) else {}
    if not costs:
        return False

    scalar_fields = [
        "initial_charge",
        "max_entry_charge",
        "exit_charge",
        "ongoing_charge",
        "performance_fee",
    ]

    if any(isinstance(costs.get(field), str) and costs.get(field).strip() for field in scalar_fields):
        return True

    notes = costs.get("notes") if isinstance(costs.get("notes"), list) else []
    return any(isinstance(note, str) and note.strip() for note in notes)


def evaluate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    per_document: list[dict[str, Any]] = []
    per_fund: list[dict[str, Any]] = []
    total_fields = len(REQUIRED_FIELDS)
    filled_total = 0
    total_funds = 0
    covered_filled_total = 0
    covered_funds_total = 0

    for record in records:
        source_file = record.get("source_file")
        funds = record.get("funds") if isinstance(record.get("funds"), list) else []

        document_filled_sum = 0
        document_fund_count = 0
        document_covered_fund_count = 0
        document_covered_filled_sum = 0

        for fund in funds:
            if not isinstance(fund, dict):
                continue

            checks = {
                "isin": bool(fund.get("isin")),
                "fund_name": bool(fund.get("fund_name") or record.get("document_fund_name")),
                "investment_strategy": bool(fund.get("investment_strategy")),
                "holding_period": bool(fund.get("holding_period")),
                "risk_indicator": bool(fund.get("risk_indicator")),
                "costs": _costs_present(fund),
            }

            is_primary = bool(fund.get("is_primary", True))
            relevance = str(fund.get("relevance", "covered"))

            filled = sum(1 for field in REQUIRED_FIELDS if checks[field])
            completeness = round(filled / total_fields, 3)

            per_fund.append(
                {
                    "source_file": source_file,
                    "class_name": fund.get("class_name"),
                    "isin": fund.get("isin"),
                    "is_primary": is_primary,
                    "relevance": relevance,
                    "filled_fields": filled,
                    "total_fields": total_fields,
                    "completeness": completeness,
                }
            )

            filled_total += filled
            total_funds += 1
            document_filled_sum += filled
            document_fund_count += 1

            if is_primary:
                covered_filled_total += filled
                covered_funds_total += 1
                document_covered_fund_count += 1
                document_covered_filled_sum += filled

        denominator = max(document_fund_count * total_fields, 1)
        covered_denominator = max(document_covered_fund_count * total_fields, 1)
        per_document.append(
            {
                "source_file": source_file,
                "document_fund_name": record.get("document_fund_name"),
                "primary_share_class": record.get("primary_share_class"),
                "funds_count": document_fund_count,
                "covered_funds_count": document_covered_fund_count,
                "average_completeness": round(document_filled_sum / denominator, 3),
                "covered_average_completeness": round(
                    (document_filled_sum / denominator)
                    if document_covered_fund_count == 0
                    else (document_covered_filled_sum / covered_denominator),
                    3,
                ),
            }
        )

    overall_denominator = max(total_funds * total_fields, 1)
    overall = round(filled_total / overall_denominator, 3)

    covered_overall_denominator = max(covered_funds_total * total_fields, 1)
    covered_overall = round(covered_filled_total / covered_overall_denominator, 3)

    return {
        "overall_completeness": overall,
        "covered_overall_completeness": covered_overall,
        "required_fields": REQUIRED_FIELDS,
        "documents_count": len(records),
        "funds_count": total_funds,
        "covered_funds_count": covered_funds_total,
        "per_document": per_document,
        "per_fund": per_fund,
    }


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def run_pipeline(
    input_dir: Path | str,
    output_dir: Path | str,
    llm_fallback_mode: str = "auto",
    include_comparison_funds: bool = False,
) -> dict[str, str]:
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    records = to_dict_list(
        extract_records(
            input_path,
            llm_fallback_mode=llm_fallback_mode,
            main_funds_only=not include_comparison_funds,
        )
    )
    answers = build_answers(records)
    evaluation = evaluate_records(records)

    extracted_path = output_path / "extracted.json"
    answers_path = output_path / "answers.json"
    evaluation_path = output_path / "evaluation.json"

    _write_json(extracted_path, records)
    _write_json(answers_path, answers)
    _write_json(evaluation_path, evaluation)

    return {
        "extracted": str(extracted_path),
        "answers": str(answers_path),
        "evaluation": str(evaluation_path),
    }
