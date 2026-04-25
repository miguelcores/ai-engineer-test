from __future__ import annotations

from typing import Any


def _fallback(value: str | None) -> str:
    return value if value else "Not found in document."


def _format_costs(costs: dict[str, Any]) -> str:
    if not isinstance(costs, dict):
        return "Not found in document."

    segments: list[str] = []

    field_map = [
        ("initial_charge", "Initial charge"),
        ("max_entry_charge", "Max entry charge"),
        ("exit_charge", "Exit charge"),
        ("ongoing_charge", "Ongoing charge"),
        ("performance_fee", "Performance fee"),
    ]

    for field_name, label in field_map:
        value = costs.get(field_name)
        if isinstance(value, str) and value.strip():
            segments.append(f"{label}: {value.strip()}")

    notes = costs.get("notes") if isinstance(costs.get("notes"), list) else []
    cleaned_notes = [str(note).strip() for note in notes if isinstance(note, str) and note.strip()]
    if cleaned_notes:
        segments.append("Notes: " + " ".join(cleaned_notes))

    if not segments:
        return "Not found in document."

    return "; ".join(segments)


def build_answers(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []

    for record in records:
        funds = record.get("funds") if isinstance(record.get("funds"), list) else []
        fund_answers: list[dict[str, Any]] = []

        for fund in funds:
            if not isinstance(fund, dict):
                continue

            answers = {
                "What is the ISIN?": _fallback(fund.get("isin")),
                "What does the fund invest in?": _fallback(fund.get("investment_strategy")),
                "What is the holding period?": _fallback(fund.get("holding_period")),
                "What are the fees?": _format_costs(fund.get("costs") if isinstance(fund.get("costs"), dict) else {}),
            }

            fund_answers.append(
                {
                    "class_name": fund.get("class_name"),
                    "fund_name": fund.get("fund_name"),
                    "isin": fund.get("isin"),
                    "risk_indicator": fund.get("risk_indicator"),
                    "is_primary": bool(fund.get("is_primary", True)),
                    "relevance": fund.get("relevance", "covered"),
                    "answers": answers,
                }
            )

        output.append(
            {
                "source_file": record.get("source_file"),
                "document_fund_name": record.get("document_fund_name"),
                "primary_share_class": record.get("primary_share_class"),
                "fund_answers": fund_answers,
            }
        )

    return output
