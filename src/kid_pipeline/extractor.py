from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

try:
    import pdfplumber
except Exception:  # pragma: no cover - optional import for environments without pdfplumber
    pdfplumber = None

from pypdf import PdfReader

from .llm_fallback import LLMFallbackConfig, apply_llm_fallback
from .semantic_matcher import SemanticMatch, SemanticMatcher

ISIN_PATTERN = re.compile(r"\b[A-Z]{2}[A-Z0-9]{10}\b")
PERCENT_WITH_SIGN_PATTERN = re.compile(r"\d{1,2}[.,]\d{1,2}%")
PERCENT_NUMBER_PATTERN = re.compile(r"\d{1,2}[.,]\d{1,2}")
CLASS_NAME_PATTERN = r"[A-Z]{1,4}(?:\s+[A-Z]{1,4}){0,2}"
CLASS_ISIN_ROW_PATTERN = re.compile(rf"^({CLASS_NAME_PATTERN})\s+([A-Z]{{2}}[A-Z0-9]{{10}})\b")
FEE_ROW_PATTERN = re.compile(
    rf"^({CLASS_NAME_PATTERN})\s+([0-9]+[.,][0-9]+)\s+(none|[0-9]+[.,][0-9]+)\s+([0-9]+[.,][0-9]+)\s+(none|[0-9]+[.,][0-9]+)$",
    flags=re.IGNORECASE,
)

_SEMANTIC_MATCHER: SemanticMatcher | None = None


def _get_semantic_matcher() -> SemanticMatcher:
    global _SEMANTIC_MATCHER
    if _SEMANTIC_MATCHER is None:
        _SEMANTIC_MATCHER = SemanticMatcher.from_env()
    return _SEMANTIC_MATCHER


@dataclass
class CostBreakdown:
    initial_charge: str | None = None
    max_entry_charge: str | None = None
    exit_charge: str | None = None
    ongoing_charge: str | None = None
    performance_fee: str | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CostBreakdown":
        notes = data.get("notes") if isinstance(data.get("notes"), list) else []
        return cls(
            initial_charge=data.get("initial_charge"),
            max_entry_charge=data.get("max_entry_charge"),
            exit_charge=data.get("exit_charge"),
            ongoing_charge=data.get("ongoing_charge"),
            performance_fee=data.get("performance_fee"),
            notes=[str(note) for note in notes if isinstance(note, str) and note.strip()],
        )


@dataclass
class FundEntry:
    class_name: str | None
    fund_name: str | None
    isin: str | None
    investment_strategy: str | None
    holding_period: str | None
    risk_indicator: str | None
    is_primary: bool = True
    relevance: str = "covered"
    costs: CostBreakdown = field(default_factory=CostBreakdown)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["costs"] = self.costs.to_dict()
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FundEntry":
        costs_data = data.get("costs") if isinstance(data.get("costs"), dict) else {}
        is_primary_raw = data.get("is_primary", True)
        if isinstance(is_primary_raw, bool):
            is_primary = is_primary_raw
        else:
            is_primary = str(is_primary_raw).strip().lower() in {"1", "true", "yes"}

        relevance_raw = data.get("relevance")
        relevance = relevance_raw if isinstance(relevance_raw, str) and relevance_raw.strip() else "covered"

        return cls(
            class_name=data.get("class_name"),
            fund_name=data.get("fund_name"),
            isin=data.get("isin"),
            investment_strategy=data.get("investment_strategy"),
            holding_period=data.get("holding_period"),
            risk_indicator=data.get("risk_indicator"),
            is_primary=is_primary,
            relevance=relevance,
            costs=CostBreakdown.from_dict(costs_data),
        )


@dataclass
class DocumentRecord:
    source_file: str
    document_fund_name: str | None
    primary_share_class: str | None
    funds: list[FundEntry]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_file": self.source_file,
            "document_fund_name": self.document_fund_name,
            "primary_share_class": self.primary_share_class,
            "funds": [fund.to_dict() for fund in self.funds],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DocumentRecord":
        funds_raw = data.get("funds") if isinstance(data.get("funds"), list) else []
        funds = [FundEntry.from_dict(fund) for fund in funds_raw if isinstance(fund, dict)]
        return cls(
            source_file=str(data.get("source_file", "unknown.pdf")),
            document_fund_name=data.get("document_fund_name"),
            primary_share_class=data.get("primary_share_class"),
            funds=funds,
        )


def _normalize_whitespace(value: str) -> str:
    compact = re.sub(r"\s+", " ", value).strip()
    if len(compact) > 2000:
        return compact
    return _repair_split_words(compact)


def _repair_split_words(text: str) -> str:
    repaired = text

    # Targeted OCR artifact repair; keep rules narrow to avoid damaging normal text.
    pairs = {
        "Kno x": "Knox",
        "w ill": "will",
        "g lobal": "global",
        "o f": "of",
        "r eflected": "reflected",
        "ave rage": "average",
        "co sts": "costs",
    }
    for source, target in pairs.items():
        repaired = repaired.replace(source, target)

    return repaired


def _unique_in_order(values: Iterable[str]) -> list[str]:
    output: list[str] = []
    for value in values:
        if value not in output:
            output.append(value)
    return output


def _extract_text_pdfplumber(pdf_path: Path) -> str:
    if pdfplumber is None:
        return ""

    with pdfplumber.open(str(pdf_path)) as pdf:
        return "\n".join((page.extract_text() or "") for page in pdf.pages)


def _extract_text_pypdf(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _prepare_lines(text: str) -> list[str]:
    raw_lines = [line.replace("\xa0", " ").strip() for line in text.splitlines()]
    return [_normalize_whitespace(line) for line in raw_lines if line]


def _search_phrase(text: str, pattern: str) -> str | None:
    normalized = _normalize_whitespace(text)
    match = re.search(pattern, normalized, flags=re.IGNORECASE)
    if not match:
        return None
    return _normalize_whitespace(match.group(0))


def _semantic_matches(lines: list[str], queries: list[str], top_k: int = 3) -> list[SemanticMatch]:
    matcher = _get_semantic_matcher()
    return matcher.query(lines=lines, queries=queries, top_k=top_k)


def _semantic_window(lines: list[str], match: SemanticMatch, before: int = 1, after: int = 2) -> str:
    start = max(match.index - before, 0)
    end = min(match.index + after + 1, len(lines))
    return " ".join(lines[start:end])


def _extract_document_fund_name(lines: list[str]) -> str | None:
    for line in lines[:40]:
        cleaned = line.replace("TM", "").replace("™", "").strip()
        lowered = cleaned.lower()

        if "factsheet" in lowered:
            cleaned = cleaned[: lowered.index("factsheet")].strip()
            lowered = cleaned.lower()

        if lowered in {"fund objective", "company profile", "profile"}:
            continue
        if "marketing communication" in lowered or "overall morningstar rating" in lowered:
            continue

        if re.search(r"\b(fund|portfolio)\b", lowered) and len(cleaned.split()) >= 3:
            return cleaned

    return None


def _looks_like_chart_noise(line: str) -> bool:
    lowered = line.lower()
    if "past performance" in lowered:
        return True
    if "calendar year performance" in lowered:
        return True
    if "performance %" in lowered:
        return True
    if "returns are annualized" in lowered:
        return True
    if "class 03/" in lowered:
        return True
    if "other personal securities account costs" in lowered:
        return True
    if re.search(r"\b\d{2}/\d{2}\b", line):
        return True
    if re.fullmatch(r"[0-9.,%\- ]+", line):
        return True
    if re.match(r"^\d{1,3}[.,]\d", line):
        return True
    return False


def _clean_strategy_text(text: str) -> str:
    text = text.replace("•", "; ")
    text = re.sub(r"\bassumes an investment of .*?(?:;|$)", " ", text, flags=re.IGNORECASE)
    text = re.sub(
        r"\bother personal securities account costs.*?(?:;|$)",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\bcomplete 12 month returns\s*%", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\b\d{2,3}[.,]\d\b", " ", text)
    text = re.sub(r"\b\d{2}/\d{2}(?:\s+\d{2})+\s+\d{2}/\d{2}\b", " ", text)
    text = _normalize_whitespace(text).strip(" ;")

    deduped_parts: list[str] = []
    for part in text.split(";"):
        cleaned = part.strip(" .")
        if not cleaned:
            continue
        if cleaned in deduped_parts:
            continue
        deduped_parts.append(cleaned)

    return "; ".join(deduped_parts)


def _extract_strategy(lines: list[str], text: str) -> str | None:
    for idx, line in enumerate(lines):
        if "Seeks " in line and " by:" in line:
            collected = [line[line.find("Seeks ") :]]
            for next_line in lines[idx + 1 : idx + 30]:
                lowered = next_line.lower()
                if lowered.startswith("profile") or lowered.startswith("risk"):
                    break
                if lowered.startswith("this fund is classed"):
                    break
                if "complete 12 month returns" in lowered:
                    break
                if "share class information" in lowered:
                    break
                if _looks_like_chart_noise(next_line):
                    continue
                collected.append(next_line)

            candidate = _clean_strategy_text(" ".join(collected))
            if len(candidate.split()) >= 8:
                return candidate

    objective = _search_phrase(text, r"The objective of the Fund is .*?\.")
    policy = _search_phrase(text, r"The investment policy .*?\.")

    if objective and policy:
        return f"{objective} {policy}"
    if objective:
        return objective

    semantic = _semantic_matches(
        lines,
        queries=[
            "investment strategy objective what the fund invests in",
            "seeks long-term growth by investing primarily",
            "portfolio strategy investment policy",
        ],
        top_k=3,
    )
    if semantic:
        candidate = _clean_strategy_text(" ".join(_semantic_window(lines, match) for match in semantic))
        if len(candidate.split()) >= 8:
            return candidate

    return None


def _extract_holding_period(text: str, lines: list[str]) -> str | None:
    normalized = _normalize_whitespace(text)

    match = re.search(r"keep your investment .*? for (\d+\s+years?)", normalized, flags=re.IGNORECASE)
    if match:
        return f"{match.group(1)} (recommended)"

    match = re.search(r"recommended holding period[^.]*?(\d+\s+years?)", normalized, flags=re.IGNORECASE)
    if match:
        return f"{match.group(1)} (recommended)"

    match = re.search(r"period of at least (\d+\s+years?)", normalized, flags=re.IGNORECASE)
    if match:
        return f"at least {match.group(1)}"

    semantic = _semantic_matches(
        lines,
        queries=[
            "recommended holding period",
            "how long keep investment",
            "minimum investment horizon years",
        ],
        top_k=2,
    )
    for match_info in semantic:
        window = _semantic_window(lines, match_info, before=1, after=2)
        year_match = re.search(r"(\d+\s+years?)", window, flags=re.IGNORECASE)
        if year_match:
            if "recommend" in window.lower() or "keep your investment" in window.lower():
                return f"{year_match.group(1)} (recommended)"
            return year_match.group(1)

    return None


def _color_brightness(color: Any) -> float:
    if color is None:
        return 0.0
    if isinstance(color, (int, float)):
        return float(color)
    if isinstance(color, (list, tuple)) and color:
        values = [float(value) for value in color[:3]]
        return sum(values) / len(values)
    return 0.0


def _extract_visual_risk_point(pdf_path: Path) -> int | None:
    if pdfplumber is None:
        return None

    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            if not pdf.pages:
                return None
            page = pdf.pages[0]
            chars = [
                char
                for char in page.chars
                if char.get("text") in set("1234567")
                and float(char.get("size", 0)) >= 10
                and float(char.get("x0", 999)) < 250
            ]
    except Exception:
        return None

    if not chars:
        return None

    chars.sort(key=lambda char: (float(char.get("top", 0)), float(char.get("x0", 0))))
    rows: list[tuple[float, list[dict[str, Any]]]] = []

    for char in chars:
        top = float(char.get("top", 0))
        if not rows or abs(top - rows[-1][0]) > 2.0:
            rows.append((top, [char]))
            continue
        rows[-1][1].append(char)

    for _, row_chars in rows:
        unique_digits = sorted({str(char.get("text")) for char in row_chars})
        if unique_digits != list("1234567"):
            continue

        ranked = sorted(
            row_chars,
            key=lambda char: _color_brightness(char.get("non_stroking_color")),
            reverse=True,
        )
        if not ranked:
            continue

        if _color_brightness(ranked[0].get("non_stroking_color")) < 0.70:
            continue

        digit = str(ranked[0].get("text"))
        if digit.isdigit() and digit in "1234567":
            return int(digit)

    return None


def _extract_nurs_kii_values(text: str) -> list[str]:
    normalized = _normalize_whitespace(text)
    match = re.search(r"NURS-KII Rating\s+([1-7](?:\s+[1-7]){0,7})", normalized, flags=re.IGNORECASE)
    if not match:
        return []
    return re.findall(r"[1-7]", match.group(1))


def _extract_document_risk_indicator(text: str, pdf_path: Path) -> str | None:
    normalized = _normalize_whitespace(text)
    nurs_values = _extract_nurs_kii_values(normalized)
    if nurs_values:
        if len(set(nurs_values)) == 1:
            return f"NURS-KII {nurs_values[0]}/7"
        return "NURS-KII ratings " + ", ".join(f"{value}/7" for value in nurs_values)

    visual_point = _extract_visual_risk_point(pdf_path)

    if re.search(r"summary risk indicator\s*\(SRI\)", normalized, flags=re.IGNORECASE):
        if visual_point is not None:
            return f"SRI {visual_point}/7"
        return "SRI scale 1-7"

    if re.search(r"synthetic risk and reward indicator\s*\(SRRI\)", normalized, flags=re.IGNORECASE):
        if visual_point is not None:
            return f"SRRI {visual_point}/7"
        return "SRRI scale 1-7"

    if visual_point is not None:
        return f"Risk indicator {visual_point}/7"

    if re.search(r"\b1\s+2\s+3\s+4\s+5\s+6\s+7\b", normalized):
        return "Risk scale 1-7 shown"

    return None


def _normalize_percent(value: str) -> str | None:
    raw = value.replace("%", "").replace(",", ".").strip()
    try:
        return f"{float(raw):.2f}%"
    except ValueError:
        return None


def _normalize_charge(value: str | None, as_percent: bool = False) -> str | None:
    if value is None:
        return None

    normalized = value.strip()
    if not normalized:
        return None

    lowered = normalized.lower()
    if lowered in {"none", "nil"}:
        return lowered.upper() if lowered == "nil" else "none"

    if as_percent:
        if normalized.endswith("%"):
            return _normalize_percent(normalized)
        if re.fullmatch(r"\d{1,2}[.,]\d{1,2}", normalized):
            return _normalize_percent(normalized)

    return normalized


def _extract_initial_charge(text: str) -> str | None:
    normalized = _normalize_whitespace(text)
    match = re.search(r"Initial Charge\s+([A-Za-z0-9.%\-/]+)", normalized, flags=re.IGNORECASE)
    if not match:
        return None
    return _normalize_charge(match.group(1), as_percent=True)


def _extract_primary_isin(lines: list[str], text: str) -> str | None:
    for line in lines:
        if "ISIN" in line:
            matches = ISIN_PATTERN.findall(line)
            if matches:
                return matches[0]

    matches = ISIN_PATTERN.findall(text)
    return matches[0] if matches else None


def _extract_primary_ongoing_cost(lines: list[str], text: str) -> str | None:
    for line in lines:
        if "Ongoing Charges Figure" in line:
            matches = PERCENT_WITH_SIGN_PATTERN.findall(line)
            if matches:
                return _normalize_percent(matches[0])

    for idx, line in enumerate(lines):
        if "Fees & Charges" in line:
            for candidate in lines[idx + 1 : idx + 25]:
                lowered = candidate.lower()
                if "ongoing charges include" in lowered:
                    break
                values = PERCENT_NUMBER_PATTERN.findall(candidate)
                if len(values) >= 2 and "none" in lowered:
                    return _normalize_percent(values[1])

    normalized = _normalize_whitespace(text)
    match = re.search(
        r"Ongoing Charges Figure.*?(\d{1,2}[.,]\d{1,2}%)",
        normalized,
        flags=re.IGNORECASE,
    )
    if match:
        return _normalize_percent(match.group(1))

    match = re.search(
        r"Ongoing Charge\s*%\**\s*([0-9]{1,2}[.,][0-9]{1,2})",
        normalized,
        flags=re.IGNORECASE,
    )
    if match:
        return _normalize_percent(match.group(1))

    semantic = _semantic_matches(
        lines,
        queries=[
            "ongoing charge fee percentage",
            "ongoing costs management fees",
            "what are the fees",
        ],
        top_k=3,
    )
    for match_info in semantic:
        window = _semantic_window(lines, match_info, before=0, after=1)
        percent_match = re.search(r"([0-9]{1,2}[.,][0-9]{1,2}%?)", window)
        if percent_match:
            return _normalize_charge(percent_match.group(1), as_percent=True)

    return None


def _normalize_class_name(value: str) -> str:
    return _normalize_whitespace(value).upper()


def _canonical_class_key(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"[^A-Z0-9]+", "", value.upper())


def _extract_primary_share_class_hint(lines: list[str], text: str) -> str | None:
    normalized = _normalize_whitespace(text)

    patterns = [
        r"Overall\s+Morningstar\s+Rating(?:TM|™)?\s+Class\s+([A-Z]{1,4}(?:\s+[A-Z]{1,4}){0,2})\s+Shares",
        r"inception date of Class\s+([A-Z]{1,4}(?:\s+[A-Z]{1,4}){0,2})\b",
    ]

    for pattern in patterns:
        match = re.search(pattern, normalized, flags=re.IGNORECASE)
        if match:
            return _normalize_class_name(match.group(1))

    for line in lines[:40]:
        match = re.search(r"\bClass\s+([A-Z]{1,4}(?:\s+[A-Z]{1,4}){0,2})\s+Shares\b", line, flags=re.IGNORECASE)
        if match:
            return _normalize_class_name(match.group(1))

    semantic = _semantic_matches(
        lines,
        queries=[
            "overall rating class shares",
            "share class this factsheet is for",
            "inception date of class",
        ],
        top_k=3,
    )
    for match_info in semantic:
        line = lines[match_info.index]
        match = re.search(r"\bClass\s+([A-Z]{1,4}(?:\s+[A-Z]{1,4}){0,2})\b", line, flags=re.IGNORECASE)
        if match:
            return _normalize_class_name(match.group(1))

    return None


def _apply_relevance_labels(funds: list[FundEntry], primary_share_class_hint: str | None) -> str | None:
    if not funds:
        return None

    if not primary_share_class_hint:
        # If LLM already marked primary/comparison relevance, honor it.
        has_explicit_labels = any(
            (fund.relevance in {"covered", "comparison"} and not fund.is_primary)
            or (fund.relevance == "comparison")
            for fund in funds
        )
        if has_explicit_labels:
            primary_candidates = [fund for fund in funds if fund.is_primary and fund.relevance != "comparison"]
            if len(primary_candidates) == 1 and primary_candidates[0].class_name:
                primary_candidates[0].relevance = "covered"
                return primary_candidates[0].class_name

            if primary_candidates:
                for fund in primary_candidates:
                    fund.relevance = "covered"
                return None

        for fund in funds:
            fund.is_primary = True
            fund.relevance = "covered"

        if len(funds) == 1 and funds[0].class_name:
            return funds[0].class_name
        return None

    hint_key = _canonical_class_key(primary_share_class_hint)
    matched_primary: str | None = None

    for fund in funds:
        class_key = _canonical_class_key(fund.class_name)
        if class_key and class_key == hint_key:
            fund.is_primary = True
            fund.relevance = "covered"
            matched_primary = fund.class_name
            continue

        fund.is_primary = False
        fund.relevance = "comparison"

    if matched_primary:
        return matched_primary

    # If no class matched the hint, avoid misclassifying everything as comparison.
    for fund in funds:
        fund.is_primary = True
        fund.relevance = "covered"
    return None


def _filter_main_funds(document: DocumentRecord, main_funds_only: bool) -> DocumentRecord:
    if not main_funds_only:
        return document

    selected = [fund for fund in document.funds if fund.is_primary]
    if not selected:
        selected = list(document.funds)

    for fund in selected:
        fund.is_primary = True
        fund.relevance = "covered"

    document.funds = selected

    if document.primary_share_class:
        primary_key = _canonical_class_key(document.primary_share_class)
        has_primary = any(_canonical_class_key(fund.class_name) == primary_key for fund in document.funds)
        if not has_primary:
            document.primary_share_class = None

    if not document.primary_share_class and len(document.funds) == 1 and document.funds[0].class_name:
        document.primary_share_class = document.funds[0].class_name

    return document


def _extract_class_to_isin(lines: list[str]) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []

    for line in lines:
        if "Class ISIN" in line:
            continue
        match = CLASS_ISIN_ROW_PATTERN.match(line)
        if not match:
            continue
        class_name = _normalize_class_name(match.group(1))
        if class_name in {"ISIN", "CLASS"}:
            continue
        isin = match.group(2)
        rows.append((class_name, isin))

    deduped: list[tuple[str, str]] = []
    seen: set[str] = set()
    for class_name, isin in rows:
        key = f"{class_name}|{isin}"
        if key in seen:
            continue
        seen.add(key)
        deduped.append((class_name, isin))
    return deduped


def _extract_fee_rows(lines: list[str]) -> dict[str, CostBreakdown]:
    anchor_index: int | None = None
    for idx, line in enumerate(lines):
        if "Fees & Charges" in line:
            anchor_index = idx
            break

    if anchor_index is None:
        return {}

    rows: dict[str, CostBreakdown] = {}
    for line in lines[anchor_index + 1 : anchor_index + 80]:
        lowered = line.lower()
        if "holdings & allocations" in lowered:
            break
        if lowered.startswith("holdings"):
            break

        match = FEE_ROW_PATTERN.match(line)
        if not match:
            continue

        class_name = _normalize_class_name(match.group(1))
        rows[class_name] = CostBreakdown(
            max_entry_charge=_normalize_charge(match.group(2), as_percent=True),
            exit_charge=_normalize_charge(match.group(3), as_percent=True),
            ongoing_charge=_normalize_charge(match.group(4), as_percent=True),
            performance_fee=_normalize_charge(match.group(5), as_percent=True),
        )

    return rows


def _extract_fee_notes(text: str) -> list[str]:
    normalized = _normalize_whitespace(text)
    notes: list[str] = []
    seen_keys: set[str] = set()

    def _note_key(value: str) -> str:
        lowered = value.lower().replace("’", "'").replace("`", "'")
        lowered = re.sub(r"[^a-z0-9]+", "", lowered)
        return lowered

    def _add_note(value: str | None) -> None:
        if not value:
            return
        cleaned = _normalize_whitespace(value)
        if not cleaned:
            return
        normalized_cleaned = cleaned.lower().replace("’", "'").replace("`", "'")
        for existing in notes:
            normalized_existing = existing.lower().replace("’", "'").replace("`", "'")
            if normalized_cleaned in normalized_existing or normalized_existing in normalized_cleaned:
                return
        key = _note_key(cleaned)
        if key and key not in seen_keys:
            notes.append(cleaned)
            seen_keys.add(key)

    primary_match = re.search(
        r"Ongoing charges include .*?(?:costs over the last year\.|less than this\.)",
        normalized,
        flags=re.IGNORECASE,
    )
    if primary_match:
        _add_note(primary_match.group(0))

    for pattern in [
        r"\*This is the maximum figure; .*?less than this\.",
        r"\*\*Ongoing Charge include .*?costs over the last year\.",
    ]:
        match = re.search(pattern, normalized, flags=re.IGNORECASE)
        if not match:
            continue
        _add_note(match.group(0))

    ocf_note_match = re.search(
        r"\*The OCF is the total expenses paid by the fund .*?periods ending February and August\.",
        normalized,
        flags=re.IGNORECASE,
    )
    if ocf_note_match:
        _add_note(ocf_note_match.group(0))

    pricing_note_match = re.search(
        r"\*Please note as of .*?the fund will be changing to daily pricing\.",
        normalized,
        flags=re.IGNORECASE,
    )
    if pricing_note_match:
        _add_note(pricing_note_match.group(0))

    return notes


def _extract_isin_list_after_label(text: str, label: str = "ISIN") -> list[str]:
    normalized = _normalize_whitespace(text)
    match = re.search(rf"{label}\s+((?:[A-Z]{{2}}[A-Z0-9]{{10}}\s*){{1,10}})", normalized, flags=re.IGNORECASE)
    if match:
        return _unique_in_order(ISIN_PATTERN.findall(match.group(1)))
    return _unique_in_order(ISIN_PATTERN.findall(normalized))


def _extract_share_classes_from_ocf_context(text: str) -> list[str]:
    normalized = _normalize_whitespace(text)
    anchor_index = normalized.find("Asset Allocation Analysis")
    if anchor_index < 0:
        return []

    segment = normalized[max(0, anchor_index - 180) : anchor_index]
    tail_segment = segment[-120:]

    matches = re.findall(r"([A-Z][A-Za-z ]+?Net Income Shares)", tail_segment, flags=re.IGNORECASE)
    if len(matches) < 2:
        matches = re.findall(r"([A-Z][A-Za-z ]+?Net Income Shares)", segment, flags=re.IGNORECASE)

    class_names: list[str] = []
    for raw_match in matches:
        candidate = _normalize_whitespace(raw_match)
        candidate = re.sub(r"\bshares\b", "Shares", candidate, flags=re.IGNORECASE)
        if "distribution" in candidate.lower():
            continue
        if len(candidate.split()) > 6:
            continue
        if candidate not in class_names:
            class_names.append(candidate)

    return class_names[-2:]


def _extract_ocf_values(text: str) -> list[str]:
    normalized = _normalize_whitespace(text)
    match = re.search(
        r"Ongoing Charges Figure \(OCF\)\*\s+([0-9.,%]+(?:\s+[0-9.,%]+){0,7})",
        normalized,
        flags=re.IGNORECASE,
    )
    if not match:
        return []

    values = [_normalize_percent(raw) for raw in PERCENT_WITH_SIGN_PATTERN.findall(match.group(1))]
    return [value for value in values if value]


def _merge_notes(existing: list[str], incoming: list[str]) -> list[str]:
    merged = list(existing)
    seen = {
        re.sub(r"[^a-z0-9]+", "", _normalize_whitespace(note).lower().replace("’", "'"))
        for note in merged
        if isinstance(note, str)
    }
    for note in incoming:
        if not isinstance(note, str):
            continue
        cleaned = _normalize_whitespace(note)
        key = re.sub(r"[^a-z0-9]+", "", cleaned.lower().replace("’", "'"))
        if cleaned and key not in seen:
            merged.append(cleaned)
            seen.add(key)
    return merged


def _extract_dual_class_ocf_funds(
    text: str,
    document_fund_name: str | None,
    strategy: str | None,
    holding_period: str | None,
    document_risk: str | None,
    initial_charge: str | None,
    fee_notes: list[str],
) -> list[FundEntry]:
    class_names = _extract_share_classes_from_ocf_context(text)
    if not class_names:
        return []

    isins = _extract_isin_list_after_label(text)
    ocf_values = _extract_ocf_values(text)
    nurs_values = _extract_nurs_kii_values(text)

    count = max(len(class_names), len(isins), len(ocf_values))
    if count <= 1:
        return []

    funds: list[FundEntry] = []
    for idx in range(count):
        class_name = class_names[idx] if idx < len(class_names) else f"Share Class {idx + 1}"
        isin = isins[idx] if idx < len(isins) else None
        ocf = ocf_values[idx] if idx < len(ocf_values) else None

        if idx < len(nurs_values):
            risk = f"NURS-KII {nurs_values[idx]}/7"
        else:
            risk = document_risk

        costs = CostBreakdown(
            initial_charge=initial_charge,
            ongoing_charge=ocf,
            notes=list(fee_notes),
        )

        funds.append(
            FundEntry(
                class_name=class_name,
                fund_name=document_fund_name,
                isin=isin,
                investment_strategy=strategy,
                holding_period=holding_period,
                risk_indicator=risk,
                costs=costs,
            )
        )

    return funds


def _should_run_llm_fallback(mode: str, config: LLMFallbackConfig) -> bool:
    mode_normalized = mode.lower().strip()
    if mode_normalized == "off":
        return False
    if mode_normalized == "on":
        return True
    return config.is_configured()


def extract_record(
    pdf_path: Path | str,
    llm_config: LLMFallbackConfig | None = None,
    llm_fallback_mode: str = "auto",
    main_funds_only: bool = True,
) -> DocumentRecord:
    path = Path(pdf_path)
    plumber_text = _extract_text_pdfplumber(path)
    pypdf_text = _extract_text_pypdf(path)
    combined_text = "\n".join(part for part in (plumber_text, pypdf_text) if part)
    if not combined_text:
        raise ValueError(f"No text extracted from {path}")

    primary_text = plumber_text or pypdf_text
    lines = _prepare_lines(primary_text)

    document_fund_name = _extract_document_fund_name(lines)
    strategy = _extract_strategy(lines, combined_text)
    holding_period = _extract_holding_period(combined_text, lines)
    document_risk = _extract_document_risk_indicator(combined_text, path)
    primary_share_class_hint = _extract_primary_share_class_hint(lines, combined_text)
    initial_charge = _extract_initial_charge(combined_text)
    fee_notes = _extract_fee_notes(combined_text)

    funds: list[FundEntry] = []

    class_to_isin = _extract_class_to_isin(lines)
    class_fee_rows = _extract_fee_rows(lines)

    if class_to_isin:
        class_names_with_isin = {class_name for class_name, _ in class_to_isin}

        for class_name, isin in class_to_isin:
            costs = class_fee_rows.get(class_name, CostBreakdown())
            if initial_charge and not costs.initial_charge:
                costs.initial_charge = initial_charge
            if fee_notes:
                costs.notes = _merge_notes(costs.notes, fee_notes)

            funds.append(
                FundEntry(
                    class_name=class_name,
                    fund_name=document_fund_name,
                    isin=isin,
                    investment_strategy=strategy,
                    holding_period=holding_period,
                    risk_indicator=document_risk,
                    costs=costs,
                )
            )

        for class_name, costs in class_fee_rows.items():
            if class_name in class_names_with_isin:
                continue
            if initial_charge and not costs.initial_charge:
                costs.initial_charge = initial_charge
            if fee_notes:
                costs.notes = _merge_notes(costs.notes, fee_notes)
            funds.append(
                FundEntry(
                    class_name=class_name,
                    fund_name=document_fund_name,
                    isin=None,
                    investment_strategy=strategy,
                    holding_period=holding_period,
                    risk_indicator=document_risk,
                    costs=costs,
                )
            )

    if not funds:
        funds = _extract_dual_class_ocf_funds(
            text=combined_text,
            document_fund_name=document_fund_name,
            strategy=strategy,
            holding_period=holding_period,
            document_risk=document_risk,
            initial_charge=initial_charge,
            fee_notes=fee_notes,
        )

    if not funds:
        primary_isin = _extract_primary_isin(lines, combined_text)
        ongoing_cost = _extract_primary_ongoing_cost(lines, combined_text)

        costs = CostBreakdown(
            initial_charge=initial_charge,
            ongoing_charge=ongoing_cost,
            notes=fee_notes,
        )

        funds = [
            FundEntry(
                class_name=None,
                fund_name=document_fund_name,
                isin=primary_isin,
                investment_strategy=strategy,
                holding_period=holding_period,
                risk_indicator=document_risk,
                costs=costs,
            )
        ]

    document = DocumentRecord(
        source_file=path.name,
        document_fund_name=document_fund_name,
        primary_share_class=primary_share_class_hint,
        funds=funds,
    )

    config = llm_config or LLMFallbackConfig.from_env()
    if _should_run_llm_fallback(llm_fallback_mode, config) and config.is_configured():
        pdf_bytes: bytes | None = None
        try:
            pdf_bytes = path.read_bytes()
        except OSError:
            pdf_bytes = None

        merged_payload = apply_llm_fallback(document.to_dict(), combined_text, config, pdf_bytes=pdf_bytes)
        document = DocumentRecord.from_dict(merged_payload)

    effective_hint = primary_share_class_hint or document.primary_share_class
    detected_primary = _apply_relevance_labels(document.funds, effective_hint)
    document.primary_share_class = detected_primary or effective_hint

    document = _filter_main_funds(document, main_funds_only=main_funds_only)

    return document


def extract_records(
    input_dir: Path | str,
    llm_config: LLMFallbackConfig | None = None,
    llm_fallback_mode: str = "auto",
    main_funds_only: bool = True,
) -> list[DocumentRecord]:
    directory = Path(input_dir)
    pdf_paths = sorted(directory.glob("*.pdf"))
    return [
        extract_record(
            path,
            llm_config=llm_config,
            llm_fallback_mode=llm_fallback_mode,
            main_funds_only=main_funds_only,
        )
        for path in pdf_paths
    ]


def to_dict_list(records: Iterable[DocumentRecord]) -> list[dict[str, Any]]:
    return [record.to_dict() for record in records]
