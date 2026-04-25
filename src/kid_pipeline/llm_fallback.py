from __future__ import annotations

import base64
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any
from urllib import error, request


LOGGER = logging.getLogger("kid_pipeline.llm_fallback")


def _configure_logger_from_env() -> None:
    level_raw = os.getenv("KID_LLM_LOG_LEVEL", "WARNING").strip().upper()
    level = getattr(logging, level_raw, logging.WARNING)
    LOGGER.setLevel(level)

    if not LOGGER.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        LOGGER.addHandler(handler)
        LOGGER.propagate = False


@dataclass
class LLMProviderConfig:
    name: str
    api_key: str | None
    model: str | None
    api_base: str

    def is_configured(self) -> bool:
        return bool(self.api_key and self.model and self.api_base)


@dataclass
class LLMFallbackConfig:
    providers: list[LLMProviderConfig]
    timeout_seconds: int = 45
    raw_pdf_first: bool = True
    monitor_log_file: str | None = None

    @classmethod
    def from_env(cls) -> "LLMFallbackConfig":
        _configure_logger_from_env()
        timeout_raw = os.getenv("KID_LLM_TIMEOUT_SECONDS", "45")
        raw_pdf_first_raw = os.getenv("KID_LLM_RAW_PDF_FIRST", "1").strip().lower()
        raw_pdf_first = raw_pdf_first_raw not in {"0", "false", "no", "off"}
        monitor_log_file = os.getenv("KID_LLM_MONITOR_LOG_FILE")

        try:
            timeout_seconds = max(int(timeout_raw), 10)
        except ValueError:
            timeout_seconds = 45

        providers: list[LLMProviderConfig] = []

        nvidia = LLMProviderConfig(
            name="nvidia",
            api_key=os.getenv("KID_LLM_NVIDIA_API_KEY"),
            model=os.getenv("KID_LLM_NVIDIA_MODEL", "nvidia/nemotron-retriever-qa"),
            api_base=os.getenv("KID_LLM_NVIDIA_API_BASE", "https://integrate.api.nvidia.com/v1").rstrip("/"),
        )
        if nvidia.is_configured():
            providers.append(nvidia)

        openrouter = LLMProviderConfig(
            name="openrouter",
            api_key=os.getenv("KID_LLM_OPENROUTER_API_KEY"),
            model=os.getenv("KID_LLM_OPENROUTER_MODEL", "openrouter/free"),
            api_base=os.getenv("KID_LLM_OPENROUTER_API_BASE", "https://openrouter.ai/api/v1").rstrip("/"),
        )
        if openrouter.is_configured():
            providers.append(openrouter)

        return cls(
            providers=providers,
            timeout_seconds=timeout_seconds,
            raw_pdf_first=raw_pdf_first,
            monitor_log_file=monitor_log_file,
        )

    def is_configured(self) -> bool:
        return any(provider.is_configured() for provider in self.providers)

    def configured_providers(self) -> list[LLMProviderConfig]:
        return [provider for provider in self.providers if provider.is_configured()]


def _json_from_text(value: str) -> dict[str, Any] | None:
    value = value.strip()
    if not value:
        return None

    try:
        parsed = json.loads(value)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", value, flags=re.DOTALL)
    if not match:
        return None

    try:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        return None

    return None


def _canonical_class(value: str | None) -> str:
    if not isinstance(value, str):
        return ""
    return re.sub(r"[^A-Z0-9]+", "", value.upper())


def _post_chat_completion(
    config: LLMFallbackConfig,
    provider: LLMProviderConfig,
    messages: list[dict[str, Any]],
    mode: str,
) -> tuple[dict[str, Any] | None, str | None]:
    if not provider.is_configured():
        return None, "provider_not_configured"

    url = f"{provider.api_base}/chat/completions"
    payload: dict[str, Any] = {
        "model": provider.model,
        "temperature": 0,
        "messages": messages,
    }

    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {provider.api_key}",
        "Content-Type": "application/json",
    }

    req = request.Request(url=url, data=body, headers=headers, method="POST")
    started = time.time()

    try:
        with request.urlopen(req, timeout=config.timeout_seconds) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")
        except Exception:
            detail = ""
        _log_attempt(
            config,
            provider=provider.name,
            mode=mode,
            success=False,
            duration_ms=int((time.time() - started) * 1000),
            error_message=f"http_{exc.code}: {detail[:220] or exc.reason}",
        )
        return None, f"http_{exc.code}"
    except error.URLError as exc:
        _log_attempt(
            config,
            provider=provider.name,
            mode=mode,
            success=False,
            duration_ms=int((time.time() - started) * 1000),
            error_message=f"url_error: {exc.reason}",
        )
        return None, "url_error"
    except TimeoutError:
        _log_attempt(
            config,
            provider=provider.name,
            mode=mode,
            success=False,
            duration_ms=int((time.time() - started) * 1000),
            error_message="timeout",
        )
        return None, "timeout"

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        _log_attempt(
            config,
            provider=provider.name,
            mode=mode,
            success=False,
            duration_ms=int((time.time() - started) * 1000),
            error_message=f"invalid_json_response: {raw[:220]}",
        )
        return None, "invalid_json_response"

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        _log_attempt(
            config,
            provider=provider.name,
            mode=mode,
            success=False,
            duration_ms=int((time.time() - started) * 1000),
            error_message=f"empty_choices: {raw[:220]}",
        )
        return None, "empty_choices"

    message = choices[0].get("message", {})
    content = _read_message_content(message.get("content", ""))
    if not isinstance(content, str):
        _log_attempt(
            config,
            provider=provider.name,
            mode=mode,
            success=False,
            duration_ms=int((time.time() - started) * 1000),
            error_message="invalid_content",
        )
        return None, "invalid_content"

    parsed = _json_from_text(content)
    if parsed is None:
        _log_attempt(
            config,
            provider=provider.name,
            mode=mode,
            success=False,
            duration_ms=int((time.time() - started) * 1000),
            error_message=f"invalid_json_payload: {content[:220]}",
        )
        return None, "invalid_json_payload"

    _log_attempt(
        config,
        provider=provider.name,
        mode=mode,
        success=True,
        duration_ms=int((time.time() - started) * 1000),
        error_message=None,
    )
    return parsed, None


def _read_message_content(content: Any) -> str | None:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return None

    parts: list[str] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        text = item.get("text") or item.get("content")
        if isinstance(text, str) and text.strip():
            parts.append(text)
    if not parts:
        return None
    return "\n".join(parts)


def _build_messages(system_prompt: str, user_prompt: str, source_file: str, pdf_bytes: bytes | None, raw_pdf: bool) -> list[dict[str, Any]]:
    if raw_pdf and pdf_bytes:
        encoded = base64.b64encode(pdf_bytes).decode("ascii")
        user_content: list[dict[str, Any]] = [
            {"type": "text", "text": user_prompt},
            {
                "type": "file",
                "file": {
                    "filename": source_file,
                    "file_data": f"data:application/pdf;base64,{encoded}",
                },
            },
        ]
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _log_attempt(
    config: LLMFallbackConfig,
    provider: str,
    mode: str,
    success: bool,
    duration_ms: int,
    error_message: str | None,
) -> None:
    if success:
        LOGGER.info("llm_fallback provider=%s mode=%s status=ok duration_ms=%s", provider, mode, duration_ms)
    else:
        LOGGER.warning(
            "llm_fallback provider=%s mode=%s status=failed duration_ms=%s error=%s",
            provider,
            mode,
            duration_ms,
            error_message,
        )

    if not config.monitor_log_file:
        return

    try:
        event = {
            "provider": provider,
            "mode": mode,
            "success": success,
            "duration_ms": duration_ms,
            "error": error_message,
            "timestamp": int(time.time()),
        }
        with open(config.monitor_log_file, "a", encoding="utf-8") as file:
            file.write(json.dumps(event, ensure_ascii=True) + "\n")
    except Exception:
        # Monitoring should never break extraction flow.
        return


def _fund_key(fund: dict[str, Any], index: int) -> str:
    isin = fund.get("isin")
    if isinstance(isin, str) and isin.strip():
        return f"isin::{isin.strip().upper()}"

    class_name = fund.get("class_name")
    if isinstance(class_name, str) and class_name.strip():
        return f"class::{class_name.strip().upper()}"

    return f"idx::{index}"


def _merge_notes(existing: list[str], incoming: list[str]) -> list[str]:
    def _note_key(text: str) -> str:
        cleaned = " ".join(text.split()).lower().replace("’", "'").replace("`", "'")
        return re.sub(r"[^a-z0-9]+", "", cleaned)

    merged: list[str] = []
    seen: set[str] = set()
    for note in existing + incoming:
        if not isinstance(note, str):
            continue
        cleaned = " ".join(note.split())
        key = _note_key(cleaned)
        if cleaned and key not in seen:
            merged.append(cleaned)
            seen.add(key)
    return merged


def _prefer_llm_risk(current: Any, llm_value: Any) -> bool:
    if not isinstance(llm_value, str) or not llm_value.strip():
        return False

    if not isinstance(current, str) or not current.strip():
        return True

    generic_markers = ["scale 1-7", "shown", "not explicitly shown"]
    if any(marker in current.lower() for marker in generic_markers) and re.search(r"\b[1-7]/7\b", llm_value):
        return True

    return False


def _merge_costs(existing: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    merged = dict(existing)

    for field in [
        "initial_charge",
        "max_entry_charge",
        "exit_charge",
        "ongoing_charge",
        "performance_fee",
    ]:
        current = merged.get(field)
        candidate = incoming.get(field)
        if (current is None or current == "") and isinstance(candidate, str) and candidate.strip():
            merged[field] = candidate.strip()

    existing_notes = merged.get("notes") if isinstance(merged.get("notes"), list) else []
    incoming_notes = incoming.get("notes") if isinstance(incoming.get("notes"), list) else []
    merged["notes"] = _merge_notes(existing_notes, incoming_notes)

    return merged


def _merge_fund(existing: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    merged = dict(existing)

    for field in ["class_name", "fund_name", "isin", "investment_strategy", "holding_period"]:
        current = merged.get(field)
        candidate = incoming.get(field)
        if (current is None or current == "") and isinstance(candidate, str) and candidate.strip():
            merged[field] = candidate.strip()

    if _prefer_llm_risk(merged.get("risk_indicator"), incoming.get("risk_indicator")):
        merged["risk_indicator"] = incoming.get("risk_indicator")
    elif (merged.get("risk_indicator") is None or merged.get("risk_indicator") == "") and isinstance(
        incoming.get("risk_indicator"),
        str,
    ):
        merged["risk_indicator"] = incoming.get("risk_indicator")

    existing_costs = merged.get("costs") if isinstance(merged.get("costs"), dict) else {}
    incoming_costs = incoming.get("costs") if isinstance(incoming.get("costs"), dict) else {}
    merged["costs"] = _merge_costs(existing_costs, incoming_costs)

    incoming_primary = incoming.get("is_primary")
    if isinstance(incoming_primary, bool):
        merged["is_primary"] = incoming_primary
    elif isinstance(incoming_primary, str):
        lowered = incoming_primary.strip().lower()
        if lowered in {"true", "false"}:
            merged["is_primary"] = lowered == "true"

    incoming_relevance = incoming.get("relevance")
    if isinstance(incoming_relevance, str):
        lowered = incoming_relevance.strip().lower()
        if lowered in {"covered", "comparison"}:
            merged["relevance"] = lowered

    return merged


def _build_prompt(source_file: str, extracted_payload: dict[str, Any], document_text: str) -> tuple[str, str]:
    system_prompt = (
        "You extract structured data from fund KID/factsheet documents. "
        "Return strict JSON only. Do not include markdown."
    )

    clipped_text = document_text[:22000]
    user_prompt = (
        "Refine the existing extraction for this KID/factsheet document.\n"
        f"Source file: {source_file}\n\n"
        "You must return JSON with this shape:\n"
        "{\n"
        '  "document_fund_name": "string or null",\n'
        '  "primary_share_class": "string or null",\n'
        '  "funds": [\n'
        "    {\n"
        '      "class_name": "string or null",\n'
        '      "fund_name": "string or null",\n'
        '      "isin": "string or null",\n'
        '      "investment_strategy": "string or null",\n'
        '      "holding_period": "string or null",\n'
        '      "risk_indicator": "string or null",\n'
        '      "is_primary": true,\n'
        '      "relevance": "covered or comparison",\n'
        '      "costs": {\n'
        '        "initial_charge": "string or null",\n'
        '        "max_entry_charge": "string or null",\n'
        '        "exit_charge": "string or null",\n'
        '        "ongoing_charge": "string or null",\n'
        '        "performance_fee": "string or null",\n'
        '        "notes": ["string", "..."]\n'
        "      }\n"
        "    }\n"
        "  ]\n"
        "}\n\n"
        "Rules:\n"
        "- Keep deterministic values unless clear evidence in text suggests correction.\n"
        "- If the document contains multiple classes/funds, include all of them.\n"
        "- Identify the main covered class/fund and mark it with is_primary=true and relevance=covered.\n"
        "- Mark comparison-only classes with is_primary=false and relevance=comparison.\n"
        "- Use headline and narrative cues to identify the main class (examples: 'Overall Morningstar Rating ... Class X Shares', class used in risk/holding period narrative).\n"
        "- Keep percentage values with % when applicable (e.g., 1.19%).\n"
        "- Risk indicator should include exact point when identifiable (example: SRI 4/7).\n"
        "- Return null when truly unavailable.\n\n"
        "Existing extraction JSON:\n"
        f"{json.dumps(extracted_payload, ensure_ascii=True)}\n\n"
        "Document text:\n"
        f"{clipped_text}"
    )

    return system_prompt, user_prompt


def apply_llm_fallback(
    extracted_payload: dict[str, Any],
    document_text: str,
    config: LLMFallbackConfig,
    pdf_bytes: bytes | None = None,
) -> dict[str, Any]:
    if not config.is_configured():
        return extracted_payload

    source_file = extracted_payload.get("source_file", "unknown.pdf")
    system_prompt, user_prompt = _build_prompt(source_file, extracted_payload, document_text)
    llm_payload: dict[str, Any] | None = None

    for provider in config.configured_providers():
        if config.raw_pdf_first and pdf_bytes:
            raw_messages = _build_messages(system_prompt, user_prompt, source_file, pdf_bytes, raw_pdf=True)
            llm_payload, _ = _post_chat_completion(config, provider, raw_messages, mode="raw_pdf")
            if isinstance(llm_payload, dict):
                break

        text_messages = _build_messages(system_prompt, user_prompt, source_file, None, raw_pdf=False)
        llm_payload, _ = _post_chat_completion(config, provider, text_messages, mode="text_only")
        if isinstance(llm_payload, dict):
            break

    if not isinstance(llm_payload, dict):
        return extracted_payload

    llm_funds = llm_payload.get("funds")
    if not isinstance(llm_funds, list):
        return extracted_payload

    merged_payload = dict(extracted_payload)

    existing_name = merged_payload.get("document_fund_name")
    llm_name = llm_payload.get("document_fund_name")
    if (existing_name is None or existing_name == "") and isinstance(llm_name, str) and llm_name.strip():
        merged_payload["document_fund_name"] = llm_name.strip()

    existing_funds = merged_payload.get("funds") if isinstance(merged_payload.get("funds"), list) else []
    existing_map = {_fund_key(fund, idx): fund for idx, fund in enumerate(existing_funds) if isinstance(fund, dict)}

    for idx, llm_fund in enumerate(llm_funds):
        if not isinstance(llm_fund, dict):
            continue

        key = _fund_key(llm_fund, idx)
        if key in existing_map:
            existing_map[key] = _merge_fund(existing_map[key], llm_fund)
            continue

        has_signal = any(
            bool(llm_fund.get(field))
            for field in ["class_name", "fund_name", "isin", "investment_strategy", "holding_period", "risk_indicator"]
        )
        if has_signal:
            incoming_costs = llm_fund.get("costs") if isinstance(llm_fund.get("costs"), dict) else {}
            llm_fund["costs"] = _merge_costs({}, incoming_costs)

            incoming_primary = llm_fund.get("is_primary")
            if isinstance(incoming_primary, str):
                lowered = incoming_primary.strip().lower()
                if lowered in {"true", "false"}:
                    llm_fund["is_primary"] = lowered == "true"

            incoming_relevance = llm_fund.get("relevance")
            if isinstance(incoming_relevance, str):
                lowered = incoming_relevance.strip().lower()
                if lowered in {"covered", "comparison"}:
                    llm_fund["relevance"] = lowered

            existing_map[key] = llm_fund

    llm_primary = llm_payload.get("primary_share_class")
    if isinstance(llm_primary, str) and llm_primary.strip():
        llm_primary_clean = llm_primary.strip()
        llm_primary_key = _canonical_class(llm_primary_clean)
        existing_primary = merged_payload.get("primary_share_class")
        existing_primary_key = _canonical_class(existing_primary if isinstance(existing_primary, str) else None)

        merged_funds = list(existing_map.values())
        fund_keys = {
            _canonical_class(fund.get("class_name") if isinstance(fund, dict) else None)
            for fund in merged_funds
        }

        if (not existing_primary_key) or (existing_primary_key not in fund_keys and llm_primary_key in fund_keys):
            merged_payload["primary_share_class"] = llm_primary_clean

    merged_payload["funds"] = list(existing_map.values())
    return merged_payload
