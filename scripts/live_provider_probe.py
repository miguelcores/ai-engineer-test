from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kid_pipeline.llm_fallback import (  # noqa: E402
    LLMFallbackConfig,
    apply_llm_fallback,
    _post_chat_completion,
)


def main() -> None:
    cfg = LLMFallbackConfig.from_env()
    cfg.timeout_seconds = 8
    providers = cfg.configured_providers()
    print("configured_providers", [provider.name for provider in providers])

    for provider in providers:
        response, _ = _post_chat_completion(
            cfg,
            provider,
            [
                {"role": "system", "content": "You are a strict JSON API."},
                {"role": "user", "content": 'Return exactly this JSON object and nothing else: {"health":"ok"}'},
            ],
            mode="probe_text",
        )
        print(f"provider_probe[{provider.name}]", "ok" if isinstance(response, dict) else "failed")

    payload = {
        "source_file": "probe.pdf",
        "document_fund_name": "Probe Fund",
        "primary_share_class": None,
        "funds": [
            {
                "class_name": "I USD",
                "fund_name": "Probe Fund",
                "isin": "LU0000000001",
                "investment_strategy": "",
                "holding_period": "",
                "risk_indicator": "",
                "is_primary": True,
                "relevance": "covered",
                "costs": {
                    "initial_charge": None,
                    "max_entry_charge": None,
                    "exit_charge": None,
                    "ongoing_charge": None,
                    "performance_fee": None,
                    "notes": [],
                },
            }
        ],
    }

    merged = apply_llm_fallback(payload, "Sample factsheet text for live fallback probe.", cfg, pdf_bytes=b"%PDF-1.7 fake")
    print("chain_probe_fund_count", len(merged.get("funds", [])))
    print("chain_probe_payload", json.dumps(merged, ensure_ascii=True)[:280])


if __name__ == "__main__":
    main()
