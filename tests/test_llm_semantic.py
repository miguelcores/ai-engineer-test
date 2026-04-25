from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib import error

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kid_pipeline.llm_fallback import LLMFallbackConfig, LLMProviderConfig, apply_llm_fallback
from kid_pipeline.semantic_matcher import SemanticMatcher


class _FakeResponse:
    def __init__(self, payload: dict):
        self._payload = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class LLMFallbackChainTests(unittest.TestCase):
    def test_from_env_builds_ordered_provider_chain(self) -> None:
        with patch.dict(
            os.environ,
            {
                "KID_LLM_NVIDIA_API_KEY": "nvidia-key",
                "KID_LLM_NVIDIA_MODEL": "nvidia/nemotron-retriever-qa",
                "KID_LLM_NVIDIA_API_BASE": "https://integrate.api.nvidia.com/v1",
                "KID_LLM_OPENROUTER_API_KEY": "openrouter-key",
                "KID_LLM_OPENROUTER_MODEL": "openrouter/free",
                "KID_LLM_OPENROUTER_API_BASE": "https://openrouter.ai/api/v1",
            },
            clear=False,
        ):
            config = LLMFallbackConfig.from_env()

        self.assertTrue(config.is_configured())
        providers = config.configured_providers()
        self.assertEqual([provider.name for provider in providers], ["nvidia", "openrouter"])

    def test_chain_falls_back_to_second_provider(self) -> None:
        config = LLMFallbackConfig(
            providers=[
                LLMProviderConfig(
                    name="nvidia",
                    api_key="key1",
                    model="model1",
                    api_base="https://nvidia.example/v1",
                ),
                LLMProviderConfig(
                    name="openrouter",
                    api_key="key2",
                    model="model2",
                    api_base="https://openrouter.example/v1",
                ),
            ],
            timeout_seconds=15,
        )

        extracted_payload = {
            "source_file": "doc.pdf",
            "document_fund_name": "Fund A",
            "funds": [
                {
                    "class_name": "I CNH",
                    "fund_name": "Fund A",
                    "isin": "LU0000000001",
                    "investment_strategy": "Strategy",
                    "holding_period": None,
                    "risk_indicator": "SRI 4/7",
                    "costs": {
                        "initial_charge": None,
                        "max_entry_charge": "1.50%",
                        "exit_charge": "none",
                        "ongoing_charge": "1.19%",
                        "performance_fee": "none",
                        "notes": [],
                    },
                }
            ],
        }

        llm_json = {
            "document_fund_name": "Fund A",
            "primary_share_class": "I CNH",
            "funds": [
                {
                    "class_name": "I CNH",
                    "fund_name": "Fund A",
                    "isin": "LU0000000001",
                    "holding_period": "5 years (recommended)",
                    "risk_indicator": "SRI 4/7",
                    "is_primary": True,
                    "relevance": "covered",
                    "costs": {"notes": ["Cost note"]},
                }
            ],
        }

        called_urls: list[str] = []

        def _urlopen_side_effect(req, timeout=0):
            called_urls.append(req.full_url)
            if "nvidia.example" in req.full_url:
                raise error.URLError("provider unavailable")
            return _FakeResponse(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(llm_json),
                            }
                        }
                    ]
                }
            )

        with patch("kid_pipeline.llm_fallback.request.urlopen", side_effect=_urlopen_side_effect):
            merged = apply_llm_fallback(extracted_payload, "document text", config, pdf_bytes=b"%PDF-1.7 fake")

        self.assertEqual(len(called_urls), 3)
        self.assertIn("nvidia.example", called_urls[0])
        self.assertIn("nvidia.example", called_urls[1])
        self.assertIn("openrouter.example", called_urls[2])

        merged_fund = merged["funds"][0]
        self.assertEqual(merged_fund["holding_period"], "5 years (recommended)")
        self.assertEqual(merged_fund["relevance"], "covered")
        self.assertEqual(merged_fund["costs"]["notes"], ["Cost note"])

    def test_same_provider_falls_back_from_raw_pdf_to_text_prompt(self) -> None:
        config = LLMFallbackConfig(
            providers=[
                LLMProviderConfig(
                    name="openrouter",
                    api_key="key2",
                    model="model2",
                    api_base="https://openrouter.example/v1",
                ),
            ],
            timeout_seconds=15,
        )

        extracted_payload = {
            "source_file": "doc.pdf",
            "document_fund_name": "Fund A",
            "funds": [
                {
                    "class_name": "I CNH",
                    "fund_name": "Fund A",
                    "isin": "LU0000000001",
                    "investment_strategy": "",
                    "holding_period": "",
                    "risk_indicator": "",
                    "costs": {"notes": []},
                }
            ],
        }

        llm_json = {
            "document_fund_name": "Fund A",
            "funds": [
                {
                    "class_name": "I CNH",
                    "fund_name": "Fund A",
                    "isin": "LU0000000001",
                    "holding_period": "5 years (recommended)",
                    "risk_indicator": "SRI 4/7",
                    "costs": {"notes": []},
                }
            ],
        }

        seen_modes: list[str] = []

        def _urlopen_side_effect(req, timeout=0):
            payload = json.loads(req.data.decode("utf-8"))
            user_content = payload["messages"][1]["content"]

            if isinstance(user_content, list):
                seen_modes.append("raw")
                raise error.HTTPError(req.full_url, 400, "raw not supported", hdrs=None, fp=None)

            seen_modes.append("text")
            return _FakeResponse(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(llm_json),
                            }
                        }
                    ]
                }
            )

        with patch("kid_pipeline.llm_fallback.request.urlopen", side_effect=_urlopen_side_effect):
            merged = apply_llm_fallback(extracted_payload, "document text", config, pdf_bytes=b"%PDF-1.7 fake")

        self.assertEqual(seen_modes, ["raw", "text"])
        self.assertEqual(merged["funds"][0]["holding_period"], "5 years (recommended)")


class SemanticMatcherTests(unittest.TestCase):
    def test_disabled_via_env(self) -> None:
        with patch.dict(os.environ, {"KID_SEMANTIC_ENABLED": "0"}, clear=False):
            matcher = SemanticMatcher.from_env()

        self.assertFalse(matcher.enabled)
        self.assertEqual(matcher.query(["line a"], ["query a"]), [])


if __name__ == "__main__":
    unittest.main()
