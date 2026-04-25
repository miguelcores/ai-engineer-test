# AI Engineer Test Solution: KID PDF Pipeline

This repository contains a reproducible KID/factsheet pipeline that now supports:

1. multi-fund or multi-share-class extraction within a single PDF
2. detailed fee/cost breakdown extraction (not only a single percentage)
3. exact risk-point parsing when the indicator is visually highlighted on the 1-7 scale
4. primary-vs-comparison class distinction for class-comparison factsheets
5. optional SBERT semantic matching layered on top of keyword extraction for robustness on unseen layouts
6. optional LLM fallback for harder layouts and unseen KID templates

### Notes

- The pipeline is deterministic-first for reproducibility and auditability.
- Semantic matching is necessary for versatility, but can be toggled off when not needed or to reduce complexity.
- LLM fallback is additive: it fills or refines missing/weak fields instead of replacing solid deterministic values.


## What Is Implemented

For each PDF in `sample_files/`, the pipeline extracts the main covered fund entries by default (comparison-only classes are excluded), with:

- class/fund identifier
- ISIN
- fund name
- investment strategy
- holding period
- risk indicator
- detailed costs

Each extracted fund entry also includes:

- `is_primary` (true for the class/fund that the document is primarily about)
- `relevance` (`covered` or `comparison`)

For example, in `239038469.pdf`, `I CNH` is selected as primary. By default the output includes only `I CNH`; comparison classes can be included with an explicit CLI flag.

The costs structure includes:

- `initial_charge`
- `max_entry_charge`
- `exit_charge`
- `ongoing_charge`
- `performance_fee`
- explanatory notes

Then it generates answers for each fund entry:

- What is the ISIN?
- What does the fund invest in?
- What is the holding period?
- What are the fees?

## Approach

### Deterministic extraction

- `pdfplumber` as primary text extractor (better table fidelity)
- `pypdf` as secondary fallback
- table-aware and section-aware parsers:
  - class-to-ISIN rows from `Class ISIN ...`
  - fee rows from `Fees & Charges`
  - OCF/NURS-KII dual-class parsing for layouts like `238595764.pdf`
- strategy/holding period extraction from objective/strategy sections
- risk parsing from:
  - explicit text (NURS-KII/SRI/SRRI)
  - visual indicator fallback: detect highlighted digit on the 1-7 strip from PDF character color metadata

### Semantic Matching Configuration

SBERT matching is used as a secondary signal when keyword/regex extraction is weak.

```bash
# optional; default is enabled
set KID_SEMANTIC_ENABLED=1

# optional; default model and threshold
set KID_SEMANTIC_MODEL=sentence-transformers/all-MiniLM-L6-v2
set KID_SEMANTIC_THRESHOLD=0.35
```

Run with mode:

- `auto`: use fallback only when env config exists
- `on`: force fallback usage
- `off`: deterministic only

### LLM fallback

When configured, the pipeline calls an OpenAI-compatible chat completion API to refine missing/weak fields and merge results safely with deterministic output.

Fallback is now provider-chained in this order:

1. NVIDIA endpoint/model (primary)
2. OpenRouter free model endpoint (secondary)

For each provider, the pipeline first attempts a raw PDF request and only falls back to text-only prompts if the raw PDF request fails.

#### LLM Fallback Configuration

Set environment variables:

```bash
# provider 1 (primary): NVIDIA
set KID_LLM_NVIDIA_API_KEY=your_nvidia_key
set KID_LLM_NVIDIA_MODEL=nvidia/nemotron-retriever-qa
set KID_LLM_NVIDIA_API_BASE=https://integrate.api.nvidia.com/v1

# provider 2 (secondary): OpenRouter free model
set KID_LLM_OPENROUTER_API_KEY=your_openrouter_key
set KID_LLM_OPENROUTER_MODEL=openrouter/free
set KID_LLM_OPENROUTER_API_BASE=https://openrouter.ai/api/v1

# optional
set KID_LLM_TIMEOUT_SECONDS=45
set KID_LLM_RAW_PDF_FIRST=1

# monitoring/logging (optional)
set KID_LLM_LOG_LEVEL=INFO
set KID_LLM_MONITOR_LOG_FILE=outputs/llm_monitor.jsonl
```

## Project Structure

```text
.
├─ sample_files/                # input PDFs
├─ outputs/                     # generated artifacts
├─ scripts/
|  ├─ live_provider_probe.py    # live end-to-end probe for LLM providers and fallback chain
│  └─ run_pipeline.py           # CLI entrypoint
├─ src/
│  └─ kid_pipeline/
│     ├─ extractor.py           # deterministic extraction + multi-fund logic
│     ├─ llm_fallback.py        # optional LLM refinement + merge
│     ├─ qa.py                  # Q&A generation
│     ├─ pipeline.py            # orchestration + evaluation
│     ├─ semantic_matcher.py    # optional SBERT matching utilities
│     └─ __init__.py
├─ tests/
|  ├─ test_llm_semantic.py      # unit tests for LLM fallback config, fallback chaining, and semantic matcher toggling
│  └─ test_pipeline.py          # automated tests
├─ requirements.txt
└─ README.md
```

## Setup

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python scripts/run_pipeline.py --input-dir sample_files --output-dir outputs --llm-fallback auto
```

Include comparison-only entries when needed:

```bash
python scripts/run_pipeline.py --input-dir sample_files --output-dir outputs --llm-fallback auto --include-comparison-funds
```

This creates:

- `outputs/extracted.json`
- `outputs/answers.json`
- `outputs/evaluation.json`

## Run Tests

```bash
python -m unittest discover -s tests -v
```

## Output Format

`extracted.json` (list of documents, each with main covered funds/classes by default):

```json
{
  "source_file": "239038469.pdf",
  "document_fund_name": "AB China A Shares Equity Portfolio",
  "funds": [
    {
      "class_name": "I CNH",
      "fund_name": "AB China A Shares Equity Portfolio",
      "isin": "LU1238072786",
      "investment_strategy": "Seeks long-term capital appreciation by: ...",
      "holding_period": "5 years (recommended)",
      "risk_indicator": "SRI 4/7",
      "costs": {
        "initial_charge": null,
        "max_entry_charge": "1.50%",
        "exit_charge": "none",
        "ongoing_charge": "1.19%",
        "performance_fee": "none",
        "notes": ["..."]
      }
    }
  ]
}
```

`answers.json` (answers per fund entry):

```json
{
  "source_file": "238595764.pdf",
  "document_fund_name": "YFS Knox Total Return Fund",
  "primary_share_class": null,
  "fund_answers": [
    {
      "class_name": "Founder Net Income Shares",
      "fund_name": "YFS Knox Total Return Fund",
      "isin": "GB00BYZZBM62",
      "risk_indicator": "NURS-KII 5/7",
      "is_primary": true,
      "relevance": "covered",
      "answers": {
        "What is the ISIN?": "GB00BYZZBM62",
        "What does the fund invest in?": "...",
        "What is the holding period?": "at least 5 years",
        "What are the fees?": "Initial charge: NIL; Ongoing charge: 1.90%"
      }
    }
  ]
}
```
