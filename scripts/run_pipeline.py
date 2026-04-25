from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kid_pipeline.pipeline import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract key fields from fund KID PDFs and generate Q&A outputs.")
    parser.add_argument("--input-dir", default="sample_files", help="Folder containing PDF files")
    parser.add_argument("--output-dir", default="outputs", help="Folder for JSON artifacts")
    parser.add_argument(
        "--llm-fallback",
        choices=["auto", "on", "off"],
        default="auto",
        help="Use LLM fallback via OpenAI-compatible API (auto uses env config detection)",
    )
    parser.add_argument(
        "--include-comparison-funds",
        action="store_true",
        help="Include comparison-only classes/funds in outputs (default is main funds only)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = run_pipeline(
        args.input_dir,
        args.output_dir,
        llm_fallback_mode=args.llm_fallback,
        include_comparison_funds=args.include_comparison_funds,
    )

    print("Pipeline complete.")
    for name, path in outputs.items():
        print(f"- {name}: {path}")


if __name__ == "__main__":
    main()
