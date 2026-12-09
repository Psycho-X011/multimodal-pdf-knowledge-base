#!/usr/bin/env python3
"""Run the Task10 local Ollama/PDF benchmark; never downloads models."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

# Allow `python tools/benchmark_models_v22.py` from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ollama
from llm.model_benchmark import discover_candidates, run_benchmark

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", help="installed Ollama tags to test; defaults to suitable local candidates")
    parser.add_argument("--pdf", help="local PDF path")
    parser.add_argument("--output", help="write JSON report to this local path")
    parser.add_argument("--list-only", action="store_true", help="inspect local tags/capabilities without chatting")
    args = parser.parse_args()
    client = ollama.Client()
    inventory = discover_candidates(client)
    if args.list_only:
        print(json.dumps(inventory, ensure_ascii=False, indent=2))
        return 0
    models = args.models or sorted(set(inventory["analysis_candidates"] + inventory["qa_candidates"]))
    if not models:
        print(json.dumps({"error": "No installed, technically available Ollama models found", "inventory": inventory}, indent=2))
        return 2
    print(json.dumps(run_benchmark(models, args.output, pdf_path=args.pdf, client=client), ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
