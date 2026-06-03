from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .graph import run_agent

def main() -> None:
    parser = argparse.ArgumentParser(description="Draft a clinically safe discharge summary from source-note PDFs.")
    parser.add_argument("pdfs", nargs="+", help="Path(s) to patient source-note PDFs.")
    parser.add_argument("--out", default="discharge_summary_draft.md", help="Markdown output path.")
    parser.add_argument("--trace", default="agent_trace.json", help="JSON trace output path.")
    parser.add_argument("--max-steps", type=int, default=12, help="Hard LangGraph step cap.")
    parser.add_argument("--model", default="llama-3.3-70b-versatile", help="Groq model name.")
    parser.add_argument("--verbose", action="store_true", help="Print progress while reading/OCRing PDFs.")
    args = parser.parse_args()

    if args.verbose:
        os.environ["AGENT_VERBOSE"] = "1"

    pdf_paths = _coalesce_pdf_args(args.pdfs)
    state = run_agent(pdf_paths, max_steps=args.max_steps, llm_model=args.model)

    out_path = Path(args.out).resolve()
    trace_path = Path(args.trace).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(state.get("draft_markdown", ""), encoding="utf-8")
    trace_path.write_text(json.dumps(state.get("trace", []), indent=2, ensure_ascii=True, default=str), encoding="utf-8")

    print(f"Draft written: {out_path}")
    print(f"Trace written: {trace_path}")
    if state.get("tool_errors"):
        print("Tool errors / warnings:")
        for error in state["tool_errors"]:
            print(f"- {error}")

def _coalesce_pdf_args(tokens: list[str]) -> list[str]:
    """Recover common unquoted Windows paths like data\\patients\\patient 2 (1).pdf."""
    paths: list[str] = []
    buffer: list[str] = []
    for token in tokens:
        buffer.append(token)
        candidate = " ".join(buffer)
        if candidate.lower().endswith(".pdf") and Path(candidate).exists():
            paths.append(candidate)
            buffer = []
    if buffer:
        candidate = " ".join(buffer)
        if candidate.lower().endswith(".pdf"):
            paths.append(candidate)
        else:
            paths.extend(buffer)
    return paths

if __name__ == "__main__":
    main()