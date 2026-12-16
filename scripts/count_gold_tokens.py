"""
MARC: Gold Set Token Counter
Counts tokens for each of the 64 traces in `data/marc_gold_standard.jsonl`:
  1. Raw trajectory tokens (`full_trajectory_text`)
  2. Parsed formatted prompt tokens (`goal_s0` + `Turn N: [Speaker]: [Message]`)

Uses `tiktoken` (`cl100k_base`) if installed, otherwise falls back to a ~4 chars/token estimate.

Usage:
    conda activate ml
    python scripts/count_gold_tokens.py
"""

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.parser.trace_parser import TraceParser

JSONL_PATH = ROOT / "data" / "marc_gold_standard.jsonl"
OUT_CSV = ROOT / "results" / "gold_token_counts.csv"


def get_token_counter():
    """Return (count_fn, tokenizer_name)."""
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return lambda s: len(enc.encode(s, disallowed_special=())), "tiktoken:cl100k_base"
    except ImportError:
        return lambda s: max(1, len(s) // 4) if s else 0, "approx:chars/4"


def format_parsed_trace(goal: str, turns: list) -> str:
    """Format parsed turns the same way an LLM prompt expects."""
    lines = [f"TASK GOAL (s0):\n{goal}\n\nEXECUTION TRACE:"]
    for t in turns:
        lines.append(f"Turn {t.turn_id}: [{t.speaker}]: {t.content}")
    return "\n".join(lines)


def main() -> None:
    if not JSONL_PATH.exists():
        print(f"ERROR: {JSONL_PATH} not found.")
        sys.exit(1)

    count_tokens, tok_name = get_token_counter()
    parser = TraceParser()

    records = [
        json.loads(line)
        for line in JSONL_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    rows = []
    print(f"Tokenizer: {tok_name} | Traces: {len(records)}")
    print("-" * 92)
    print(f"{'Idx':>3}  {'ID':>4}  {'Framework':<11} {'Mode':<7} {'Turns':>5}  {'RawTokens':>10}  {'ParsedTokens':>12}  {'Chars':>8}")
    print("-" * 92)

    for idx, rec in enumerate(records):
        tid = rec["trace_id"]
        mas = rec.get("mas_name", "")
        mode = rec.get("stratify_group", "")
        raw_text = rec.get("full_trajectory_text", "")
        parsed = parser.parse(raw_text, mas)
        formatted = format_parsed_trace(parsed.goal_s0, parsed.turns)

        raw_tok = count_tokens(raw_text)
        parsed_tok = count_tokens(formatted)

        rows.append(
            {
                "idx": idx,
                "trace_id": tid,
                "mas_name": mas,
                "stratify_group": mode,
                "sampled_for": rec.get("sampled_for", ""),
                "num_turns": parsed.num_turns,
                "char_length": len(raw_text),
                "raw_tokens": raw_tok,
                "parsed_tokens": parsed_tok,
            }
        )
        print(
            f"{idx:>3}  {tid:>4}  {mas:<11} {mode:<7} {parsed.num_turns:>5}  {raw_tok:>10,}  {parsed_tok:>12,}  {len(raw_text):>8,}"
        )

    raw_list = [r["raw_tokens"] for r in rows]
    parsed_list = [r["parsed_tokens"] for r in rows]

    print("-" * 92)
    print("\nSummary (Parsed Prompt Tokens vs Raw Tokens):")
    for label, vals in [("Raw text", raw_list), ("Parsed prompt", parsed_list)]:
        s_vals = sorted(vals)
        p90 = s_vals[int(0.9 * (len(s_vals) - 1))]
        over_8k = sum(1 for v in vals if v > 8_000)
        over_32k = sum(1 for v in vals if v > 32_000)
        over_128k = sum(1 for v in vals if v > 128_000)
        print(
            f"  {label:<14}: min={min(vals):,} | median={int(statistics.median(vals)):,} | "
            f"mean={int(statistics.mean(vals)):,} | p90={p90:,} | max={max(vals):,} | "
            f"total={sum(vals):,}"
        )
        print(
            f"                  >8K: {over_8k}/64 | >32K: {over_32k}/64 | >128K: {over_128k}/64"
        )

    import pandas as pd

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8")
    print(f"\nSaved detailed CSV to: {OUT_CSV}")


if __name__ == "__main__":
    main()
