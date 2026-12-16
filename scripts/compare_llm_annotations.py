"""
MARC: Compare Two LLM Annotation CSVs
Compares onset_turn agreement between two LLM annotation runs (e.g. Gemini 3.5 Flash-Lite
vs Gemini 3.8 Flash or GPT Astra), reporting exact match, +/-1 and +/-2 turn agreement,
and listing disagreements for human review.

Usage:
    python scripts/compare_llm_annotations.py gemini_hydrogen_annotations.csv second_model_annotations.csv
"""

import argparse
from pathlib import Path
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two LLM onset annotation CSVs")
    parser.add_argument("csv_a", help="First annotation CSV")
    parser.add_argument("csv_b", help="Second annotation CSV")
    parser.add_argument("--out", default="results/llm_comparison.csv", help="Output diff CSV path")
    args = parser.parse_args()

    df_a = pd.read_csv(args.csv_a, encoding="utf-8")
    df_b = pd.read_csv(args.csv_b, encoding="utf-8")

    join_cols = ["trace_id", "mas_name"] if ("mas_name" in df_a.columns and "mas_name" in df_b.columns) else ["trace_id"]
    merged = df_a.merge(df_b, on=join_cols, suffixes=("_a", "_b"))

    valid = merged[
        (~merged["annotation_failed_a"].fillna(True))
        & (~merged["annotation_failed_b"].fillna(True))
        & merged["llm_onset_turn_a"].notna()
        & merged["llm_onset_turn_b"].notna()
    ].copy()

    valid["turn_diff"] = (valid["llm_onset_turn_a"] - valid["llm_onset_turn_b"]).abs()
    n = len(valid)
    exact = int((valid["turn_diff"] == 0).sum())
    within_1 = int((valid["turn_diff"] <= 1).sum())
    within_2 = int((valid["turn_diff"] <= 2).sum())

    print(f"Compared {n} valid paired traces:")
    print(f"  Exact match (diff = 0)  : {exact}/{n} ({exact / max(n, 1) * 100:.1f}%)")
    print(f"  Within +/-1 turn        : {within_1}/{n} ({within_1 / max(n, 1) * 100:.1f}%)")
    print(f"  Within +/-2 turns       : {within_2}/{n} ({within_2 / max(n, 1) * 100:.1f}%)")

    disagreements = valid[valid["turn_diff"] > 2].sort_values("turn_diff", ascending=False)
    print(f"\nDisagreements (|diff| > 2): {len(disagreements)}")
    if not disagreements.empty:
        show_cols = [c for c in ["trace_id", "mas_name", "failure_mode_a", "llm_onset_turn_a", "llm_onset_turn_b", "turn_diff"] if c in disagreements.columns]
        print(disagreements[show_cols].to_string(index=False))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    keep_cols = [
        c
        for c in [
            "trace_id",
            "mas_name",
            "failure_mode_a",
            "llm_onset_turn_a",
            "llm_confidence_a",
            "llm_reason_a",
            "llm_onset_turn_b",
            "llm_confidence_b",
            "llm_reason_b",
            "turn_diff",
        ]
        if c in valid.columns
    ]
    valid[keep_cols].sort_values("turn_diff", ascending=False).to_csv(out_path, index=False, encoding="utf-8")
    print(f"\nSaved full comparison to {out_path}")


if __name__ == "__main__":
    main()
