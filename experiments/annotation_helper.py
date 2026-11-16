"""
MARC: Human Gold Standard Annotation Helper
Command-line helper to render parsed traces turn-by-turn for human gold annotation.

Author: Viruna
Project: MARC (Multi-Agent Realignment and Correction)
"""

import json
import os
import sys
from typing import Optional

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.parser.trace_parser import TraceParser


def render_trace(trace_record: dict, parser: TraceParser):
    """Render a trace in clear, readable turn-by-turn format for annotation."""
    text = trace_record.get("full_trajectory_text", "")
    mas = trace_record.get("mas_name", "")
    trace_id = trace_record.get("trace_id", "Unknown")
    target_mode = trace_record.get("stratify_group") or trace_record.get("sampled_for", "Unknown")

    res = parser.parse(text, mas)

    print("\n" + "="*80)
    print(f"  TRACE ID: {trace_id}  |  FRAMEWORK: {mas}  |  TARGET MODE: {target_mode}")
    print(f"  TOTAL EXTRACTED TURNS: {res.num_turns}  |  PARSE METHOD: {res.parse_method}")
    print("="*80)
    print(f"\n[INITIAL TASK SPECIFICATION (s_0)]:\n{res.goal_s0}\n")
    print("-" * 80)
    print("INTER-AGENT MESSAGE TURNS:")
    print("-" * 80)

    for turn in res.turns:
        role_marker = " [GOAL]" if turn.is_goal else ""
        print(f"\n--- Turn {turn.turn_id}: [{turn.speaker}]{role_marker} ---")
        print(turn.content)

    print("\n" + "="*80)
    print("ANNOTATION CHECKLIST FOR REVIEW SHEET (marc_gold_standard_review.csv):")
    print(f"1. human_verified_label : Does {target_mode} exist? (Yes / No)")
    print("2. human_onset_turn_t   : Turn index t where failure first occurs")
    print("3. human_notes          : Brief explanation of the failure mechanism")
    print("="*80 + "\n")


def main():
    gold_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'marc_gold_standard.jsonl'))
    if not os.path.exists(gold_path):
        print(f"Gold standard dataset not found at {gold_path}")
        return

    parser = TraceParser()
    records = []
    with open(gold_path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))

    print(f"Loaded {len(records)} gold standard traces.")

    if len(sys.argv) > 1:
        target_id = int(sys.argv[1])
        match = next((r for r in records if r["trace_id"] == target_id), None)
        if match:
            render_trace(match, parser)
        else:
            print(f"Trace ID {target_id} not found in gold standard subset.")
        return

    # Interactive browse
    print("Enter trace index (0 to 63) or trace_id to inspect, or 'q' to quit:")
    while True:
        try:
            cmd = input("MARC-Gold> ").strip()
            if cmd.lower() in ['q', 'exit', 'quit']:
                break
            idx = int(cmd)
            if 0 <= idx < len(records):
                render_trace(records[idx], parser)
            else:
                match = next((r for r in records if r["trace_id"] == idx), None)
                if match:
                    render_trace(match, parser)
                else:
                    print(f"Index out of range (0..{len(records)-1}) and trace_id not found.")
        except (ValueError, EOFError, KeyboardInterrupt):
            break


if __name__ == "__main__":
    main()
