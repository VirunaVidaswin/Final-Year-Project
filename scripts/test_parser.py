"""
MARC Test Script: Universal Trace Parser
Parses ALL 1,125 traces from the real dataset and prints a summary.

Usage:
  cd Final-Year-Project
  conda activate ml
  python scripts/test_parser.py
"""

import json
import os
import sys
from collections import Counter

# Add project root to path so 'from src...' imports work
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.parser.trace_parser import TraceParser

DATASET = os.path.join(os.path.dirname(__file__), '..', 'data', 'marc_thesis_dataset.jsonl')


def main():
    parser = TraceParser()
    methods = Counter()
    frameworks = Counter()
    total = 0
    failed = 0
    fail_ids = []

    print("=" * 60)
    print("  MARC Universal Trace Parser — Full Dataset Test")
    print("=" * 60)
    print(f"Dataset: {os.path.abspath(DATASET)}\n")

    with open(DATASET, 'r', encoding='utf-8') as f:
        for line in f:
            total += 1
            rec = json.loads(line)
            fw = rec.get('mas_name', '')
            res = parser.parse(rec['full_trajectory_text'], framework=fw)

            methods[res.parse_method] += 1
            frameworks[fw] += 1

            if res.num_turns < 2 or not res.goal_s0.strip():
                failed += 1
                fail_ids.append(rec.get('trace_id', total))

            # Print progress every 100 traces
            if total % 100 == 0:
                print(f"  ... parsed {total} traces so far")

    print(f"\n{'=' * 60}")
    print(f"  RESULTS: {total} traces processed")
    print(f"{'=' * 60}")
    print(f"  Successful : {total - failed} ({(total - failed) / total * 100:.1f}%)")
    print(f"  Failed     : {failed}")

    if fail_ids:
        print(f"  Failed IDs : {fail_ids[:10]}{'...' if len(fail_ids) > 10 else ''}")

    print(f"\n--- Parser Method Breakdown ---")
    for method, count in methods.most_common():
        print(f"  {method:<25}: {count:>5} traces")

    print(f"\n--- Framework Breakdown ---")
    for fw, count in frameworks.most_common():
        print(f"  {fw:<25}: {count:>5} traces")

    # Show a sample parsed trace
    print(f"\n--- Sample Parsed Trace (first one) ---")
    with open(DATASET, 'r', encoding='utf-8') as f:
        first = json.loads(f.readline())
    res = parser.parse(first['full_trajectory_text'], framework=first.get('mas_name', ''))
    print(f"  Trace ID   : {first.get('trace_id')}")
    print(f"  Framework  : {first.get('mas_name')}")
    print(f"  Parse Method: {res.parse_method}")
    print(f"  Goal s_0   : {res.goal_s0[:150]}...")
    print(f"  Total Turns: {res.num_turns}")
    print(f"  First 3 turns:")
    for t in res.turns[:3]:
        snippet = t.content[:80].replace('\n', ' ')
        print(f"    [Turn {t.turn_id}] {t.speaker[:20]}: {snippet}...")

    print(f"\n{'=' * 60}")
    print("  Parser test complete.")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    main()

