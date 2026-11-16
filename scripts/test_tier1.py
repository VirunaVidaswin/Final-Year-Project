"""
MARC Test Script: Tier 1 Embedding Detector (FM-2.3 Task Derailment)
Tests cosine similarity drift detection on both synthetic and real data.

Usage:
  cd Final-Year-Project
  conda activate ml
  python scripts/test_tier1.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.parser.trace_parser import TraceParser
from src.detectors.tier1_embedding import Tier1EmbeddingDetector

DATASET = os.path.join(os.path.dirname(__file__), '..', 'data', 'marc_thesis_dataset.jsonl')


def test_synthetic():
    """Test with hand-crafted on-topic and off-topic messages."""
    print("=" * 60)
    print("  PART 1: Synthetic Drift Test")
    print("=" * 60)

    detector = Tier1EmbeddingDetector(theta_2_3=0.40, consecutive_limit=2)
    goal = "Write a Python script to parse sales CSV files and calculate mean revenue."
    detector.set_goal(goal)
    print(f"  Goal: {goal}\n")

    test_turns = [
        (1, "I am writing pandas code to read the sales CSV and compute mean."),
        (2, "Let us chat about the weather and video games instead."),
        (3, "The graphics on that new console are incredible."),
        (4, "Now back to computing the mean revenue from the CSV data."),
    ]

    for tid, content in test_turns:
        res = detector.detect({"turn_id": tid, "content": content}, goal)
        status = "FLAGGED FM-2.3" if res.flagged else "PASS"
        print(f"  Turn {tid}: [{status:^16}] | {res.details}")
        print(f"           Content: {content[:60]}")
        print()


def test_real_data(num_traces=5):
    """Test on the first N real traces from the dataset."""
    print("=" * 60)
    print(f"  PART 2: Real Dataset Test (first {num_traces} traces)")
    print("=" * 60)

    if not os.path.exists(DATASET):
        print(f"  Dataset not found: {DATASET}")
        return

    parser = TraceParser()
    detector = Tier1EmbeddingDetector(theta_2_3=0.40, consecutive_limit=2)

    with open(DATASET, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= num_traces:
                break

            rec = json.loads(line)
            parsed = parser.parse(rec['full_trajectory_text'], framework=rec.get('mas_name', ''))
            detector.set_goal(parsed.goal_s0)

            trace_id = rec.get('trace_id', i)
            fw = rec.get('mas_name', 'unknown')
            print(f"\n  --- Trace #{trace_id} ({fw}) | {parsed.num_turns} turns ---")
            print(f"  Goal: {parsed.goal_s0[:100]}...")

            flags_found = 0
            for turn in parsed.turns[1:min(8, len(parsed.turns))]:  # skip goal turn, show up to 7
                res = detector.detect(turn, parsed.goal_s0)
                status = "FLAGGED" if res.flagged else "pass"
                if res.flagged:
                    flags_found += 1
                print(f"    Turn {turn.turn_id:>2} [{turn.speaker[:15]:<15}]: {status:>7} | {res.details}")

            print(f"  Flags in this trace: {flags_found}")

    print(f"\n{'=' * 60}")
    print("  Tier 1 test complete.")
    print(f"{'=' * 60}")


def main():
    test_synthetic()
    print()
    test_real_data(num_traces=5)


if __name__ == '__main__':
    main()

