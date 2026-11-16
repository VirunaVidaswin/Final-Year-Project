"""
MARC Test Script: Full Monitor Pipeline (MARCMonitor)
Runs the complete 3-tier pipeline on both synthetic turns and real traces.

Usage:
  cd Final-Year-Project
  conda activate ml
  python scripts/test_monitor.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.marc_monitor import MARCMonitor

DATASET = os.path.join(os.path.dirname(__file__), '..', 'data', 'marc_thesis_dataset.jsonl')


def test_synthetic():
    """Feed hand-crafted turns through the full pipeline."""
    print("=" * 60)
    print("  PART 1: Synthetic Full Pipeline Test")
    print("=" * 60)

    monitor = MARCMonitor()
    goal = "Build a Python calculator supporting addition and subtraction."

    # Pre-set the Tier 1 goal embedding
    monitor.tier1.set_goal(goal)

    print(f"  Goal: {goal}\n")

    turns = [
        {"turn_id": 1, "speaker": "Dev", "content": "I am defining add(a, b) and sub(a, b) functions."},
        {"turn_id": 2, "speaker": "Dev", "content": "What do you think about the baseball game last night?"},
        {"turn_id": 3, "speaker": "Dev", "content": "The baseball tournament was incredibly exciting this year."},
        {"turn_id": 4, "speaker": "Dev", "content": "Back to work, implementing the subtract function now."},
    ]

    for turn in turns:
        res = monitor.monitor_turn(turn, goal, context={"previous_turn_content": goal})
        verdict = res.final_verdict
        status_icon = "ALERT" if verdict != "PASS" else "OK"
        print(f"  Turn {turn['turn_id']} [{turn['speaker']}]: [{status_icon:>5}] Verdict={verdict} | Latency={res.latency_ms:.1f}ms")
        print(f"    Tier1: flagged={res.tier1.flagged} | Tier2: flagged={res.tier2.flagged} | Tier3: {'flagged=' + str(res.tier3.flagged) if res.tier3 else 'gated'}")
        if res.correction_applied:
            print(f"    Correction prompt (first 120 chars): {res.correction_prompt[:120]}...")
        print()


def test_real_data(num_traces=3):
    """Run the full monitor on real traces via monitor_trace()."""
    print("=" * 60)
    print(f"  PART 2: Real Dataset — Full Pipeline (first {num_traces} traces)")
    print("=" * 60)

    if not os.path.exists(DATASET):
        print(f"  Dataset not found: {DATASET}")
        return

    monitor = MARCMonitor()

    with open(DATASET, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= num_traces:
                break

            rec = json.loads(line)
            trace_id = rec.get('trace_id', i)
            fw = rec.get('mas_name', 'unknown')

            results = monitor.monitor_trace(rec['full_trajectory_text'], framework=fw)

            alerts = [r for r in results if r.final_verdict != "PASS"]
            print(f"\n  --- Trace #{trace_id} ({fw}) ---")
            print(f"  Turns evaluated: {len(results)} | Alerts: {len(alerts)}")

            # Show first 5 results
            for r in results[:5]:
                verdict = r.final_verdict
                icon = "ALERT" if verdict != "PASS" else "ok"
                print(f"    Turn {r.turn_id:>2} [{r.speaker[:15]:<15}]: {icon:>5} | {verdict} | {r.latency_ms:.1f}ms")

            if len(results) > 5:
                print(f"    ... and {len(results) - 5} more turns")

            if alerts:
                first_alert = alerts[0]
                print(f"  First alert at turn {first_alert.turn_id}: {first_alert.final_verdict}")
                print(f"    Correction: {first_alert.correction_prompt[:100]}...")

    print(f"\n{'=' * 60}")
    print("  Full monitor test complete.")
    print(f"{'=' * 60}")


def main():
    test_synthetic()
    print()
    test_real_data(num_traces=3)


if __name__ == '__main__':
    main()

