"""
MARC Test Script: Tier 2 Entity Detector (FM-2.4 Information Withholding)
Tests entity extraction and coverage ratio on both synthetic and real data.

Usage:
  cd Final-Year-Project
  conda activate ml
  python scripts/test_tier2.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.parser.trace_parser import TraceParser
from src.detectors.tier2_entity import Tier2EntityDetector

DATASET = os.path.join(os.path.dirname(__file__), '..', 'data', 'marc_thesis_dataset.jsonl')


def test_entity_extraction():
    """Show what kinds of entities the regex extractor picks up."""
    print("=" * 60)
    print("  PART 1: Entity Extraction Demo")
    print("=" * 60)

    detector = Tier2EntityDetector(theta_2_4=0.50)

    sample = (
        "In main.py, customer user_id_9481 bought 25 units at price $19.99 "
        "with discount 15%. Config saved in settings.json. "
        "Contact 'Chief Technology Officer' for API key."
    )
    print(f"  Input text: {sample}\n")

    entities = detector.extract_entities(sample)
    print(f"  Extracted {len(entities)} entities:")
    for e in sorted(entities):
        print(f"    - {e}")
    print()


def test_synthetic_withholding():
    """Show healthy vs withholding messages."""
    print("=" * 60)
    print("  PART 2: Synthetic Withholding Test")
    print("=" * 60)

    detector = Tier2EntityDetector(theta_2_4=0.50)
    prev_content = "Please process user_id_8819 with 40 units at discount 0.15 for file order_manifest.csv"
    context = {"previous_turn_content": prev_content}

    print(f"  Previous turn: {prev_content}\n")

    # Good message: retains entities
    msg_good = {"turn_id": 2, "content": "Processed user_id_8819 for file order_manifest.csv with 40 units."}
    r_good = detector.detect(msg_good, goal_s0="", context=context)
    print(f"  [Healthy msg] Flagged: {r_good.flagged} | {r_good.details}")

    # Bad message: drops all entities
    msg_bad = {"turn_id": 3, "content": "Everything has been completed and finished successfully."}
    r_bad = detector.detect(msg_bad, goal_s0="", context=context)
    print(f"  [Withheld msg] Flagged: {r_bad.flagged} | {r_bad.details}")
    print()


def test_real_data(num_traces=5):
    """Test entity coverage on real parsed traces."""
    print("=" * 60)
    print(f"  PART 3: Real Dataset Test (first {num_traces} traces)")
    print("=" * 60)

    if not os.path.exists(DATASET):
        print(f"  Dataset not found: {DATASET}")
        return

    parser = TraceParser()
    detector = Tier2EntityDetector(theta_2_4=0.50)

    with open(DATASET, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= num_traces:
                break

            rec = json.loads(line)
            parsed = parser.parse(rec['full_trajectory_text'], framework=rec.get('mas_name', ''))

            trace_id = rec.get('trace_id', i)
            fw = rec.get('mas_name', 'unknown')
            print(f"\n  --- Trace #{trace_id} ({fw}) | {parsed.num_turns} turns ---")

            flags_found = 0
            turns = parsed.turns
            for j, turn in enumerate(turns[1:min(8, len(turns))], start=1):
                prev = turns[j - 1].content if j > 0 else parsed.goal_s0
                ctx = {"previous_turn_content": prev}
                res = detector.detect(turn, parsed.goal_s0, context=ctx)
                status = "FLAGGED" if res.flagged else "pass"
                if res.flagged:
                    flags_found += 1
                print(f"    Turn {turn.turn_id:>2} [{turn.speaker[:15]:<15}]: {status:>7} | {res.details[:80]}")

            print(f"  Flags in this trace: {flags_found}")

    print(f"\n{'=' * 60}")
    print("  Tier 2 test complete.")
    print(f"{'=' * 60}")


def main():
    test_entity_extraction()
    test_synthetic_withholding()
    test_real_data(num_traces=5)


if __name__ == '__main__':
    main()

