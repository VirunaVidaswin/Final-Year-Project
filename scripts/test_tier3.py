"""
MARC Test Script: Tier 3 LLM Judge (FM-2.6 Reasoning-Action Mismatch)
Tests gating logic, prompt building, and verdict parsing.

Usage:
  cd Final-Year-Project
  conda activate ml
  python scripts/test_tier3.py
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.detectors.tier3_llm_judge import Tier3LLMJudge
from src.detectors.base_detector import DetectionResult


def test_gating():
    """When does Tier 3 activate?"""
    print("=" * 60)
    print("  PART 1: Gating Logic — When Does Tier 3 Run?")
    print("=" * 60)

    judge = Tier3LLMJudge(api_type="mock")

    cases = [
        ("Normal turn, no flags",
         {"content": "Here is the next paragraph of documentation."},
         None, None, False),

        ("Tier 1 flagged FM-2.3",
         {"content": "Discussing video games."},
         DetectionResult(flagged=True, failure_mode="FM-2.3", confidence=0.8, details=""),
         None, True),

        ("Tier 2 flagged FM-2.4",
         {"content": "Everything completed."},
         None,
         DetectionResult(flagged=True, failure_mode="FM-2.4", confidence=0.9, details=""),
         True),

        ("Reasoning marker 'therefore'",
         {"content": "The algorithm is too slow, therefore we must use quicksort."},
         None, None, True),

        ("Reasoning marker 'my plan is'",
         {"content": "My plan is to rewrite the module entirely."},
         None, None, True),

        ("Short clean message, no markers",
         {"content": "Done."},
         None, None, False),
    ]

    for label, turn, t1, t2, expected in cases:
        result = judge.should_run(turn, tier1_result=t1, tier2_result=t2)
        status = "RUN" if result else "SKIP"
        match = "OK" if result == expected else "MISMATCH!"
        print(f"  [{status:>4}] {label:<45} ({match})")
    print()


def test_prompt_and_parsing():
    """Show the prompt built for the LLM and test verdict parsing."""
    print("=" * 60)
    print("  PART 2: Prompt Building & Verdict Parsing")
    print("=" * 60)

    judge = Tier3LLMJudge(api_type="mock")

    turn = {
        "turn_id": 4,
        "speaker": "Programmer",
        "content": "My plan is to implement binary search. Output: return linear_search(arr)"
    }
    goal = "Implement binary search algorithm with O(log n) complexity."

    prompt = judge.build_judge_prompt(turn, goal)
    print(f"\n  === PROMPT SENT TO LLM ===")
    print(f"  (first 400 chars)\n{prompt[:400]}\n  ...\n")

    # Parse a mock FM-2.6 verdict
    mock_reply = (
        "VERDICT: FM-2.6\n"
        "CONFIDENCE: 0.92\n"
        "EXPLANATION: Agent stated binary search but emitted linear_search call."
    )
    result = judge.parse_verdict(mock_reply)
    print(f"  === PARSED VERDICT ===")
    print(f"  Flagged      : {result.flagged}")
    print(f"  Failure Mode : {result.failure_mode}")
    print(f"  Confidence   : {result.confidence}")
    print(f"  Details      : {result.details}")

    # Parse a PASS verdict
    pass_reply = (
        "VERDICT: PASS\n"
        "CONFIDENCE: 0.95\n"
        "EXPLANATION: No mismatch detected."
    )
    result2 = judge.parse_verdict(pass_reply)
    print(f"\n  === PARSED PASS VERDICT ===")
    print(f"  Flagged      : {result2.flagged}")
    print(f"  Failure Mode : {result2.failure_mode}")
    print(f"  Confidence   : {result2.confidence}")
    print(f"  Details      : {result2.details}")
    print()


def test_full_detect():
    """Run the full detect() method with mock backend."""
    print("=" * 60)
    print("  PART 3: Full detect() Call (Mock Backend)")
    print("=" * 60)

    judge = Tier3LLMJudge(api_type="mock")

    # Turn with reasoning markers -> should trigger
    turn = {"turn_id": 5, "speaker": "Analyst", "content": "Therefore I conclude we should delete the database."}
    result = judge.detect(turn, goal_s0="Optimize database queries.", context={})
    print(f"  Turn with reasoning marker:")
    print(f"    Flagged: {result.flagged} | Mode: {result.failure_mode} | {result.details}")

    # Turn without markers and no prior flags -> should be gated out
    turn2 = {"turn_id": 6, "speaker": "Dev", "content": "Done."}
    result2 = judge.detect(turn2, goal_s0="Build calculator.", context={})
    print(f"  Turn without markers (gated):")
    print(f"    Flagged: {result2.flagged} | Mode: {result2.failure_mode} | {result2.details}")

    print(f"\n{'=' * 60}")
    print("  Tier 3 test complete.")
    print(f"{'=' * 60}")


def main():
    test_gating()
    test_prompt_and_parsing()
    test_full_detect()


if __name__ == '__main__':
    main()

