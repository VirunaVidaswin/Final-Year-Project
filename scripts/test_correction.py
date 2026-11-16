"""
MARC Test Script: Correction Prompt Engine
Tests that each failure mode produces the right correction template.

Usage:
  cd Final-Year-Project
  conda activate ml
  python scripts/test_correction.py
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.correction.correction_engine import CorrectionEngine


def main():
    print("=" * 60)
    print("  MARC Correction Prompt Engine Test")
    print("=" * 60)

    engine = CorrectionEngine()

    test_cases = [
        ("FM-2.3", "Build a web scraper for news articles", "sigma=0.18, threshold=0.40, consecutive_drops=2/2"),
        ("FM-2.4", "Process order #98234 for AcmeCorp at $450", "coverage=0.15 (1/7 entities preserved), missing=['98234','acmecorp','$450']"),
        ("FM-2.6", "Implement binary search with O(log n)", "Stated binary search but emitted linear_search() call"),
        ("UNKNOWN", "Some task", "Unexpected failure mode"),
    ]

    for mode, goal, details in test_cases:
        turn = {"turn_id": 1, "speaker": "TestAgent", "content": "dummy"}
        prompt = engine.generate_prompt(
            failure_mode=mode,
            turn=turn,
            goal_s0=goal,
            detection_details=details
        )
        print(f"\n  --- {mode} ---")
        print(f"  Goal: {goal}")
        print(f"  Generated prompt:")
        for line in prompt.split('\n'):
            print(f"    {line}")

    print(f"\n{'=' * 60}")
    print("  Correction engine test complete.")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    main()

