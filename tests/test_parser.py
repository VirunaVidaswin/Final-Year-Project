"""
Unit and regression test for Universal Trace Parser.
Verifies that all 1,125 traces in the dataset are parsed cleanly with:
- Non-empty initial goal s_0
- At least 2 turns per trace
- 0 exceptions across all 7 frameworks
"""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.parser.trace_parser import TraceParser, ParseResult, Turn


class TestUniversalTraceParser(unittest.TestCase):
    def setUp(self):
        self.parser = TraceParser()
        self.dataset_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'marc_thesis_dataset.jsonl'))

    def test_mock_ag2_trace(self):
        mock_ag2 = (
            "{'content': ['Problem:\\nSolve 15 + 25'], 'role': 'user', 'name': 'Admin'} "
            "{'content': '40', 'role': 'assistant', 'name': 'MathBot'}"
        )
        res = self.parser.parse(mock_ag2, "AG2")
        self.assertEqual(res.parse_method, "ag2_dict")
        self.assertIn("Solve 15 + 25", res.goal_s0)
        self.assertEqual(len(res.turns), 2)
        self.assertEqual(res.turns[0].speaker, "Admin")
        self.assertEqual(res.turns[1].speaker, "MathBot")

    def test_mock_chatdev_trace(self):
        mock_chatdev = (
            "| **task_prompt** | Develop a pong game in python. |\n"
            "[2025-01-01 10:00:00 INFO] Programmer: **Programmer<->CTO on : Coding, turn 0**\n"
            "Here is the game loop.\n"
            "[2025-01-01 10:05:00 INFO] Code Reviewer: **Code Reviewer<->Programmer on : Review, turn 0**\n"
            "LGTM."
        )
        res = self.parser.parse(mock_chatdev, "ChatDev")
        self.assertEqual(res.parse_method, "chatdev_regex")
        self.assertEqual(res.goal_s0, "Develop a pong game in python.")
        self.assertEqual(len(res.turns), 2)

    def test_dataset_coverage(self):
        if not os.path.exists(self.dataset_path):
            self.skipTest(f"Dataset file not found at {self.dataset_path}")

        count = 0
        with open(self.dataset_path, 'r', encoding='utf-8') as f:
            for line in f:
                count += 1
                rec = json.loads(line)
                res = self.parser.parse(rec['full_trajectory_text'], rec.get('mas_name', ''))
                self.assertTrue(len(res.goal_s0.strip()) > 0, f"Empty goal on trace {rec.get('trace_id')}")
                self.assertGreaterEqual(res.num_turns, 2, f"Under 2 turns on trace {rec.get('trace_id')}")

        self.assertEqual(count, 1125, f"Expected 1,125 traces, got {count}")


if __name__ == "__main__":
    unittest.main()

