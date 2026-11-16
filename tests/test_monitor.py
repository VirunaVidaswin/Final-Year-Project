"""
Unit tests for MARC Detection Engine and Orchestrator.
Tests Tier 1, Tier 2, Tier 3, CorrectionEngine, and MARCMonitor.
"""

import unittest
import numpy as np
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.detectors.base_detector import DetectionResult
from src.detectors.tier1_embedding import Tier1EmbeddingDetector
from src.detectors.tier2_entity import Tier2EntityDetector
from src.detectors.tier3_llm_judge import Tier3LLMJudge
from src.correction.correction_engine import CorrectionEngine
from src.marc_monitor import MARCMonitor


class MockEmbedder:
    """Mock embedder providing deterministic vectors for unit testing."""
    def encode(self, text: str) -> np.ndarray:
        # Generate reproducible 8-dim embedding based on word frequencies
        vec = np.zeros(8, dtype=np.float32)
        text_lower = text.lower()
        if "math" in text_lower or "calculate" in text_lower or "scrabble" in text_lower:
            vec[0] = 1.0
            vec[1] = 0.5
        if "derailed" in text_lower or "banana" in text_lower or "random" in text_lower:
            vec[6] = 1.0
            vec[7] = 0.5
        norm = np.linalg.norm(vec)
        return vec / (norm + 1e-9)


class TestDetectionEngine(unittest.TestCase):
    def setUp(self):
        self.mock_embedder = MockEmbedder()

    def test_tier1_consecutive_drops(self):
        detector = Tier1EmbeddingDetector(
            theta_2_3=0.50,
            consecutive_limit=2,
            embedder=self.mock_embedder
        )
        detector.set_goal("Solve math problem and calculate scores")

        # Turn 1: Aligned message
        res1 = detector.detect({"content": "I will calculate the math equation"}, "Solve math problem")
        self.assertFalse(res1.flagged)

        # Turn 2: First derailed turn (consecutive=1, limit=2 -> should not flag yet)
        res2 = detector.detect({"content": "Let us talk about bananas and random fruits"}, "Solve math problem")
        self.assertFalse(res2.flagged)

        # Turn 3: Second consecutive derailed turn -> should flag FM-2.3!
        res3 = detector.detect({"content": "Still talking about random bananas"}, "Solve math problem")
        self.assertTrue(res3.flagged)
        self.assertEqual(res3.failure_mode, "FM-2.3")

    def test_tier2_entity_coverage(self):
        detector = Tier2EntityDetector(theta_2_4=0.60)
        goal = "Please process order #98234 for client 'AcmeCorp' totaling $450.00."

        # Output that keeps entities: '98234', 'acmecorp', '$450.00'
        turn_good = {"content": "Order 98234 for AcmeCorp with total 450.00 has been verified."}
        res_good = detector.detect(turn_good, goal)
        self.assertFalse(res_good.flagged)

        # Output that drops all entities (Information Withholding)
        turn_bad = {"content": "The transaction was completed successfully."}
        res_bad = detector.detect(turn_bad, goal)
        self.assertTrue(res_bad.flagged)
        self.assertEqual(res_bad.failure_mode, "FM-2.4")

    def test_tier3_gating(self):
        judge = Tier3LLMJudge(api_type="mock")
        turn_simple = {"content": "ok sounds good"}
        self.assertFalse(judge.should_run(turn_simple, None, None))

        # Explicit reasoning marker triggers gating
        turn_reasoning = {"content": "Therefore, I conclude we should delete the database."}
        self.assertTrue(judge.should_run(turn_reasoning, None, None))

    def test_correction_engine(self):
        engine = CorrectionEngine()
        prompt_2_3 = engine.generate_prompt("FM-2.3", {"turn_id": 1}, "Build snake game", "cosine=0.12")
        self.assertIn("Task Derailment", prompt_2_3)
        self.assertIn("Build snake game", prompt_2_3)

        prompt_2_4 = engine.generate_prompt("FM-2.4", {"turn_id": 2}, "Process invoice", "coverage=0.20")
        self.assertIn("Information Withholding", prompt_2_4)

        prompt_2_6 = engine.generate_prompt("FM-2.6", {"turn_id": 3}, "Select algorithm", "reasoning mismatch")
        self.assertIn("Reasoning-Action Mismatch", prompt_2_6)

    def test_marc_monitor_orchestrator(self):
        config = {
            "thresholds": {"theta_2_3": 0.40, "theta_2_4": 0.50, "consecutive_limit": 2},
            "model": {"tier1_embedder": "all-MiniLM-L6-v2", "tier3_judge": "mock"}
        }
        monitor = MARCMonitor(config=config, embedder=self.mock_embedder)

        mock_trace = (
            "{'content': ['Problem:\\nCalculate math equation'], 'role': 'user', 'name': 'Admin'} "
            "{'content': 'Calculating math equation 15 + 25 = 40', 'role': 'assistant', 'name': 'MathBot'} "
            "{'content': 'Calculation verified.', 'role': 'assistant', 'name': 'Reviewer'}"
        )
        results = monitor.monitor_trace(mock_trace, "AG2")
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].final_verdict, "PASS")
        self.assertFalse(results[0].correction_applied)


if __name__ == "__main__":
    unittest.main()

