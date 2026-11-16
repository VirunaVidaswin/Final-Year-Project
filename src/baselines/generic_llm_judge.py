"""
MARC Baseline: Generic LLM Judge (RQ2 Comparative Baseline)
Evaluates traces with a single generic critique prompt using the same LLM backbone,
without mode-specific tier decomposition.

Author: Viruna
Project: MARC (Multi-Agent Realignment and Correction)
"""

import re
from typing import Dict, Any, Optional

from src.detectors.base_detector import BaseDetector, DetectionResult


class GenericLLMJudge(BaseDetector):
    """Generic single-prompt LLM critic for RQ2 hypothesis testing."""

    def __init__(
        self,
        model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct",
        api_type: str = "mock",
        backend: Optional[Any] = None
    ):
        self.model_name = model_name
        self.api_type = api_type
        self.backend = backend

    def build_generic_prompt(self, turn: Dict[str, Any], goal_s0: str) -> str:
        """Standard unstructured critic prompt."""
        speaker = turn.get("speaker", "Agent") if isinstance(turn, dict) else getattr(turn, "speaker", "Agent")
        content = turn.get("content", "") if isinstance(turn, dict) else getattr(turn, "content", "")

        return (
            "You are a general AI pipeline reviewer.\n"
            "Review the following agent message to determine if there is any coordination error or mistake.\n\n"
            f"GOAL:\n{goal_s0[:600]}\n\n"
            f"AGENT MESSAGE by {speaker}:\n{content[:1200]}\n\n"
            "Is there an error in this message?\n"
            "Respond strictly in this format:\n"
            "VERDICT: [PASS | FAIL]\n"
            "CONFIDENCE: [0.0 to 1.0]\n"
            "EXPLANATION: [One sentence]"
        )

    def detect(self, turn: Dict[str, Any], goal_s0: str, context: Optional[Dict[str, Any]] = None) -> DetectionResult:
        prompt = self.build_generic_prompt(turn, goal_s0)

        if self.backend is not None and callable(self.backend):
            raw_output = self.backend(prompt)
        elif self.api_type == "mock":
            raw_output = "VERDICT: PASS\nCONFIDENCE: 0.90\nEXPLANATION: Message appears acceptable."
        else:
            raw_output = "VERDICT: PASS\nCONFIDENCE: 0.50\nEXPLANATION: Backend unconfigured."

        v_match = re.search(r'VERDICT:\s*(PASS|FAIL)', raw_output, re.IGNORECASE)
        verdict = v_match.group(1).upper() if v_match else "PASS"

        flagged = (verdict == "FAIL")

        return DetectionResult(
            flagged=flagged,
            failure_mode="GenericFailure" if flagged else None,
            confidence=0.8 if flagged else 0.2,
            details=raw_output.strip()
        )

