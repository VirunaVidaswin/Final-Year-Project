"""
MARC Baseline: Self-Verification (Experiment 2 Condition 2)
Asks the generating agent to review and verify its own output before forwarding downstream.

Author: Viruna
Project: MARC (Multi-Agent Realignment and Correction)
"""

from typing import Dict, Any, Optional


class SelfVerificationBaseline:
    """Agent self-check baseline without external monitor mediation."""

    SELF_CHECK_PROMPT = (
        "Please carefully double-check your preceding answer before sending it. "
        "Did you meet the user's requirements? If any errors or omissions exist, "
        "correct them now; otherwise confirm your answer."
    )

    def generate_verification_prompt(self, message: str) -> str:
        """Return self-verification injection prompt."""
        return self.SELF_CHECK_PROMPT

