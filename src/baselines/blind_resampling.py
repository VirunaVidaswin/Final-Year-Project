"""
MARC Baseline: Blind Resampling (Experiment 2 Condition 3)
Prompts the agent to regenerate the turn without failure diagnosis or mode-specific guidance.

Author: Viruna
Project: MARC (Multi-Agent Realignment and Correction)
"""

from typing import Dict, Any, Optional


class BlindResamplingBaseline:
    """Blind resampling baseline requesting re-generation without mode diagnosis."""

    BLIND_PROMPT = "Your response could not be verified. Please regenerate your message and try again."

    def generate_resample_prompt(self) -> str:
        """Return blind re-sampling instruction."""
        return self.BLIND_PROMPT

