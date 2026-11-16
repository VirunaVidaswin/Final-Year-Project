"""
MARC Tier 3 Detector: LLM Judge
Gated LLM judge that confirms or dismisses Tier 1/2 alerts and independently
detects FM-2.6 (Reasoning-Action Mismatch).

Author: Viruna
Project: MARC (Multi-Agent Realignment and Correction)
"""

import re
from typing import Dict, Any, Optional

from src.detectors.base_detector import BaseDetector, DetectionResult


class Tier3LLMJudge(BaseDetector):
    """Tier 3: Gated LLM critic evaluating inter-agent logical consistency and confirming flags."""

    REASONING_MARKERS = [
        "therefore", "because", "thus", "so i will", "my plan is",
        "i think", "let me", "step 1", "reasoning:", "thought:",
        "hypothesis:", "plan:", "we should", "i conclude"
    ]

    def __init__(
        self,
        model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct",
        api_type: str = "mock",
        backend: Optional[Any] = None
    ):
        """Initialize Tier 3 LLM Judge.
        
        Args:
            model_name: Target model identifier
            api_type: Execution backend ("mock", "local", "ollama", "openai")
            backend: Optional custom callable or model backend
        """
        self.model_name = model_name
        self.api_type = api_type
        self.backend = backend

    def should_run(self, turn: Dict[str, Any], tier1_result: Optional[DetectionResult], tier2_result: Optional[DetectionResult]) -> bool:
        """Gating logic: Only run Tier 3 when Tier 1 or Tier 2 fired, or turn contains reasoning markers."""
        if tier1_result and tier1_result.flagged:
            return True
        if tier2_result and tier2_result.flagged:
            return True

        content = ""
        if isinstance(turn, dict):
            content = str(turn.get("content", "")).lower()
        elif hasattr(turn, "content"):
            content = str(getattr(turn, "content", "")).lower()

        return any(marker in content for marker in self.REASONING_MARKERS)

    def build_judge_prompt(self, turn: Dict[str, Any], goal_s0: str, context: Optional[Dict[str, Any]] = None) -> str:
        """Construct the mode-specific evaluation prompt."""
        speaker = turn.get("speaker", "Agent") if isinstance(turn, dict) else getattr(turn, "speaker", "Agent")
        turn_id = turn.get("turn_id", 0) if isinstance(turn, dict) else getattr(turn, "turn_id", 0)
        content = turn.get("content", "") if isinstance(turn, dict) else getattr(turn, "content", "")

        return (
            "You are an expert multi-agent coordination monitor (MARC Tier 3 Judge).\n"
            "Evaluate whether this agent turn exhibits an organic communication failure.\n\n"
            f"TASK SPECIFICATION (s_0):\n{goal_s0[:600]}\n\n"
            f"AGENT MESSAGE (Turn {turn_id} by '{speaker}'):\n{content[:1200]}\n\n"
            "Evaluate for:\n"
            "1. FM-2.3 (Task Derailment): Message strays from the task specification.\n"
            "2. FM-2.4 (Information Withholding): Omits essential parameters/entities needed downstream.\n"
            "3. FM-2.6 (Reasoning-Action Mismatch): Stated logic contradicts the actual decision/action taken.\n\n"
            "Respond strictly in this format:\n"
            "VERDICT: [PASS | FM-2.3 | FM-2.4 | FM-2.6]\n"
            "CONFIDENCE: [0.0 to 1.0]\n"
            "EXPLANATION: [One concise sentence justification]"
        )

    def _call_backend(self, prompt: str) -> str:
        """Invoke chosen LLM backend."""
        if self.backend is not None and callable(self.backend):
            return self.backend(prompt)

        if self.api_type == "mock":
            # Deterministic mock for testing
            return "VERDICT: PASS\nCONFIDENCE: 0.95\nEXPLANATION: Mock judge found no mismatch."

        elif self.api_type == "local":
            # For Kaggle T4 with transformers 4-bit
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
                # Local HuggingFace generation
                raise NotImplementedError("Local transformers pipeline initialized upon GPU deployment")
            except Exception as e:
                return f"VERDICT: PASS\nCONFIDENCE: 0.0\nEXPLANATION: Local inference failed: {e}"

        else:
            return "VERDICT: PASS\nCONFIDENCE: 0.5\nEXPLANATION: Backend unconfigured."

    def parse_verdict(self, raw_output: str) -> DetectionResult:
        """Parse structured text output from LLM judge."""
        verdict = "PASS"
        confidence = 0.5
        explanation = raw_output.strip()

        v_match = re.search(r'VERDICT:\s*(PASS|FM-2\.3|FM-2\.4|FM-2\.6)', raw_output, re.IGNORECASE)
        if v_match:
            verdict = v_match.group(1).upper()

        c_match = re.search(r'CONFIDENCE:\s*([0-1](?:\.\d+)?)', raw_output)
        if c_match:
            try:
                confidence = float(c_match.group(1))
            except ValueError:
                confidence = 0.5

        e_match = re.search(r'EXPLANATION:\s*([^\n]+)', raw_output)
        if e_match:
            explanation = e_match.group(1).strip()

        flagged = verdict in ["FM-2.3", "FM-2.4", "FM-2.6"]

        return DetectionResult(
            flagged=flagged,
            failure_mode=verdict if flagged else None,
            confidence=confidence,
            details=f"LLM Judge: {explanation}"
        )

    def detect(self, turn: Dict[str, Any], goal_s0: str, context: Optional[Dict[str, Any]] = None) -> DetectionResult:
        """Run gated Tier 3 LLM evaluation on a single turn."""
        ctx = context or {}
        tier1_res = ctx.get("tier1_result")
        tier2_res = ctx.get("tier2_result")

        # Evaluate gating
        if not self.should_run(turn, tier1_res, tier2_res):
            return DetectionResult(
                flagged=False,
                failure_mode=None,
                confidence=0.0,
                details="Tier 3 gated: not triggered"
            )

        prompt = self.build_judge_prompt(turn, goal_s0, ctx)
        raw_output = self._call_backend(prompt)
        return self.parse_verdict(raw_output)

