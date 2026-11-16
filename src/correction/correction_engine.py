"""
MARC: Correction Prompt Engine
Generates mode-specific, grounded feedback prompts for in-place agent realignment.

Author: Viruna
Project: MARC (Multi-Agent Realignment and Correction)
"""

from typing import Dict, Any, Optional


class CorrectionEngine:
    """Mode-specific Correction Prompt generator for real-time MAS realignment."""

    TEMPLATES = {
        "FM-2.3": (
            "[MARC MONITOR ALERT: Task Derailment Detected]\n"
            "Your previous message has drifted from the original task specification.\n"
            "ORIGINAL GOAL: \"{goal}\"\n"
            "DETECTION DETAILS: {details}\n"
            "INSTRUCTION: Please regenerate your response to directly address this goal without tangential drift."
        ),
        "FM-2.4": (
            "[MARC MONITOR ALERT: Information Withholding Detected]\n"
            "Your previous message omitted critical parameters or entities present in the input context.\n"
            "DETECTION DETAILS: {details}\n"
            "INSTRUCTION: Please regenerate your response ensuring all key input parameters, data, and constraints are preserved downstream."
        ),
        "FM-2.6": (
            "[MARC MONITOR ALERT: Reasoning-Action Mismatch Detected]\n"
            "Your previous message contains a logical inconsistency where the stated reasoning contradicts the action or decision.\n"
            "DETECTION DETAILS: {details}\n"
            "INSTRUCTION: Please regenerate your response ensuring your final action strictly aligns with your stated reasoning."
        )
    }

    def generate_prompt(
        self,
        failure_mode: str,
        turn: Any,
        goal_s0: str,
        detection_details: Optional[str] = None
    ) -> str:
        """Generate a mode-specific correction prompt tailored to the detected failure mode.
        
        Args:
            failure_mode: "FM-2.3", "FM-2.4", or "FM-2.6"
            turn: Dict or Turn instance of the intercepted message
            goal_s0: Original task goal
            detection_details: Diagnostic summary from the detector
            
        Returns:
            Formatted correction prompt string to be injected to the originating agent
        """
        mode = (failure_mode or "").upper().strip()
        template = self.TEMPLATES.get(mode)

        if not template:
            # Fallback generic correction
            return (
                f"[MARC MONITOR ALERT: Communication Failure Detected]\n"
                f"Please review and regenerate your response to ensure alignment with goal: \"{goal_s0[:300]}\"."
            )

        details = detection_details or "Confidence threshold exceeded."
        goal_summary = (goal_s0[:400] + "...") if len(goal_s0) > 400 else goal_s0

        return template.format(
            goal=goal_summary,
            details=details
        )

