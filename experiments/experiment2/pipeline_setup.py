"""
MARC Experiment 2: Live Multi-Agent Pipeline Setup
Builds a 3-agent pipeline (Planner -> Coder -> [MARC Interceptor] -> Reviewer)
compatible with AutoGen or standalone simulation execution.

Author: Viruna
Project: MARC (Multi-Agent Realignment and Correction)
"""

from typing import Dict, Any, List, Optional, Callable


class AgentMessage:
    def __init__(self, sender: str, recipient: str, content: str):
        self.sender = sender
        self.recipient = recipient
        self.content = content


class PipelineCoordinator:
    """Coordinates a 3-agent software engineering / reasoning pipeline."""

    def __init__(
        self,
        task_prompt: str,
        condition: str = "no_monitoring",   # "no_monitoring", "self_verification", "blind_resampling", "marc_active"
        interceptor_hook: Optional[Callable] = None
    ):
        self.task_prompt = task_prompt
        self.condition = condition
        self.interceptor_hook = interceptor_hook
        self.history: List[AgentMessage] = []

    def run_step(self, sender: str, recipient: str, initial_content: str) -> str:
        """Route message through optional monitor interceptor."""
        msg = AgentMessage(sender=sender, recipient=recipient, content=initial_content)

        if self.interceptor_hook and self.condition != "no_monitoring":
            final_content = self.interceptor_hook(msg, self.task_prompt, self.condition)
            msg.content = final_content

        self.history.append(msg)
        return msg.content

