"""
MARC: Multi-Agent Realignment and Correction Monitor (Main Orchestrator)
Coordinates Tier 1, Tier 2, and Tier 3 detectors, arbitrates alerts, and
triggers the Correction Prompt Engine.

Author: Viruna
Project: MARC (Multi-Agent Realignment and Correction)
"""

import time
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

from src.parser.trace_parser import TraceParser, ParseResult, Turn
from src.detectors.base_detector import DetectionResult
from src.detectors.tier1_embedding import Tier1EmbeddingDetector
from src.detectors.tier2_entity import Tier2EntityDetector
from src.detectors.tier3_llm_judge import Tier3LLMJudge
from src.correction.correction_engine import CorrectionEngine


@dataclass
class MonitorResult:
    turn_id: int
    speaker: str
    tier1: DetectionResult
    tier2: DetectionResult
    tier3: Optional[DetectionResult]
    final_verdict: str                # "PASS", "FM-2.3", "FM-2.4", "FM-2.6"
    correction_applied: bool
    correction_prompt: str
    latency_ms: float


class MARCMonitor:
    """Three-tier gated monitoring and correction agent for multi-agent systems."""

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        disable_tiers: Optional[List[int]] = None,
        embedder: Optional[Any] = None,
        llm_backend: Optional[Any] = None
    ):
        """Initialize MARC Monitor.
        
        Args:
            config: Full configuration dictionary or loaded config.yaml
            disable_tiers: List of tiers to disable for ablation (e.g. [2, 3] or [3])
            embedder: Optional injected embedder instance for Tier 1
            llm_backend: Optional custom backend callable for Tier 3
        """
        cfg = config or {}
        thresholds = cfg.get("thresholds", {})
        models = cfg.get("model", {})

        self.disable_tiers = set(disable_tiers or [])

        # 1. Parser
        self.parser = TraceParser()

        # 2. Tier 1: Embedding Similarity (FM-2.3)
        self.tier1 = Tier1EmbeddingDetector(
            model_name=models.get("tier1_embedder", "all-MiniLM-L6-v2"),
            theta_2_3=thresholds.get("theta_2_3", 0.40),
            consecutive_limit=thresholds.get("consecutive_limit", 2),
            embedder=embedder
        )

        # 3. Tier 2: Entity Coverage (FM-2.4)
        self.tier2 = Tier2EntityDetector(
            theta_2_4=thresholds.get("theta_2_4", 0.50)
        )

        # 4. Tier 3: LLM Judge (FM-2.6 + Arbitration)
        self.tier3 = Tier3LLMJudge(
            model_name=models.get("tier3_judge", "meta-llama/Meta-Llama-3-8B-Instruct"),
            api_type="mock" if llm_backend is None else "custom",
            backend=llm_backend
        )

        # 5. Correction Engine
        self.correction = CorrectionEngine()

    def monitor_turn(
        self,
        turn: Any,
        goal_s0: str,
        context: Optional[Dict[str, Any]] = None
    ) -> MonitorResult:
        """Evaluate a single turn through the gated three-tier architecture."""
        start_time = time.perf_counter()
        ctx = context or {}

        turn_id = turn.get("turn_id", 0) if isinstance(turn, dict) else getattr(turn, "turn_id", 0)
        speaker = turn.get("speaker", "Agent") if isinstance(turn, dict) else getattr(turn, "speaker", "Agent")

        # Tier 1 Evaluation
        if 1 not in self.disable_tiers:
            t1_res = self.tier1.detect(turn, goal_s0, ctx)
        else:
            t1_res = DetectionResult(False, None, 0.0, "Tier 1 disabled (ablation)")

        # Tier 2 Evaluation
        if 2 not in self.disable_tiers:
            t2_res = self.tier2.detect(turn, goal_s0, ctx)
        else:
            t2_res = DetectionResult(False, None, 0.0, "Tier 2 disabled (ablation)")

        # Tier 3 Evaluation (Gated)
        if 3 not in self.disable_tiers:
            tier3_ctx = dict(ctx)
            tier3_ctx["tier1_result"] = t1_res
            tier3_ctx["tier2_result"] = t2_res
            t3_res = self.tier3.detect(turn, goal_s0, tier3_ctx)
        else:
            t3_res = DetectionResult(False, None, 0.0, "Tier 3 disabled (ablation)")

        # Arbitration logic
        if t3_res and t3_res.flagged:
            # Tier 3 confirmed or independently detected FM-2.6
            verdict = t3_res.failure_mode or "FM-2.6"
            detection_details = t3_res.details
        elif 3 not in self.disable_tiers and t3_res and t3_res.details != "Tier 3 gated: not triggered":
            # Tier 3 ran and judged the turn as PASS (dismissed lower-tier alert)
            verdict = "PASS"
            detection_details = t3_res.details
        elif t1_res.flagged:
            verdict = "FM-2.3"
            detection_details = t1_res.details
        elif t2_res.flagged:
            verdict = "FM-2.4"
            detection_details = t2_res.details
        else:
            verdict = "PASS"
            detection_details = "All tiers passed"

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        # Correction generation
        correction_applied = (verdict != "PASS")
        correction_prompt = ""
        if correction_applied:
            correction_prompt = self.correction.generate_prompt(
                failure_mode=verdict,
                turn=turn,
                goal_s0=goal_s0,
                detection_details=detection_details
            )

        return MonitorResult(
            turn_id=turn_id,
            speaker=speaker,
            tier1=t1_res,
            tier2=t2_res,
            tier3=t3_res,
            final_verdict=verdict,
            correction_applied=correction_applied,
            correction_prompt=correction_prompt,
            latency_ms=elapsed_ms
        )

    def monitor_trace(self, raw_text: str, framework: str = "") -> List[MonitorResult]:
        """Parse and evaluate an entire multi-agent trace end-to-end."""
        parse_result = self.parser.parse(raw_text, framework)
        goal_s0 = parse_result.goal_s0
        if 1 not in self.disable_tiers:
            self.tier1.set_goal(goal_s0)

        results: List[MonitorResult] = []
        turns = parse_result.turns

        for i, turn in enumerate(turns):
            # Skip the initial goal turn itself
            if turn.is_goal or i == 0:
                continue

            prev_content = turns[i - 1].content if i > 0 else goal_s0
            ctx = {
                "previous_turn_content": prev_content,
                "turn_index": i,
                "total_turns": len(turns)
            }
            mon_res = self.monitor_turn(turn, goal_s0, ctx)
            results.append(mon_res)

        return results
