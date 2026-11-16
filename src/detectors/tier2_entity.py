"""
MARC Tier 2 Detector: Entity Coverage
Detects FM-2.4 (Information Withholding) by verifying that key entities
present in the input context are retained in agent output messages.

Author: Viruna
Project: MARC (Multi-Agent Realignment and Correction)
"""

import re
from typing import Dict, Any, Set, Optional

from src.detectors.base_detector import BaseDetector, DetectionResult


class Tier2EntityDetector(BaseDetector):
    """Tier 2: Measures entity retention ratio from preceding turn/goal into current output."""

    # Common generic stop words to ignore during entity filtering
    COMMON_EXCLUSIONS = {
        "the", "and", "for", "with", "from", "that", "this", "then", "into",
        "true", "false", "none", "null", "user", "agent", "assistant", "system",
        "http", "https", "turn", "step", "role", "content", "message"
    }

    def __init__(self, theta_2_4: float = 0.50):
        """Initialize Tier 2 Entity Coverage Detector.
        
        Args:
            theta_2_4: Minimum required entity retention ratio [0.0, 1.0]
        """
        self.theta_2_4 = float(theta_2_4)

    def extract_entities(self, text: str) -> Set[str]:
        """Extract task-relevant entities, numbers, and identifiers using regex heuristics.
        
        Extracts:
        - Numbers, percentages, decimals
        - Proper nouns (multi-word capitalized phrases)
        - Quoted strings (variable names, table names, arguments)
        - Code identifiers (snake_case, camelCase)
        - File paths and extensions
        """
        if not text or not isinstance(text, str):
            return set()

        entities: Set[str] = set()

        # 1. Numeric values, percentages, currency, ratios
        numbers = re.findall(r'\b(?:\$|€|£)?\d+(?:\.\d+)?%?\b', text)
        entities.update(n.lower() for n in numbers)

        # 2. Capitalized proper noun phrases (e.g., 'Checkers Game', 'Lily Moon', 'NASA Astronomy')
        proper_nouns = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b', text)
        for pn in proper_nouns:
            clean = pn.strip().lower()
            if len(clean) > 3 and clean not in self.COMMON_EXCLUSIONS:
                entities.add(clean)

        # 3. Quoted strings (e.g. "game_loop", 'spotify', "task.txt")
        quotes = re.findall(r'["\']([^"\'\n]{2,40})["\']', text)
        for q in quotes:
            clean = q.strip().lower()
            if len(clean) > 1 and clean not in self.COMMON_EXCLUSIONS:
                entities.add(clean)

        # 4. Code identifiers with underscores (e.g. max_tokens, problem_statement, get_exif)
        identifiers = re.findall(r'\b[a-zA-Z_][a-zA-Z0-9_]*_[a-zA-Z0-9_]+\b', text)
        for ident in identifiers:
            clean = ident.strip().lower()
            if len(clean) > 2 and clean not in self.COMMON_EXCLUSIONS:
                entities.add(clean)

        # 5. File names and paths (e.g. main.py, config.json)
        filenames = re.findall(r'\b[a-zA-Z0-9_\-]+\.(?:py|json|yaml|yml|txt|sh|csv|md)\b', text)
        for fn in filenames:
            entities.add(fn.strip().lower())

        return entities

    def detect(self, turn: Dict[str, Any], goal_s0: str, context: Optional[Dict[str, Any]] = None) -> DetectionResult:
        """Evaluate a turn for Information Withholding (FM-2.4).
        
        Args:
            turn: Dict or object containing 'turn_id', 'speaker', 'content'
            goal_s0: The initial task specification
            context: Context containing 'previous_turn_content' or input references
            
        Returns:
            DetectionResult
        """
        ctx = context or {}
        input_text = ctx.get("previous_turn_content") or goal_s0 or ""

        # Extract entities that should be preserved from the input context
        input_entities = self.extract_entities(input_text)

        if not input_entities:
            return DetectionResult(
                flagged=False,
                failure_mode=None,
                confidence=0.0,
                details="No salient input entities to evaluate coverage against"
            )

        content = ""
        if isinstance(turn, dict):
            content = str(turn.get("content", "")).strip()
        elif hasattr(turn, "content"):
            content = str(getattr(turn, "content", "")).strip()

        output_entities = self.extract_entities(content)

        # Compute overlap
        preserved = input_entities.intersection(output_entities)
        coverage = len(preserved) / len(input_entities) if input_entities else 1.0

        flagged = coverage < self.theta_2_4
        confidence = max(0.0, min(1.0, 1.0 - coverage))

        missing = input_entities - output_entities
        missing_preview = list(missing)[:5]

        return DetectionResult(
            flagged=flagged,
            failure_mode="FM-2.4" if flagged else None,
            confidence=confidence,
            details=(
                f"coverage={coverage:.2f} ({len(preserved)}/{len(input_entities)} entities preserved), "
                f"threshold={self.theta_2_4:.2f}, missing_sample={missing_preview}"
            )
        )

