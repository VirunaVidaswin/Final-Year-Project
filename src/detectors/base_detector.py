"""
MARC: Base Detector Interface
Abstract base class and detection result data structures.

Author: Viruna
Project: MARC (Multi-Agent Realignment and Correction)
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Any, Optional


@dataclass
class DetectionResult:
    flagged: bool                    # Whether this tier flagged the message
    failure_mode: Optional[str]      # "FM-2.3", "FM-2.4", "FM-2.6", or None
    confidence: float                # Score / certainty from this tier (0.0 to 1.0)
    details: str                     # Human-readable diagnostic explanation


class BaseDetector(ABC):
    """Abstract base class for all MARC monitoring tiers."""

    @abstractmethod
    def detect(self, turn: Dict[str, Any], goal_s0: str, context: Dict[str, Any]) -> DetectionResult:
        """Evaluate a single turn for a specific failure mode.
        
        Args:
            turn: Dict or Turn-like mapping with 'turn_id', 'speaker', 'content'
            goal_s0: The original task specification string
            context: Contextual data (e.g. previous turns, prior tier flags, entity sets)
            
        Returns:
            DetectionResult instance
        """
        pass

