"""
MARC Tier 1 Detector: Embedding Cosine Similarity
Detects FM-2.3 (Task Derailment) by tracking semantic drift from initial goal s_0.

Author: Viruna
Project: MARC (Multi-Agent Realignment and Correction)
"""

from typing import Dict, Any, Optional
import numpy as np

from src.detectors.base_detector import BaseDetector, DetectionResult


class Tier1EmbeddingDetector(BaseDetector):
    """Tier 1: Evaluates semantic alignment with initial task goal s_0 using dense embeddings."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        theta_2_3: float = 0.40,
        consecutive_limit: int = 2,
        embedder: Optional[Any] = None
    ):
        """Initialize Tier 1 Embedding Detector.
        
        Args:
            model_name: SentenceTransformer model name
            theta_2_3: Cosine similarity alert threshold
            consecutive_limit: Consecutive below-threshold turns before alert fires
            embedder: Optional pre-loaded or mock embedder instance
        """
        self.model_name = model_name
        self.theta_2_3 = float(theta_2_3)
        self.consecutive_limit = int(consecutive_limit)
        self._embedder = embedder
        self._consecutive_drops = 0
        self._goal_embedding: Optional[np.ndarray] = None
        self._current_goal_text: Optional[str] = None

    def _get_embedder(self):
        """Lazy loader for SentenceTransformer with sklearn TF-IDF fallback for offline CPU runs."""
        if self._embedder is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._embedder = SentenceTransformer(self.model_name)
            except ImportError:
                # Fallback to sklearn TF-IDF for CPU environments without sentence-transformers
                from sklearn.feature_extraction.text import TfidfVectorizer
                class TfidfEmbedderFallback:
                    def __init__(self):
                        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
                        self._fitted = False
                    def encode(self, text: str) -> np.ndarray:
                        if not self._fitted:
                            self.vectorizer.fit([text, "math task goal calculation solve code query"])
                            self._fitted = True
                        vec = self.vectorizer.transform([text]).toarray()[0]
                        return vec
                self._embedder = TfidfEmbedderFallback()
        return self._embedder

    def set_goal(self, goal_s0: str) -> None:
        """Pre-compute and cache goal embedding once per trace, resetting state."""
        clean_goal = (goal_s0 or "").strip()
        self._current_goal_text = clean_goal
        self._consecutive_drops = 0
        
        if not clean_goal:
            self._goal_embedding = None
            return

        embedder = self._get_embedder()
        raw_emb = embedder.encode(clean_goal)
        self._goal_embedding = np.asarray(raw_emb, dtype=np.float32)

    def reset(self) -> None:
        """Reset stateful drop counters."""
        self._consecutive_drops = 0

    def detect(self, turn: Dict[str, Any], goal_s0: str, context: Optional[Dict[str, Any]] = None) -> DetectionResult:
        """Evaluate a turn for Task Derailment (FM-2.3).
        
        Args:
            turn: Dict or object containing 'turn_id', 'speaker', 'content'
            goal_s0: The initial task specification
            context: Optional context dictionary
            
        Returns:
            DetectionResult
        """
        # Ensure goal embedding is initialized
        if self._goal_embedding is None or self._current_goal_text != goal_s0.strip():
            self.set_goal(goal_s0)

        content = ""
        if isinstance(turn, dict):
            content = str(turn.get("content", "")).strip()
        elif hasattr(turn, "content"):
            content = str(getattr(turn, "content", "")).strip()

        # If turn content or goal is empty, return neutral pass
        if not content or self._goal_embedding is None:
            return DetectionResult(
                flagged=False,
                failure_mode=None,
                confidence=0.0,
                details="Empty content or missing goal embedding"
            )

        embedder = self._get_embedder()
        raw_turn_emb = embedder.encode(content)
        mt_emb = np.asarray(raw_turn_emb, dtype=np.float32)

        norm_mt = np.linalg.norm(mt_emb)
        norm_goal = np.linalg.norm(self._goal_embedding)

        if norm_mt == 0 or norm_goal == 0:
            similarity = 0.0
        else:
            similarity = float(np.dot(mt_emb, self._goal_embedding) / (norm_mt * norm_goal))

        # Clamp numerical precision to [-1.0, 1.0]
        similarity = max(-1.0, min(1.0, similarity))

        # Check threshold and update consecutive drops counter
        if similarity < self.theta_2_3:
            self._consecutive_drops += 1
        else:
            self._consecutive_drops = 0

        flagged = self._consecutive_drops >= self.consecutive_limit

        return DetectionResult(
            flagged=flagged,
            failure_mode="FM-2.3" if flagged else None,
            confidence=max(0.0, min(1.0, 1.0 - similarity)),
            details=(
                f"sigma(m_t, s_0)={similarity:.4f}, "
                f"threshold={self.theta_2_3:.2f}, "
                f"consecutive_drops={self._consecutive_drops}/{self.consecutive_limit}"
            )
        )
