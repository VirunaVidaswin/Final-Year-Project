"""
MARC Experiment 1: Evaluation Metrics Engine
Computes Precision, Recall, F1 (per-mode & macro), False Positive Rate (FPR),
Alert Rate (per 100 turns), Detection Offset (Δt), and 95% bootstrap confidence intervals.

Author: Viruna
Project: MARC (Multi-Agent Realignment and Correction)
"""

from typing import Dict, List, Any, Tuple, Optional
import numpy as np


def compute_binary_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    """Compute Precision, Recall, and F1 for binary classification."""
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr
    }


def compute_detection_offset(
    gold_onset_turns: Dict[int, int],
    detected_onset_turns: Dict[int, int]
) -> Dict[str, Any]:
    """Compute Detection Offset Δt = t_onset - t_MARC on the human gold standard subset.
    
    Positive Δt: MARC alerted before human onset
    Δt = 0: Exact match
    Negative Δt: MARC alerted after human onset
    """
    offsets = []
    for trace_id, t_onset in gold_onset_turns.items():
        if trace_id in detected_onset_turns:
            t_marc = detected_onset_turns[trace_id]
            delta_t = t_onset - t_marc
            offsets.append(delta_t)

    if not offsets:
        return {"mean_delta_t": None, "median_delta_t": None, "std_delta_t": None, "n": 0}

    arr = np.array(offsets, dtype=np.float32)
    return {
        "mean_delta_t": float(np.mean(arr)),
        "median_delta_t": float(np.median(arr)),
        "std_delta_t": float(np.std(arr)),
        "min_delta_t": float(np.min(arr)),
        "max_delta_t": float(np.max(arr)),
        "n": len(offsets),
        "offsets": offsets
    }


def bootstrap_ci(
    y_true: List[int],
    y_pred: List[int],
    metric_func: Any = None,
    num_iterations: int = 1000,
    confidence_level: float = 0.95,
    random_seed: int = 42
) -> Tuple[float, float]:
    """Compute non-parametric bootstrap confidence interval for a metric."""
    rng = np.random.RandomState(random_seed)
    n = len(y_true)
    if n == 0:
        return (0.0, 0.0)

    indices = np.arange(n)
    boot_scores = []

    for _ in range(num_iterations):
        sample_idx = rng.choice(indices, size=n, replace=True)
        sample_yt = [y_true[i] for i in sample_idx]
        sample_yp = [y_pred[i] for i in sample_idx]

        metrics = compute_binary_metrics(sample_yt, sample_yp)
        boot_scores.append(metrics["f1"])

    alpha = (1.0 - confidence_level) / 2.0
    lower = float(np.percentile(boot_scores, alpha * 100))
    upper = float(np.percentile(boot_scores, (1.0 - alpha) * 100))

    return (lower, upper)

