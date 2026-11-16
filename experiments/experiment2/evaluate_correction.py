"""
MARC Experiment 2: Correction & Recovery Metrics
Computes Task Success Rate, Task Degradation Rate (TDR), Recovery Rate,
Per-handoff Latency overhead, and Recovery/Disruption (R/D) Ratio.

Author: Viruna
Project: MARC (Multi-Agent Realignment and Correction)
"""

from typing import Dict, List, Any


def compute_experiment2_metrics(
    baseline_success: List[bool],       # Task success under C1 (No monitoring)
    evaluated_success: List[bool],      # Task success under evaluated condition (C2, C3, or C4)
    fault_injected: List[bool],         # Whether fault was injected into the task
    intervened: List[bool],             # Whether monitor intervened/triggered correction
    latencies_ms: List[float]           # Latency recorded per handoff
) -> Dict[str, Any]:
    """Compute Experiment 2 multi-agent evaluation metrics.
    
    TDR: Tasks that succeeded in baseline but failed under monitor intervention.
    Recovery: Tasks where fault was injected and failed under baseline, but succeeded under monitor.
    R/D Ratio: (Recovered Tasks) / (Degraded Tasks). Value > 1.0 indicates net positive benefit.
    """
    n = len(baseline_success)
    if n == 0:
        return {}

    total_success = sum(1 for s in evaluated_success if s)
    success_rate = (total_success / n) * 100.0

    # Task Degradation: baseline succeeded, but monitor intervened and task failed
    degraded_count = sum(
        1 for b, e, inter in zip(baseline_success, evaluated_success, intervened)
        if b is True and e is False and inter is True
    )
    tdr = (degraded_count / n) * 100.0

    # Recovery: baseline failed (due to fault), but monitor corrected and task succeeded
    recoverable_count = sum(
        1 for b, f in zip(baseline_success, fault_injected)
        if b is False and f is True
    )
    recovered_count = sum(
        1 for b, e, f in zip(baseline_success, evaluated_success, fault_injected)
        if b is False and e is True and f is True
    )
    recovery_rate = (recovered_count / recoverable_count * 100.0) if recoverable_count > 0 else 0.0

    # R/D Ratio
    rd_ratio = (recovered_count / degraded_count) if degraded_count > 0 else float("inf") if recovered_count > 0 else 1.0

    mean_latency = float(sum(latencies_ms) / len(latencies_ms)) if latencies_ms else 0.0

    return {
        "num_tasks": n,
        "success_rate_pct": success_rate,
        "tdr_pct": tdr,
        "recovery_rate_pct": recovery_rate,
        "recovered_count": recovered_count,
        "degraded_count": degraded_count,
        "rd_ratio": rd_ratio,
        "mean_latency_ms": mean_latency
    }

