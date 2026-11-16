"""
MARC Experiment 1: Tier Ablation Study
Evaluates performance impact of each monitoring tier:
- Tier 1 only (Embedding Cosine Similarity)
- Tier 1 + Tier 2 (Embedding + Entity Coverage)
- Full MARC (Tier 1 + 2 + 3)

Author: Viruna
Project: MARC (Multi-Agent Realignment and Correction)
"""

import json
import os
import sys
import yaml
from typing import Dict, List, Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.marc_monitor import MARCMonitor
from experiments.experiment1.evaluate_detection import compute_binary_metrics


def run_ablation():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    dataset_path = os.path.join(project_root, "data", "marc_thesis_dataset.jsonl")
    opt_path = os.path.join(project_root, "results", "experiment1", "optimal_config.yaml")

    config = {}
    if os.path.exists(opt_path):
        with open(opt_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f).get("frozen_thresholds", {})

    print("="*70)
    print("MARC TIER ABLATION STUDY (Held-Out Test Set: n=113)")
    print("="*70)

    # Load test split
    test_traces = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("split") == "test":
                test_traces.append(rec)

    # Ground truth failure indicators
    y_true_any_failure = [
        0 if t.get("failures", {}).get("is_clean_control", 0) == 1 else 1
        for t in test_traces
    ]

    ablation_conditions = {
        "Tier 1 Only": MARCMonitor(config={"thresholds": config}, disable_tiers=[2, 3]),
        "Tier 2 Only": MARCMonitor(config={"thresholds": config}, disable_tiers=[1, 3]),
        "Tier 1 + Tier 2": MARCMonitor(config={"thresholds": config}, disable_tiers=[3]),
        "Full MARC (Tier 1+2+3)": MARCMonitor(config={"thresholds": config}, disable_tiers=[])
    }

    ablation_results = {}

    for name, monitor in ablation_conditions.items():
        y_pred = []
        for rec in test_traces:
            results = monitor.monitor_trace(rec["full_trajectory_text"], rec.get("mas_name", ""))
            flagged = any(r.final_verdict != "PASS" for r in results)
            y_pred.append(1 if flagged else 0)

        metrics = compute_binary_metrics(y_true_any_failure, y_pred)
        ablation_results[name] = metrics
        print(f"\n{name}:")
        print(f"  Precision: {metrics['precision']:.3f} | Recall: {metrics['recall']:.3f} | F1: {metrics['f1']:.3f} | FPR: {metrics['fpr']:.3f}")

    out_file = os.path.join(project_root, "results", "experiment1", "ablation_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(ablation_results, f, indent=2)

    print("\n" + "="*70)
    print(f"✅ ABLATION RESULTS SAVED -> {out_file}")
    print("="*70)


if __name__ == "__main__":
    run_ablation()

