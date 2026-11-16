"""
MARC Experiment 1: Test Set Detection Runner (n=113)
Executes MARC (full 3-tier), tier ablations, and comparative baselines
on the frozen held-out test split.
Outputs results to results/experiment1/test_results.json.

Author: Viruna
Project: MARC (Multi-Agent Realignment and Correction)
"""

import json
import os
import sys
import yaml
from typing import Dict, List, Any, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.parser.trace_parser import TraceParser
from src.marc_monitor import MARCMonitor
from src.baselines.generic_llm_judge import GenericLLMJudge
from experiments.experiment1.evaluate_detection import compute_binary_metrics, bootstrap_ci


def load_test_split(dataset_path: str) -> List[Dict[str, Any]]:
    """Load only traces from the held-out test split (n=113)."""
    records = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("split") == "test":
                records.append(rec)
    return records


def run_experiment1(
    dataset_path: Optional[str] = None,
    config_path: Optional[str] = None,
    output_dir: Optional[str] = None
):
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    if dataset_path is None:
        dataset_path = os.path.join(project_root, "data", "marc_thesis_dataset.jsonl")
    if config_path is None:
        # Check if optimal_config exists, else use base config.yaml
        opt_path = os.path.join(project_root, "results", "experiment1", "optimal_config.yaml")
        config_path = opt_path if os.path.exists(opt_path) else os.path.join(project_root, "config.yaml")
    if output_dir is None:
        output_dir = os.path.join(project_root, "results", "experiment1")

    print("="*70)
    print("MARC EXPERIMENT 1: HELD-OUT TEST EVALUATION (n=113)")
    print(f"Loading config from: {config_path}")
    print("="*70)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Thresholds
    thresholds = cfg.get("frozen_thresholds") or cfg.get("thresholds", {})
    monitor_config = {
        "thresholds": thresholds,
        "model": cfg.get("model", {})
    }

    test_data = load_test_split(dataset_path)
    print(f"Loaded {len(test_data)} test traces.")

    # Conditions per Section 9.2
    conditions = {
        "marc_tier2_entity": MARCMonitor(config=monitor_config, disable_tiers=[1, 3]),
        "generic_llm_judge": GenericLLMJudge()
    }

    # Ground truth labels on test set
    y_true_clean = [t.get("failures", {}).get("is_clean_control", 0) for t in test_data]
    y_true_2_4 = [t.get("failures", {}).get("FM-2.4_Information_Withholding", 0) for t in test_data]

    results_summary = {}

    for cond_name, model in conditions.items():
        print(f"\nRunning condition: '{cond_name}'...")
        y_pred = []
        alerts_total = 0
        turns_total = 0

        for rec in test_data:
            text = rec["full_trajectory_text"]
            mas = rec.get("mas_name", "")
            trace_alerted = False

            if isinstance(model, MARCMonitor):
                turn_results = model.monitor_trace(text, mas)
                turns_total += len(turn_results)
                for tr in turn_results:
                    if tr.final_verdict != "PASS":
                        alerts_total += 1
                        trace_alerted = True
            else:
                # Generic judge baseline
                parser = TraceParser()
                parsed = parser.parse(text, mas)
                turns_total += len(parsed.turns)
                for trn in parsed.turns:
                    res = model.detect(trn, parsed.goal_s0)
                    if res.flagged:
                        alerts_total += 1
                        trace_alerted = True

            y_pred.append(1 if trace_alerted else 0)

        # Compute metrics
        metrics = compute_binary_metrics(y_true_2_4, y_pred)
        ci_lower, ci_upper = bootstrap_ci(y_true_2_4, y_pred, num_iterations=1000)

        alert_rate = (alerts_total / turns_total * 100.0) if turns_total > 0 else 0.0

        print(f"  Precision: {metrics['precision']:.3f}")
        print(f"  Recall:    {metrics['recall']:.3f}")
        print(f"  F1-Score:  {metrics['f1']:.3f} (95% CI: [{ci_lower:.3f}, {ci_upper:.3f}])")
        print(f"  FPR:       {metrics['fpr']:.3f}")
        print(f"  Alerts/100 turns: {alert_rate:.2f}")

        results_summary[cond_name] = {
            "metrics": metrics,
            "f1_ci_95": [ci_lower, ci_upper],
            "alerts_per_100_turns": alert_rate,
            "turns_total": turns_total
        }

    # Save results to JSON
    os.makedirs(output_dir, exist_ok=True)
    out_json = os.path.join(output_dir, "test_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2)

    print("\n" + "="*70)
    print(f"✅ EXPERIMENT 1 EXECUTION COMPLETE -> {out_json}")
    print("="*70)


if __name__ == "__main__":
    run_experiment1()
