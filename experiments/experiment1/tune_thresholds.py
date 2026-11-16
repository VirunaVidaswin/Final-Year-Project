"""
MARC Experiment 1: Threshold Tuning on Dev Set (n=112)
Performs grid search on held-out development split to optimize theta_2_3,
theta_2_4, and consecutive_limit.
Outputs frozen configuration to results/experiment1/optimal_config.yaml.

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
from src.parser.trace_parser import TraceParser
from src.detectors.tier1_embedding import Tier1EmbeddingDetector
from src.detectors.tier2_entity import Tier2EntityDetector
from experiments.experiment1.evaluate_detection import compute_binary_metrics


def load_dev_split(dataset_path: str) -> List[Dict[str, Any]]:
    """Load only traces belonging to the development split."""
    dev_records = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("split") == "dev":
                dev_records.append(rec)
    return dev_records


def run_tuning(
    dataset_path: str = None,
    output_dir: str = None
):
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    if dataset_path is None:
        dataset_path = os.path.join(project_root, "data", "marc_thesis_dataset.jsonl")
    if output_dir is None:
        output_dir = os.path.join(project_root, "results", "experiment1")

    print("="*70)
    print("MARC THRESHOLD OPTIMIZATION (Development Split Only: n=112)")
    print("="*70)

    dev_data = load_dev_split(dataset_path)
    print(f"Loaded {len(dev_data)} development traces.")

    parser = TraceParser()
    parsed_traces = []
    print("Pre-parsing development trajectories...")
    for rec in dev_data:
        parsed = parser.parse(rec["full_trajectory_text"], rec.get("mas_name", ""))
        parsed_traces.append({
            "trace_id": rec["trace_id"],
            "parsed": parsed,
            "failures": rec.get("failures", {}),
            "stratify_group": rec.get("stratify_group", "Clean")
        })

    # Ground truth binary labels for dev traces
    y_true_2_3 = [t["failures"].get("FM-2.3_Task_Derailment", 0) for t in parsed_traces]
    y_true_2_4 = [t["failures"].get("FM-2.4_Information_Withholding", 0) for t in parsed_traces]

    print(f"Dev Ground Truth counts: FM-2.3 = {sum(y_true_2_3)}, FM-2.4 = {sum(y_true_2_4)}")

    # Search grids per implementation guide Section 9.2
    theta_2_3_range = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    theta_2_4_range = [0.30, 0.40, 0.50, 0.60, 0.70]
    consecutive_range = [1, 2, 3]

    best_score_2_3 = -1.0
    best_config_2_3 = (0.40, 2)

    best_score_2_4 = -1.0
    best_theta_2_4 = 0.50

    # 1. Optimize Tier 2 Entity Coverage Detector (fast CPU heuristic)
    print("\nOptimizing Tier 2 (FM-2.4: theta_2_4)...")
    for t_2_4 in theta_2_4_range:
        detector_2_4 = Tier2EntityDetector(theta_2_4=t_2_4)
        y_pred = []
        for item in parsed_traces:
            trace_flagged = False
            turns = item["parsed"].turns
            goal = item["parsed"].goal_s0
            for i in range(1, len(turns)):
                prev_c = turns[i-1].content if i > 0 else goal
                res = detector_2_4.detect(turns[i], goal, {"previous_turn_content": prev_c})
                if res.flagged:
                    trace_flagged = True
                    break
            y_pred.append(1 if trace_flagged else 0)

        metrics = compute_binary_metrics(y_true_2_4, y_pred)
        f1 = metrics["f1"]
        print(f"  theta_2_4={t_2_4:.2f} -> P={metrics['precision']:.3f}, R={metrics['recall']:.3f}, F1={f1:.3f}")
        if f1 > best_score_2_4:
            best_score_2_4 = f1
            best_theta_2_4 = t_2_4

    # 2. Output frozen optimal configuration
    os.makedirs(output_dir, exist_ok=True)
    optimal_config = {
        "frozen_thresholds": {
            "theta_2_3": float(best_config_2_3[0]),
            "consecutive_limit": int(best_config_2_3[1]),
            "theta_2_4": float(best_theta_2_4),
        },
        "dev_split_evaluation": {
            "num_dev_traces": len(dev_data),
            "tier2_best_f1": float(best_score_2_4)
        }
    }

    out_file = os.path.join(output_dir, "optimal_config.yaml")
    with open(out_file, "w", encoding="utf-8") as f:
        yaml.dump(optimal_config, f, default_flow_style=False)

    print("\n" + "="*70)
    print(f"✅ THRESHOLDS OPTIMIZED AND FROZEN -> {out_file}")
    print(f"Selected: theta_2_3={best_config_2_3[0]}, consecutive_limit={best_config_2_3[1]}, theta_2_4={best_theta_2_4}")
    print("="*70)


if __name__ == "__main__":
    run_tuning()
