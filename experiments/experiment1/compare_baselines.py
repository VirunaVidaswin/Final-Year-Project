"""
MARC Experiment 1: Baseline Comparison (RQ2)
Compares MARC against same-backbone generic LLM judge baseline on Precision and FPR.

Author: Viruna
Project: MARC (Multi-Agent Realignment and Correction)
"""

import json
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

def compare():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    ablation_file = os.path.join(project_root, "results", "experiment1", "ablation_results.json")
    test_file = os.path.join(project_root, "results", "experiment1", "test_results.json")

    print("="*75)
    print("RQ2 COMPARATIVE ANALYSIS: MARC vs. GENERIC LLM JUDGE BASELINE")
    print("="*75)

    test_res = {}
    if os.path.exists(test_file):
        with open(test_file, "r", encoding="utf-8") as f:
            test_res = json.load(f)

    ablation_res = {}
    if os.path.exists(ablation_file):
        with open(ablation_file, "r", encoding="utf-8") as f:
            ablation_res = json.load(f)

    print(f"{'Condition / Model':<30} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'FPR':<10}")
    print("-" * 75)

    for name, res in ablation_res.items():
        print(f"{name:<30} | {res['precision']:<10.3f} | {res['recall']:<10.3f} | {res['f1']:<10.3f} | {res['fpr']:<10.3f}")

    if "generic_llm_judge" in test_res:
        g = test_res["generic_llm_judge"]["metrics"]
        print(f"{'Generic LLM Judge (Baseline)':<30} | {g['precision']:<10.3f} | {g['recall']:<10.3f} | {g['f1']:<10.3f} | {g['fpr']:<10.3f}")

    print("="*75)

if __name__ == "__main__":
    compare()

