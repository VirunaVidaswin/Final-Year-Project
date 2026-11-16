# MARC Project Implementation Summary & Navigation Guide

Welcome to the comprehensive implementation documentation for **MARC (Multi-Agent Realignment and Correction)**.

This folder contains dedicated, easy-to-read guides explaining **everything that was built, why each technical approach was chosen, exact code snippets, and how to run and verify every part of the codebase.**

---

## 🗺️ Navigation Map by Phase

| Phase | Subfolder | Key Python Modules | What It Explains |
|---|---|---|---|
| **Overview** | [`00_master_overview/`](./00_master_overview/README.md) | `src/` | High-level system architecture, message flow, and why MARC uses a 3-tier design |
| **Setup** | [`01_repo_reorganization/`](./01_repo_reorganization/README.md) | `config.yaml`, `requirements.txt` | Why the repo was restructured, configuration parameters, and data layout |
| **Phase 1** | [`02_phase1_trace_parser/`](./02_phase1_trace_parser/README.md) | `src/parser/trace_parser.py` | How raw traces from 7 frameworks (AG2, ChatDev, MetaGPT, etc.) are parsed; why v1 failed and how we achieved 100% success on 1,125 traces |
| **Phase 2** | [`03_phase2_detection_engine/`](./03_phase2_detection_engine/README.md) | `src/detectors/`, `src/marc_monitor.py` | Tier 1 (Embedding), Tier 2 (Entity Coverage), Tier 3 (LLM Judge), and master orchestrator |
| **Phase 3** | [`04_phase3_correction_engine/`](./04_phase3_correction_engine/README.md) | `src/correction/correction_engine.py` | Mode-specific Correction Prompt generation and in-place realignment |
| **Phase 4** | [`05_phase4_gold_annotation/`](./05_phase4_gold_annotation/README.md) | `experiments/annotation_helper.py` | How to use the interactive CLI tool to annotate the 64 gold traces in `data/marc_gold_standard_review.csv` |
| **Phase 5** | [`06_phase5_experiment1_mast_data/`](./06_phase5_experiment1_mast_data/README.md) | `experiments/experiment1/` | Dev set threshold tuning ($\theta_{2.3}, \theta_{2.4}$), test evaluation, tier ablation study, and baseline comparisons (RQ1 & RQ2) |
| **Phase 6** | [`07_phase6_experiment2_live_pipeline/`](./07_phase6_experiment2_live_pipeline/README.md) | `experiments/experiment2/` | Live 3-agent pipeline simulation, fault injection, 4 conditions, and Task Degradation Rate (TDR) metrics (RQ3) |
| **Baselines & Tests** | [`08_baselines_and_tests/`](./08_baselines_and_tests/README.md) | `src/baselines/`, `tests/` | Generic LLM Judge, Self-Verification, Blind Resampling, and the 8 automated regression tests |

---

## ⚡ Quick Start: Running Key Commands

### 1. Run All Automated Unit Tests
```bash
python -m unittest discover -s Final-Year-Project/tests
```

### 2. Inspect Any Gold Trace for Human Annotation
```bash
# View trace by ID (e.g. trace 8)
python Final-Year-Project/experiments/annotation_helper.py 8

# Or launch interactive browser
python Final-Year-Project/experiments/annotation_helper.py
```

### 3. Run Threshold Tuning on Dev Set (n=112)
```bash
python Final-Year-Project/experiments/experiment1/tune_thresholds.py
```

### 4. Run Experiment 1 Test Set Evaluation (n=113)
```bash
python Final-Year-Project/experiments/experiment1/run_detection.py
```

### 5. Run Tier Ablation Study (Tier 1 vs Tier 2 vs Full)
```bash
python Final-Year-Project/experiments/experiment1/tier_ablation.py
```

### 6. Run Experiment 2 Live Pipeline (4 Conditions × 25 Tasks)
```bash
python Final-Year-Project/experiments/experiment2/run_live_experiment.py
```

