# 01. Repository Reorganization & Environment Setup

## 1. Why Was Reorganization Necessary?

Before starting the code implementation, the project directory had several critical structural issues:
1. **Large Data in Root**: Massive dataset files (`marc_thesis_dataset.jsonl` @ 138MB, `marc_gold_standard.jsonl` @ 13MB) were sitting directly in the root workspace, risking accidental edits or commits.
2. **Scattered Scripts & Notebooks**: Data preprocessing notebooks, parsing prototypes, and LaTeX files were all in flat folders without Python package separation.
3. **No Central Configuration**: Hyperparameters (like $\theta_{2.3}=0.40$ or model paths) were hardcoded across multiple files rather than controlled from a single source of truth.
4. **No Modular Packages**: Python imports between directories were brittle without standard `__init__.py` module structures.

---

## 2. The Target Architecture Created

We organized the repository to follow modern, production-grade ML research standards:

```
Final-Year-Project/
├── config.yaml                    # Central hyperparameter & path registry
├── requirements.txt               # Dependencies with exact version specifications
├── .gitignore                     # Git exclusions for models, logs, and caches
│
├── data/                          # FROZEN datasets (Never modify directly)
│   ├── marc_thesis_dataset.jsonl  # 1,125 filtered MAST traces (Train: 900, Dev: 112, Test: 113)
│   ├── marc_gold_standard.jsonl   # 64-trace gold sample
│   └── marc_gold_standard_review.csv # Human review spreadsheet
│
├── src/                           # Production source packages
│   ├── parser/
│   │   └── trace_parser.py        # Framework-agnostic multi-agent parser
│   ├── detectors/
│   │   ├── base_detector.py       # Abstract base class & DetectionResult
│   │   ├── tier1_embedding.py     # Tier 1 cosine similarity detector
│   │   ├── tier2_entity.py        # Tier 2 entity retention coverage detector
│   │   └── tier3_llm_judge.py     # Tier 3 gated LLM judge
│   ├── correction/
│   │   └── correction_engine.py   # Mode-specific realignment templates
│   ├── baselines/
│   │   ├── generic_llm_judge.py   # RQ2 comparative baseline
│   │   ├── self_verification.py   # RQ3 baseline condition 2
│   │   └── blind_resampling.py    # RQ3 baseline condition 3
│   └── marc_monitor.py            # Master orchestrator tying all tiers together
│
├── experiments/                   # Empirical experimental runners
│   ├── annotation_helper.py       # Phase 4 interactive trace inspector
│   ├── experiment1/               # RQ1 & RQ2: Evaluation on MAST Data corpus
│   │   ├── tune_thresholds.py     # Grid search on Dev split (n=112)
│   │   ├── run_detection.py       # Detection runner on Test split (n=113)
│   │   ├── tier_ablation.py       # Tier 1 vs Tier 2 vs Full MARC ablation
│   │   ├── evaluate_detection.py  # Precision, Recall, F1, FPR, Offset, CIs
│   │   └── compare_baselines.py   # Head-to-head comparison table
│   └── experiment2/               # RQ3: Live AutoGen multi-agent simulation
│       ├── pipeline_setup.py      # 3-agent pipeline with interception hooks
│       ├── fault_injection.py     # Controlled FM-2.3/2.4/2.6 perturbations
│       ├── run_live_experiment.py # 4 conditions × 25 tasks execution
│       └── evaluate_correction.py # Task Success, TDR, and R/D Ratio metrics
│
├── notebooks/                     # Exploratory research notebooks
│   └── data_preprocessing.ipynb   # Raw HuggingFace extraction & split notebook
│
├── results/                       # Generated outputs (gitignored)
│   ├── experiment1/               # optimal_config.yaml, test_results.json, ablation_results.json
│   └── experiment2/               # experiment2_results.json
│
└── tests/                         # Automated unit & regression test suites
    ├── test_parser.py             # 3 parser test cases (including full 1,125 trace check)
    └── test_monitor.py            # 5 detection engine test cases
```

---

## 3. Configuration File (`config.yaml`) Walkthrough

[`config.yaml`](file:///c:/Users/viruna/Desktop/research/CODE/Final-Year-Project/config.yaml) is the single control center for the entire project. Whenever you want to experiment with different thresholds or models, you adjust them here:

```yaml
# Model Backbones
model:
  tier1_embedder: "all-MiniLM-L6-v2"                # Fast CPU dense embedder
  tier3_judge: "meta-llama/Meta-Llama-3-8B-Instruct" # Base LLM judge
  quantization: "4bit"                               # 4-bit for Kaggle T4 GPU

# Detection Thresholds
thresholds:
  theta_2_3: 0.40        # FM-2.3 Task Derailment cosine similarity threshold
  theta_2_4: 0.50        # FM-2.4 Information Withholding entity retention ratio
  consecutive_limit: 2   # Number of consecutive below-threshold turns before alert fires

# Experiment 1 Paths & Split Parameters
experiment1:
  dataset: "data/marc_thesis_dataset.jsonl"
  gold_standard: "data/marc_gold_standard.jsonl"
  gold_review_csv: "data/marc_gold_standard_review.csv"
  dev_split: "dev"
  test_split: "test"
  bootstrap_iterations: 1000
  random_seed: 42

# Experiment 2 Live Simulation Setup
experiment2:
  num_tasks: 25
  task_sources: ["gsm8k", "humaneval_mini"]
  conditions: ["no_monitor", "self_verify", "blind_resample", "marc_active"]
  fault_injection_rate: 0.5   # 50% of tasks receive synthetic faults
  max_correction_attempts: 1   # Maximum 1 regeneration per intercepted turn
```

---

## 4. Dependencies (`requirements.txt`) Walkthrough

[`requirements.txt`](file:///c:/Users/viruna/Desktop/research/CODE/Final-Year-Project/requirements.txt) specifies the exact libraries required:
* `sentence-transformers>=2.2.0`: Used by Tier 1 to compute 384-dimensional dense embeddings with `all-MiniLM-L6-v2`.
* `scikit-learn>=1.3.0` & `scipy>=1.10.0`: Used for computing precision, recall, F1, false positive rates, and 1,000-iteration bootstrap confidence intervals.
* `pandas` & `numpy`: High-speed vector manipulation and matrix math.
* `pyyaml`: Loads and saves `config.yaml` and `optimal_config.yaml`.
* `pyautogen>=0.2.0`: Orchestrates the multi-agent pipeline in Experiment 2.
* `transformers`, `bitsandbytes`, `accelerate`: Used on GPU environments (like Kaggle T4) to load 4-bit quantized LLaMA-3 or Qwen2.5.

