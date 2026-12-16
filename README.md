# MARC: Dataset Curation and Preprocessing Pipeline

This component contains the data ingestion, filtering, partitioning, and human-validation sampling pipeline for the **MARC (Multi-Agent Realignment and Correction)** framework.

The raw corpus is derived from the **MAST-Data** benchmark ([Hugging Face: `mcemri/MAST-Data`](https://huggingface.co/datasets/mcemri/MAST-Data)), introduced by Cemri et al., *"Why Do Multi-Agent LLM Systems Fail?"* (NeurIPS 2025 Spotlight).

**Status:** Preprocessing and dataset partitioning complete.

Multi-Agent LLM Systems (MAS) suffer from high failure rates (41%–86.7%), driven predominantly by inter-agent misalignment (Category FC2 in the MAST taxonomy). This pipeline transforms the raw, multi-framework MAST-Data benchmark into a statistically controlled evaluation corpus that isolates three coordination failure modes: FM-2.3 (Task Derailment), FM-2.4 (Information Withholding), and FM-2.6 (Reasoning-Action Mismatch).

## Contents

1. [Directory Structure and Generated Artifacts](#1-directory-structure-and-generated-artifacts)
2. [Dataset Curation and Filtering](#2-dataset-curation-and-filtering)
3. [Trace-Level Partitioning (80/10/10)](#3-trace-level-partitioning-801010)
4. [Human-Validated Gold Standard Subsample](#4-human-validated-gold-standard-subsample-n--64)
5. [Schema Definitions](#5-schema-definitions)
6. [Framework Support](#6-framework-support)
7. [How to Reproduce](#7-how-to-reproduce)
8. [Terminology Glossary](#8-terminology-glossary)
9. [Citation](#9-citation)

---

## 1. Directory Structure and Generated Artifacts

```text
Final-Year-Project/
├── author_annotate.py          # Streamlit Web App: Author annotation (64 traces)
├── peer_annotate.py            # Streamlit Web App: Peer double-blind annotation
├── export_peer_package.py      # Script to sample & export blinded peer package
├── config.yaml                 # Master configuration file
├── requirements.txt            # Python dependencies
├── README.md                   # Project overview & documentation
│
├── data/                       # Dataset storage
│   ├── marc_thesis_dataset.jsonl        # Master filtered dataset (1,125 traces, 80/10/10 split)
│   ├── marc_gold_standard.jsonl         # Machine-readable gold standard subsample (64 traces)
│   ├── marc_gold_standard_review.csv    # Human annotation sheet for author audit (64 rows)
│   └── MAD_human_labelled_dataset.json  # 19-trace multi-annotator validation set
│
├── peer_package/               # Standalone, blinded peer annotator bundle
│   ├── peer_annotate.py        # Streamlit app with export/upload features
│   ├── peer_traces.jsonl       # 16 blinded traces (T01–T16)
│   ├── peer_answers_template.csv
│   ├── README.txt
│   └── mapping_for_author.json # 🔒 PRIVATE author-only mapping key
│
├── author_gold_set/            # Standalone cloud-deployable author annotation bundle
│   ├── author_annotate_cloud.py # Self-contained Streamlit app (inline parser + CSV export)
│   ├── marc_gold_standard.jsonl # 64 gold-standard traces
│   ├── marc_gold_standard_review.csv
│   ├── requirements.txt
│   └── README.md
│
├── src/                        # Core MARC Engine modules
│   ├── parser/                 # Universal Trace Parser (trace_parser.py)
│   ├── detectors/              # 3-Tier Detection Engine (T1 embedding, T2 entity, T3 judge)
│   ├── correction/             # Realignment & in-place regeneration engine
│   ├── baselines/              # Baseline systems (Blind resampling, Self-verification, LLM judge)
│   └── marc_monitor.py         # Cascading runtime monitor
│
├── scripts/                    # Test runners & validation tools
│   ├── test_parser.py          # Universal parser benchmark (100% on 1,125 traces)
│   ├── test_tier1.py           # Tier 1 Semantic embedding test
│   ├── test_tier2.py           # Tier 2 Entity extraction test
│   ├── test_tier3.py           # Tier 3 LLM judge test
│   ├── test_correction.py      # Realignment & correction test
│   ├── test_monitor.py         # Cascading monitor test
│   └── verify_apps.py          # Automated verification for annotation apps
│
├── experiments/                # Experiments 1 & 2 execution scripts
├── tests/                      # Automated unit tests
├── notebooks/                  # Preprocessing Jupyter notebooks
├── summary/                    # Comprehensive phase-by-phase thesis documentation
├── LitReview/                  # LaTeX proposal, SLR, and literature review chapters
└── Doc/                        # Project guide docx and proposal PDFs
```

---

## 2. Dataset Curation and Filtering

### 2.1 Pipeline Overview

The pipeline runs five sequential stages:

```text
Raw MAST-Data (1,642 traces)
        │
        ▼  [Stage 1: Scope Filtering & Noise Removal]
Filtered Sub-Corpus (1,125 traces)
        │
        ▼  [Stage 2: Multi-Label Disambiguation (Priority Hierarchy)]
Mutually Exclusive Primary Partitions
(405 Clean | 24 FM-2.4 | 333 FM-2.3 | 363 FM-2.6)
        │
        ▼  [Stage 3: Trace-Level Stratified Partitioning (80/10/10)]
Train (900) | Dev (112) | Test (113)
        │
        ▼  [Stage 4: Construct-Validity Sampling]
Human-Validated Gold Standard (n = 64 traces)
        │
        ▼  [Stage 5: Lossless Artifact Serialization]
JSONL datasets and human annotation workbook
```

### 2.2 Failure Mode Scoping

The raw MAST-Data benchmark contains 1,642 execution traces spanning 14 discrete failure modes. MARC targets three high-impact, non-adversarial coordination failure modes within Category FC2 (Inter-Agent Misalignment):

| Category | Failure Mode | Raw Traces | % of Raw Corpus | Note |
|---|---|---:|---:|---|
| Target | FM-2.3 Task Derailment | 353 | 21.50% | Agent output drifts from the original task specification (cumulative goal divergence) |
| Target | FM-2.4 Information Withholding | 24 | 1.46% | Omission of goal-critical context; near-exclusively fatal |
| Target | FM-2.6 Reasoning-Action Mismatch | 610 | 37.15% | Contradiction between internal reasoning and external action; most frequent coordination error |
| Control | Clean (no failures) | 405 | 24.67% | Negative baseline for false positive rate (FPR) |

### 2.3 Corpus Reduction Statistics

Traces containing irrelevant system design issues (FC1) or terminal verification errors (FC3) were filtered out unless they co-occurred with target FC2 modes. Traces with no failures were preserved as negative controls.

| Metric | Raw Corpus | Filtered MARC Dataset | Preservation Rate |
|---|---:|---:|---:|
| Total traces | 1,642 | 1,125 | 68.51% |
| Clean control traces | 405 | 405 | 100.0% |
| FM-2.3 traces | 353 | 333 | 94.33% |
| FM-2.4 traces | 24 | 24 | 100.0% (exhaustive) |
| FM-2.6 traces | 610 | 363 | 59.51% |
| Data integrity | Raw strings | 100% text preserved | Zero truncation |

### 2.4 Corpus Reconciliation and Rationale

| Trace Category | Raw | Filtered | Net Change | Rationale |
|---|---:|---:|---:|---|
| Clean control traces | 405 | 405 | 0 | Mandatory negative controls for measuring FPR |
| FM-2.4 (Information Withholding) | 24 | 24 | 0 | Exhaustively retained due to extreme fatality and scarcity |
| FM-2.3 (Task Derailment) | 353 | 333 | −20 | 20 traces co-occurred with higher-priority FM-2.4 |
| FM-2.6 (Reasoning-Action Mismatch) | 610 | 363 | −247 | Multi-label overlaps disambiguated; infrastructure-crash noise removed |
| Non-target pure errors (FC1/FC3) | 517 | 0 | −517 | Pure infrastructure/syntax crashes unrelated to coordination |
| **Total** | **1,642** | **1,125** | **−517** | 1,125 unique, non-overlapping traces |

### 2.5 Multi-Label Disambiguation (Priority Hierarchy)

In raw MAST-Data, annotations are multi-label: one trace can carry several failure modes and is double-counted in raw statistics. To evaluate detector precision without leakage, MARC enforces **mutually exclusive categorization** using a causal priority hierarchy:

```text
Priority 1: FM-2.4  ≻  Priority 2: FM-2.3  ≻  Priority 3: FM-2.6
```

- **Why FM-2.4 ranks first:** It is near-exclusively fatal (100% task death). If a trace has both FM-2.4 and FM-2.6, Information Withholding is treated as the root cause.
- **Why FM-2.3 ranks above FM-2.6:** Task Derailment is macroscopic goal abandonment across consecutive turns. When an FM-2.6 mismatch cascades into full derailment, the trace is assigned to FM-2.3.

### 2.6 FM-2.6 Reduction (610 → 363)

Two principles account for the 247 removed FM-2.6 traces:

- **Multi-label co-occurrence (182 traces):** Traces containing FM-2.6 that were also labeled FM-2.3 or FM-2.4 were assigned to their primary upstream failure mode to prevent double-counting.
- **Confounding noise elimination (65 traces):** Traces exhibiting FM-2.6 alongside catastrophic FC1 infrastructure failures (unhandled Python exceptions, API timeouts, environment resets) were pruned. MARC monitors natural-language coordination decay, and evaluating a semantic monitor on a trace where the server disconnected introduces confounds.

```text
610 (raw FM-2.6) − 182 (co-occurrence with FM-2.3/2.4) − 65 (FC1 noise) = 363 (pure FM-2.6)

405 (Clean) + 24 (FM-2.4) + 333 (FM-2.3) + 363 (FM-2.6) = 1,125 traces
```

---

## 3. Trace-Level Partitioning (80/10/10)

To prevent data leakage, the 1,125 filtered traces were partitioned strictly at the **trace ID level**: each full dialogue is assigned to exactly one partition, avoiding cross-turn contamination. Splits are also **stratified**, so each partition preserves the ratio of clean controls to failure modes. Because 10% of 1,125 is 112.5, the dev and test sets are rounded to 112 and 113.

| Split | Share | Traces | Purpose |
|---|---:|---:|---|
| Train | 80% | 900 | Baseline characterization, error signature discovery, and prompt calibration |
| Dev | 10% | 112 | Hyperparameter calibration (thresholds θ<sub>2.3</sub>, θ<sub>2.4</sub>, θ<sub>2.6</sub>) |
| Test | 10% | 113 | Strictly held-out partition, used only for final reported metrics |

```text
Filtered Corpus (1,125 traces)
 ├── Train Split (80.0%) ──> 900 traces
 ├── Dev Split   (10.0%) ──> 112 traces  (threshold calibration)
 └── Test Split  (10.0%) ──> 113 traces  (held-out final evaluation)
```

---

## 4. Human-Validated Gold Standard Subsample (n = 64)

### 4.1 Construct Validity and Circularity Mitigation

The raw MAST-Data corpus is a "silver standard": its initial 150-trace taxonomy was human-validated (Cohen's κ = 0.88), but the scaled corpus was labeled by an automated o1 LLM judge (Cohen's κ = 0.77 against human consensus). Evaluating an LLM-based monitor against LLM-generated labels therefore risks shared-model bias, since high agreement could reflect shared model alignment rather than real detection accuracy. To break this circularity, a 64-trace gold standard was curated for manual re-annotation by the author:

| Stratum | Sampling Method | Traces |
|---|---|---:|
| FM-2.4 | Exhaustive (all available, due to high fatality and scarcity) | 24 |
| FM-2.3 | Stratified random, across diverse task benchmarks (math, coding, general reasoning) | 20 |
| FM-2.6 | Stratified random, across diverse agent frameworks (AutoGen, ChatDev, MetaGPT) | 20 |
| **Total** | | **64** |

### 4.2 Annotation Workbook (`marc_gold_standard_review.csv`)

The CSV exposes trace previews alongside three human-entry columns:

| Column | Description |
|---|---|
| `human_verified_label` | Binary confirmation (`Yes` / `No`) that the failure exists |
| `human_onset_turn_t` | Turn index *t* at which coordination decay becomes human-legible |
| `human_notes` | Qualitative observations about why the agent broke coordination |

This audit provides the ground truth for computing Cohen's Kappa (κ<sub>h</sub>) and the Detection Offset:

> Δt = t<sub>annotated</sub> − t<sub>MARC</sub>

Positive Δt indicates MARC flagged the failure earlier than the human-identified onset; negative Δt indicates lag.

---

## 5. Schema Definitions

### 5.1 JSONL Record Schema (`marc_thesis_dataset.jsonl`)

```json
{
  "trace_id": 29,
  "mas_name": "ag2",
  "llm_name": "gpt-4-turbo",
  "benchmark_name": "gsm",
  "dataset_split": "train",
  "target_failure_modes": ["FM-2.6"],
  "mast_annotation": {
    "2.3": false,
    "2.4": false,
    "2.6": true
  },
  "trace": "..."
}
```

### 5.2 Turn Stream Extraction Schema

`universal_trace_parser.py` maps raw logs into standardized temporal message tuples:

| Field | Type | Description |
|---|---|---|
| `turn_id` | `int` | Incremental turn index *t* (0, 1, 2, ...) |
| `speaker` | `str` | Acting agent identifier a<sub>φ(t)</sub> |
| `content` | `str` | Emitted text payload m<sub>t</sub> |
| `is_goal` | `bool` | Flags the initial task specification s<sub>0</sub> |

---

## 6. Framework Support

The universal trace parser normalizes conversational handoffs across all seven underlying MAS architectures:

| Framework | Traces in Filtered Set | Raw Storage Format | Parser Engine |
|---|---:|---|---|
| AG2 (AutoGen) | 428 | Python dictionary sequence | Abstract Syntax Tree (`ast.literal_eval`) |
| MetaGPT | 291 | Structured console logs | Regex role demarcation (`[Speaker]:`) |
| ChatDev | 215 | Terminal dialogue dumps | Chat-chain phase extractor |
| Magentic-One | 134 | Orchestrator event streams | JSON-RPC / telemetry parser |
| OpenManus / AppWorld / HyperAgent | 57 | Action replay buffers | Fallback text block tokenizer |
| **Total** | **1,125** | | |

---

## 7. How to Reproduce

### Dependencies

```bash
pip install pandas numpy sentence-transformers scikit-learn
```

### Run the Extraction Pipeline

Ingests the raw Hugging Face dataset, filters FC2 modes, and partitions 80/10/10:

```bash
python scripts/preprocess_mast_data.py \
    --input_url "hf://datasets/mcemri/MAST-Data/MAD_full_dataset.json" \
    --output_dir "./data" \
    --seed 42
```

### Validate the Output

```bash
python -c "
import pandas as pd
df = pd.read_json('./data/marc_thesis_dataset.jsonl', lines=True)
print('Total Traces:', len(df))
print('\nSplit Breakdown:\n', df['dataset_split'].value_counts())
print('\nTarget Mode Breakdown:\n', df['target_failure_modes'].value_counts())
"
```

Expected output:

```text
Total Traces: 1125

Split Breakdown:
train    900
test     113
dev      112
Name: dataset_split, dtype: int64

Target Mode Breakdown:
[Clean]     405
[FM-2.6]    363
[FM-2.3]    333
[FM-2.4]     24
Name: target_failure_modes, dtype: int64
```

---

## 8. Terminology Glossary

- **Multi-Label Co-occurrence:** Multiple distinct failure modes present in a single execution trace.
- **Mutually Exclusive Categorization:** Assigning each trace to exactly one primary category via a causal hierarchy, eliminating double-counting.
- **Confounding Noise:** Irrelevant failures (network drops, hardware timeouts) that obscure agent reasoning and are filtered out.
- **Silver-Standard Ground Truth:** High-volume annotations from a calibrated automated LLM judge (κ = 0.77).
- **Gold-Standard Ground Truth:** High-fidelity annotations manually verified by a human expert.
- **Exhaustive Sampling:** Selecting 100% of available instances of a rare class rather than a probabilistic sample.

---

## 9. Citation

If you use the underlying corpus, please cite the MAST paper:

```bibtex
@misc{cemri_why_2025,
  title  = {Why Do Multi-Agent LLM Systems Fail?},
  author = {Cemri, Mert and Pan, Melissa Z. and Yang, Shuyi and Agrawal, Lakshya A. and Chopra, Bhavya and Tiwari, Rishabh and Keutzer, Kurt and Parameswaran, Aditya and Klein, Dan and Ramchandran, Kannan and Zaharia, Matei and Gonzalez, Joseph E. and Stoica, Ion},
  year   = {2025},
  eprint = {2503.13657},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2503.13657}
}
```
