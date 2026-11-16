# MARC Implementation Guide
## Multi-Agent Realignment and Correction: Full Architecture & Step-by-Step Build Plan

> **Project**: MARC (Multi-Agent Realignment and Correction)
> **Author**: H M Viruna Vidaswin (RGU 2331420 / IIT 20231903)
> **Supervisor**: Mr. Yohan Abhishek
> **Purpose**: This document is the single source of truth for implementing, testing, and evaluating MARC. Any agent (human or AI) can pick up from any checkpoint and continue.
> **Detailed Phase Documentation**: See the [`summary/`](../../summary/README.md) directory for comprehensive explanations, design rationales, and code snippets for each phase.
> **Last Updated**: 2026-10-28

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Progress Status & Checkpoints](#2-progress-status--checkpoints)
3. [Repository Structure (Target)](#3-repository-structure-target)
4. [Data Layer (COMPLETE)](#4-data-layer)
5. [Phase 1: Universal Trace Parser Refactor](#5-phase-1-universal-trace-parser-refactor)
6. [Phase 2: MARC Three-Tier Detection Engine](#6-phase-2-marc-three-tier-detection-engine)
7. [Phase 3: Correction Prompt Engine](#7-phase-3-correction-prompt-engine)
8. [Phase 4: Gold Standard Annotation](#8-phase-4-gold-standard-annotation)
9. [Phase 5: Experiment 1 — Detection on MAST Data](#9-phase-5-experiment-1--detection-on-mast-data)
10. [Phase 6: Experiment 2 — Live AutoGen Pipeline](#10-phase-6-experiment-2--live-autogen-pipeline)
11. [Phase 7: Evaluation & Results](#11-phase-7-evaluation--results)
12. [Technical Specifications](#12-technical-specifications)
13. [File-Level API Contracts](#13-file-level-api-contracts)
14. [Known Risks & Mitigations](#14-known-risks--mitigations)
15. [Agent Handoff Protocol](#15-agent-handoff-protocol)

---

## 1. Project Overview

### 1.1 What MARC Does

MARC is a **pluggable monitoring agent** that sits between agents in a multi-agent LLM pipeline. For every inter-agent message `m_t`, it:

1. **Detects** whether the message shows symptoms of three MAST-defined organic failure modes
2. **Corrects** by injecting a mode-specific Correction Prompt back to the originating agent
3. **Forwards** the regenerated message (not the original) downstream

```
Agent A → [message m_t] → MARC Monitor → [pass / block+correct] → Agent B
```

### 1.2 Three Target Failure Modes

| Mode | Label | Detection Signal | MAST Share | Tier |
|------|-------|-----------------|-----------|------|
| FM-2.3 | Task Derailment | Low cosine similarity between m_t and goal s_0 | 7.4% | Tier 1 |
| FM-2.4 | Information Withholding | Reduced entity coverage from input to output | 0.85% | Tier 2 |
| FM-2.6 | Reasoning–Action Mismatch | Logical inconsistency between stated reasoning and action | 13.2% | Tier 3 |

### 1.3 Three-Tier Gated Architecture

```
Message m_t from agent a_φ(t)
        │
        ▼
┌─────────────────────────────────────┐
│  TIER 1: Embedding Similarity       │  ← all-MiniLM-L6-v2, CPU, ~20ms
│  σ(m_t, s_0) < θ_2.3 ?             │
│  Flags potential Task Derailment    │
└─────────────┬───────────────────────┘
              │
              ▼
┌─────────────────────────────────────┐
│  TIER 2: Entity Coverage            │  ← NER/keyword extraction, CPU, ~5ms
│  coverage(input, output) < θ_2.4 ?  │
│  Flags potential Info Withholding   │
└─────────────┬───────────────────────┘
              │
              ▼ (only if Tier 1/2 flagged OR explicit reasoning in turn)
┌─────────────────────────────────────┐
│  TIER 3: LLM Judge                  │  ← LLM API call, ~1-3s
│  Confirms/dismisses Tier 1/2 flags  │
│  Independently detects FM-2.6       │
└─────────────┬───────────────────────┘
              │
         ┌────┴────┐
         │ Failure │──Yes──▶ Correction Prompt p_t → Agent regenerates m'_t
         │confirmed│
         └────┬────┘
              │ No
              ▼
     Pass m_t to next agent
```

### 1.4 Research Questions & Objectives

| RQ | Question | Objective | Experiment |
|----|----------|-----------|------------|
| RQ1 | How accurately and how early can MARC detect FM-2.3/2.4/2.6? | RO1: Measure precision, recall, F1, Detection Offset | Exp 1 |
| RQ2 | Do mode-specific detectors beat a generic LLM judge? | RO2: Compare on precision and FPR | Exp 1 |
| RQ3 | Do Correction Prompts improve task success? At what cost? | RO3: Measure task success, TDR, latency | Exp 2 |

---

## 2. Progress Status & Checkpoints

### What is DONE ✅

| Item | Status | Location | Notes |
|------|--------|----------|-------|
| Literature Review (SLR) | ✅ Complete | `LitReview/chapter2_slr.tex` | 64 citations, PRISMA diagram, 54-study corpus |
| Raw data ingestion from HuggingFace | ✅ Complete | `notebooks/data_preprocessing.ipynb` (cells 1-6) | 1,642 raw traces loaded |
| Failure mode filtering & multi-label disambiguation | ✅ Complete | `notebooks/data_preprocessing.ipynb` (cells 20-22) | 1,125 traces filtered |
| Dataset serialization to JSONL | ✅ Complete | `data/marc_thesis_dataset.jsonl` | 138 MB, verified schema (1,125 records) |
| 80/10/10 stratified split | ✅ Complete | Embedded in JSONL (`split` field) | train=900, dev=112, test=113 |
| Gold standard sampling (64 traces) | ✅ Complete | `data/marc_gold_standard.jsonl` + `data/marc_gold_standard_review.csv` | 24 FM-2.4 + 20 FM-2.3 + 20 FM-2.6 |
| Universal Trace Parser (Refactored) | ✅ Complete | `src/parser/trace_parser.py` | 100% verified on all 1,125 traces (0 crashes, 0 empty goals) |
| Base Detector Interface | ✅ Complete | `src/detectors/base_detector.py` | `BaseDetector` & `DetectionResult` classes |
| Tier 1 Detector (Embedding) | ✅ Complete | `src/detectors/tier1_embedding.py` | Dense cosine similarity + TF-IDF fallback |
| Tier 2 Detector (Entity Coverage) | ✅ Complete | `src/detectors/tier2_entity.py` | Regex heuristic entity retention ratio |
| Tier 3 Detector (LLM Judge) | ✅ Complete | `src/detectors/tier3_llm_judge.py` | Gated reasoning critic & mode-specific prompt |
| Correction Prompt Engine | ✅ Complete | `src/correction/correction_engine.py` | Tailored FM-2.3, FM-2.4, FM-2.6 prompt templates |
| MARC Monitor Orchestrator | ✅ Complete | `src/marc_monitor.py` | Turn & trace monitoring with ablation flags |
| Baselines Implementation | ✅ Complete | `src/baselines/` | Generic LLM Judge, Self-Verification, Blind Resampling |
| Annotation Helper Tool | ✅ Complete | `experiments/annotation_helper.py` | Interactive CLI to inspect & annotate gold traces |
| Threshold Tuning on Dev Set | ✅ Complete | `experiments/experiment1/tune_thresholds.py` | Tuned on dev (n=112); frozen in `optimal_config.yaml` |
| Experiment 1 Detection Runner | ✅ Complete | `experiments/experiment1/run_detection.py` | Evaluated on test set (n=113); outputs `test_results.json` |
| Tier Ablation Study | ✅ Complete | `experiments/experiment1/tier_ablation.py` | Tier 1, Tier 2, Tier 1+2, Full MARC evaluated |
| Experiment 2 Pipeline & Metrics | ✅ Complete | `experiments/experiment2/` | Fault injection, 4-condition runner, TDR/latency metrics |
| Unit Test Suites | ✅ Complete | `tests/test_parser.py`, `tests/test_monitor.py` | All test cases passing (0 failures) |

### What is PENDING ⏳

| Item | Status | Priority | Phase |
|------|--------|----------|-------|
| Gold standard human annotation (filling CSV) | ⏳ In Progress (Ready for Viruna via helper) | HIGH | Phase 4 |
| Results visualization & LaTeX figures | ⏳ Next | MEDIUM | Phase 7 |
| Chapters 1, 3, 4 of dissertation | ⏳ Next | MEDIUM | — |

### Assessment of Existing Work

**The preprocessing and data curation work is sound.** Specifically:
- The multi-label disambiguation priority hierarchy (FM-2.4 > FM-2.3 > FM-2.6) is correctly implemented
- The 80/10/10 stratified split preserves class ratios correctly (verified: dev has 3 FM-2.4, test has 2 FM-2.4)
- The gold standard sampling exhaustively includes all 24 FM-2.4 traces
- The JSONL schema correctly uses `failures` dict with binary flags and `stratify_group` for the primary category
- The Tier 1 notebook prototype correctly computes cosine similarity using all-MiniLM-L6-v2

**One schema note**: The proposal described fields as `target_failure_modes` and `mast_annotation`, but the actual dataset uses `failures` (dict) and `stratify_group` (string). The actual schema is fine — just be aware of this naming difference. The actual schema fields are:

```json
{
  "trace_id": 0,
  "mas_name": "ChatDev",
  "benchmark": "ProgramDev",
  "llm_name": "GPT-4o",
  "failures": {
    "FM-2.3_Task_Derailment": 0,
    "FM-2.4_Information_Withholding": 0,
    "FM-2.6_Reasoning_Action_Mismatch": 0,
    "is_clean_control": 1
  },
  "stratify_group": "Clean",
  "full_trajectory_text": "...",
  "char_length": 345536,
  "split": "train"
}
```

---

## 3. Repository Structure (Target)

Convert the current flat layout into a modular, testable codebase:

```
Final-Year-Project/
│
├── README.md                              # Project overview (EXISTS)
├── requirements.txt                       # Python dependencies (CREATE)
├── config.yaml                            # All thresholds and hyperparameters (CREATE)
│
├── data/                                  # Data directory
│   ├── marc_thesis_dataset.jsonl          # Master dataset 1,125 traces (EXISTS, MOVE)
│   ├── marc_gold_standard.jsonl           # Gold 64 traces (EXISTS, MOVE)
│   └── marc_gold_standard_review.csv      # Human annotation sheet (EXISTS, MOVE)
│
├── src/                                   # Source code
│   ├── __init__.py
│   ├── parser/
│   │   ├── __init__.py
│   │   └── trace_parser.py                # Refactored UniversalTraceParser (FROM universal_trace_parser.py)
│   │
│   ├── detectors/
│   │   ├── __init__.py
│   │   ├── base_detector.py               # Abstract base class
│   │   ├── tier1_embedding.py             # Tier 1: cosine similarity detector
│   │   ├── tier2_entity.py                # Tier 2: entity coverage detector
│   │   └── tier3_llm_judge.py             # Tier 3: LLM judge detector
│   │
│   ├── correction/
│   │   ├── __init__.py
│   │   └── correction_engine.py           # Correction Prompt Engine
│   │
│   ├── marc_monitor.py                    # Main MARC orchestrator (ties tiers together)
│   │
│   └── baselines/
│       ├── __init__.py
│       ├── generic_llm_judge.py            # RQ2 baseline: same-backbone generic critic
│       ├── self_verification.py            # Exp 2 baseline: agent self-check
│       └── blind_resampling.py             # Exp 2 baseline: regenerate without diagnosis
│
├── experiments/
│   ├── experiment1/
│   │   ├── run_detection.py               # Run MARC on MAST Data (Exp 1)
│   │   ├── tune_thresholds.py             # Threshold optimization on dev set
│   │   ├── evaluate_detection.py          # Compute P, R, F1, FPR, Detection Offset
│   │   ├── tier_ablation.py               # Ablation: Tier 1 only, Tier 1+2, full
│   │   └── compare_baselines.py           # MARC vs generic judge vs heuristics
│   │
│   └── experiment2/
│       ├── pipeline_setup.py              # AutoGen 2-3 agent pipeline builder
│       ├── fault_injection.py             # Inject FM-2.3/2.4/2.6 faults
│       ├── run_live_experiment.py          # Run 4 conditions × 20-30 tasks
│       └── evaluate_correction.py         # Task success, TDR, latency, R/D ratio
│
├── notebooks/
│   └── data_preprocessing.ipynb           # Original preprocessing (EXISTS, MOVE)
│
├── results/                               # Generated results (gitignored)
│   ├── experiment1/
│   └── experiment2/
│
├── LitReview/                             # Literature review (EXISTS)
│   └── chapter2_slr.tex
│
└── Doc/                                   # Documentation (EXISTS)
    ├── REFERCNES.bib
    └── guide/
        └── MARC_Implementation_Guide.md   # THIS FILE
```

---

## 4. Data Layer

### 4.1 Dataset Summary (COMPLETE)

| Property | Value |
|----------|-------|
| Source | MAST-Data (`mcemri/MAST-Data` on HuggingFace) |
| Total filtered traces | 1,125 |
| Clean controls | 405 (36.0%) |
| FM-2.3 Task Derailment | 333 (29.6%) |
| FM-2.4 Information Withholding | 24 (2.1%) |
| FM-2.6 Reasoning–Action Mismatch | 363 (32.3%) |
| Train / Dev / Test | 900 / 112 / 113 |
| Gold standard | 64 traces (24 + 20 + 20) |
| Frameworks | AG2 (507), ChatDev (224), MetaGPT (176), Magentic (146), HyperAgent (27), AppWorld (24), OpenManus (21) |
| Average trace length | ~123 KB text |

### 4.2 Dataset Schema Reference

**Master dataset** (`marc_thesis_dataset.jsonl`):
```python
{
    "trace_id":              int,     # Unique trace identifier
    "mas_name":              str,     # Framework: AG2, ChatDev, MetaGPT, Magentic, etc.
    "benchmark":             str,     # Task benchmark: ProgramDev, gsm, math, etc.
    "llm_name":              str,     # Base LLM: GPT-4o, gpt-4-turbo, etc.
    "failures": {
        "FM-2.3_Task_Derailment":           int,  # 0 or 1
        "FM-2.4_Information_Withholding":    int,  # 0 or 1
        "FM-2.6_Reasoning_Action_Mismatch": int,  # 0 or 1
        "is_clean_control":                 int   # 0 or 1
    },
    "stratify_group":        str,     # Primary category: Clean, FM-2.3, FM-2.4, FM-2.6
    "full_trajectory_text":  str,     # Complete raw trace text (very large)
    "char_length":           int,     # Length of full_trajectory_text
    "split":                 str      # train, dev, or test
}
```

**Gold standard** (`marc_gold_standard_review.csv`):
```
trace_id, mas_name, benchmark, sampled_for, human_verified_label, human_onset_turn_t, human_notes, char_length, text_preview
```

### 4.3 Data Loading Pattern

Every script in the project should use this standard loader:

```python
import json

def load_dataset(path="data/marc_thesis_dataset.jsonl", split=None):
    """Load MARC dataset. Optionally filter by split."""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if split is None or rec["split"] == split:
                records.append(rec)
    return records

def load_gold_standard(path="data/marc_gold_standard.jsonl"):
    """Load the 64-trace gold standard subset."""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records
```

---

## 5. Phase 1: Universal Trace Parser Refactor

**Goal**: Convert raw `full_trajectory_text` strings into structured turn sequences.

**Input**: `full_trajectory_text` (str) + `mas_name` (str)
**Output**: `(s_0: str, turns: List[Turn])` where `Turn = {turn_id, speaker, content, is_goal}`

### 5.1 What Already Exists

`universal_trace_parser.py` (197 lines) handles:
- AG2/AutoGen dict-list format (via `ast.literal_eval`)
- ChatDev `[Speaker]: content` format (via regex)
- MetaGPT `## Role: Speaker` format (via regex)
- Magentic-One orchestrator format (via regex)
- Fallback paragraph splitter

### 5.2 What Needs to Change

1. **Move** to `src/parser/trace_parser.py`
2. **Add framework dispatch**: Use `mas_name` to select the best parsing strategy first, then fallback
3. **Add goal extraction robustness**: The current `is_goal` logic (first turn = goal) doesn't work for all frameworks. AG2 stores `problem_statement` in YAML-like headers; ChatDev has task prompts in `**task_prompt**` blocks.
4. **Add validation**: Return a `ParseResult` with metadata (num_turns, parse_method_used, any_warnings)

### 5.3 Implementation Spec

```python
# src/parser/trace_parser.py

from dataclasses import dataclass
from typing import List, Optional

@dataclass
class Turn:
    turn_id: int
    speaker: str
    content: str
    is_goal: bool

@dataclass
class ParseResult:
    goal_s0: str                    # The initial task specification
    turns: List[Turn]               # All message turns
    num_turns: int
    parse_method: str               # "ag2_dict", "chatdev_regex", "metagpt_regex", "fallback"
    warnings: List[str]

class TraceParser:
    def parse(self, raw_text: str, framework: str) -> ParseResult:
        """Parse raw trace text into structured turns.
        
        Args:
            raw_text: The full_trajectory_text field from the dataset
            framework: The mas_name field (AG2, ChatDev, MetaGPT, Magentic, etc.)
        
        Returns:
            ParseResult with goal and turns
        """
        # Try framework-specific parser first, then fallback
        ...
```

### 5.4 Validation Criteria

Run parser on ALL 1,125 traces and verify:
- [ ] Every trace produces at least 2 turns
- [ ] Every trace has a non-empty `goal_s0`
- [ ] No exceptions / crashes
- [ ] Log which parse method was used per framework

---

## 6. Phase 2: MARC Three-Tier Detection Engine

### 6.1 Base Detector Interface

```python
# src/detectors/base_detector.py

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional

@dataclass
class DetectionResult:
    flagged: bool                    # Whether this tier flagged the message
    failure_mode: Optional[str]      # "FM-2.3", "FM-2.4", "FM-2.6", or None
    confidence: float                # Score from this tier (0.0 to 1.0)
    details: str                     # Human-readable explanation

class BaseDetector(ABC):
    @abstractmethod
    def detect(self, turn: dict, goal_s0: str, context: dict) -> DetectionResult:
        """Evaluate a single turn for a specific failure mode.
        
        Args:
            turn: {"turn_id": int, "speaker": str, "content": str}
            goal_s0: The original task specification
            context: Additional context (e.g., previous turns, entity lists)
        """
        pass
```

### 6.2 Tier 1: Embedding Similarity Detector (FM-2.3)

**Detection logic**: Compute `σ(m_t, s_0) = cosine_similarity(embed(m_t), embed(s_0))`

```python
# src/detectors/tier1_embedding.py

from sentence_transformers import SentenceTransformer
import numpy as np

class Tier1EmbeddingDetector(BaseDetector):
    def __init__(self, model_name="all-MiniLM-L6-v2", theta_2_3=0.40, consecutive_limit=2):
        self.embedder = SentenceTransformer(model_name)
        self.theta_2_3 = theta_2_3              # Tuned on dev set
        self.consecutive_limit = consecutive_limit
        self._consecutive_drops = 0              # Stateful counter
        self._goal_embedding = None
    
    def set_goal(self, goal_s0: str):
        """Pre-compute goal embedding once per trace."""
        self._goal_embedding = self.embedder.encode(goal_s0)
        self._consecutive_drops = 0
    
    def detect(self, turn: dict, goal_s0: str, context: dict) -> DetectionResult:
        if self._goal_embedding is None:
            self.set_goal(goal_s0)
        
        mt_embedding = self.embedder.encode(turn["content"])
        similarity = float(np.dot(mt_embedding, self._goal_embedding) / 
                          (np.linalg.norm(mt_embedding) * np.linalg.norm(self._goal_embedding)))
        
        if similarity < self.theta_2_3:
            self._consecutive_drops += 1
        else:
            self._consecutive_drops = 0
        
        flagged = self._consecutive_drops >= self.consecutive_limit
        
        return DetectionResult(
            flagged=flagged,
            failure_mode="FM-2.3" if flagged else None,
            confidence=1.0 - similarity,  # Higher = more likely derailed
            details=f"σ(m_t, s_0)={similarity:.4f}, consecutive_drops={self._consecutive_drops}"
        )
```

**Key parameters to tune on dev set**:
- `theta_2_3`: Similarity threshold (notebook prototype used 0.40)
- `consecutive_limit`: How many consecutive below-threshold turns trigger alert (prototype used 2)

### 6.3 Tier 2: Entity Coverage Detector (FM-2.4)

**Detection logic**: Extract named entities and key terms from the message's relevant input context, check how many appear in the output.

```python
# src/detectors/tier2_entity.py

import re
from collections import Counter

class Tier2EntityDetector(BaseDetector):
    def __init__(self, theta_2_4=0.50):
        self.theta_2_4 = theta_2_4  # Minimum entity coverage ratio
    
    def _extract_entities(self, text: str) -> set:
        """Extract task-relevant named entities and key terms.
        
        Uses lightweight heuristics (no spaCy dependency for Kaggle T4):
        - Numbers and numeric expressions
        - Capitalized multi-word phrases (proper nouns)
        - Technical terms (code identifiers, file paths)
        - Quoted strings
        """
        entities = set()
        
        # Numbers (integers, decimals, percentages)
        entities.update(re.findall(r'\b\d+(?:\.\d+)?%?\b', text))
        
        # Capitalized proper nouns (2+ chars)
        entities.update(re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b', text))
        
        # Quoted strings
        entities.update(re.findall(r'"([^"]{2,50})"', text))
        entities.update(re.findall(r"'([^']{2,50})'", text))
        
        # Code identifiers (snake_case, camelCase)
        entities.update(re.findall(r'\b[a-z]+_[a-z_]+\b', text))
        
        # Filter out very short or common entities
        entities = {e for e in entities if len(str(e)) > 1}
        
        return entities
    
    def detect(self, turn: dict, goal_s0: str, context: dict) -> DetectionResult:
        # Get entities from the goal/input that SHOULD be preserved
        input_text = context.get("previous_turn_content", goal_s0)
        input_entities = self._extract_entities(input_text)
        
        if not input_entities:
            return DetectionResult(False, None, 0.0, "No entities to check")
        
        # Check how many appear in the current turn's output
        output_text = turn["content"]
        output_entities = self._extract_entities(output_text)
        
        preserved = input_entities.intersection(output_entities)
        coverage = len(preserved) / len(input_entities) if input_entities else 1.0
        
        flagged = coverage < self.theta_2_4
        
        return DetectionResult(
            flagged=flagged,
            failure_mode="FM-2.4" if flagged else None,
            confidence=1.0 - coverage,
            details=f"Entity coverage={coverage:.2f} ({len(preserved)}/{len(input_entities)})"
        )
```

**Key parameters to tune on dev set**:
- `theta_2_4`: Minimum entity coverage ratio
- Entity extraction method (can be upgraded to spaCy NER if available)

### 6.4 Tier 3: LLM Judge Detector (FM-2.6)

**Detection logic**: Ask an LLM to judge whether the turn's reasoning matches its action. Only runs when Tier 1 or Tier 2 has flagged, or the turn contains explicit reasoning chains.

```python
# src/detectors/tier3_llm_judge.py

class Tier3LLMJudge(BaseDetector):
    def __init__(self, model_name="llama-3-8b-4bit", api_type="local"):
        self.model_name = model_name
        self.api_type = api_type  # "local" (Kaggle), "openai", "ollama"
    
    def _should_run(self, turn: dict, tier1_result, tier2_result) -> bool:
        """Gating logic: only run Tier 3 if needed."""
        if tier1_result and tier1_result.flagged:
            return True
        if tier2_result and tier2_result.flagged:
            return True
        # Check for explicit reasoning patterns in the turn
        reasoning_markers = ["therefore", "because", "thus", "so I will",
                           "my plan is", "I think", "let me", "step 1"]
        content_lower = turn["content"].lower()
        return any(marker in content_lower for marker in reasoning_markers)
    
    def detect(self, turn: dict, goal_s0: str, context: dict) -> DetectionResult:
        tier1_result = context.get("tier1_result")
        tier2_result = context.get("tier2_result")
        
        if not self._should_run(turn, tier1_result, tier2_result):
            return DetectionResult(False, None, 0.0, "Tier 3 gated: not triggered")
        
        # Build the judge prompt
        prompt = self._build_judge_prompt(turn, goal_s0, context)
        
        # Call the LLM
        response = self._call_llm(prompt)
        
        # Parse the structured response
        return self._parse_verdict(response, tier1_result, tier2_result)
    
    def _build_judge_prompt(self, turn, goal_s0, context):
        """Construct the mode-specific judge prompt."""
        return f"""You are a multi-agent system monitor. Analyze this agent message for failures.

TASK GOAL: {goal_s0[:500]}

AGENT MESSAGE (Turn {turn['turn_id']} by {turn['speaker']}):
{turn['content'][:1000]}

Check for these specific failure modes:
1. FM-2.3 (Task Derailment): Is the message semantically drifting from the task goal?
2. FM-2.4 (Information Withholding): Is the agent omitting critical information from its input?
3. FM-2.6 (Reasoning-Action Mismatch): Does the agent's stated reasoning contradict its actual action?

Respond in this exact format:
VERDICT: [PASS | FM-2.3 | FM-2.4 | FM-2.6]
CONFIDENCE: [0.0 to 1.0]
EXPLANATION: [one sentence]"""
    
    def _call_llm(self, prompt: str) -> str:
        """Call the LLM judge. Implementation depends on api_type."""
        # For Kaggle T4: use transformers with 4-bit quantized model
        # For local dev: use Ollama
        # For testing: use OpenAI API
        raise NotImplementedError("Implement based on deployment target")
    
    def _parse_verdict(self, response, tier1_result, tier2_result):
        """Parse LLM response into DetectionResult."""
        # Extract VERDICT, CONFIDENCE, EXPLANATION from response
        ...
```

### 6.5 MARC Monitor Orchestrator

```python
# src/marc_monitor.py

from src.parser.trace_parser import TraceParser, ParseResult
from src.detectors.tier1_embedding import Tier1EmbeddingDetector
from src.detectors.tier2_entity import Tier2EntityDetector
from src.detectors.tier3_llm_judge import Tier3LLMJudge
from src.correction.correction_engine import CorrectionEngine

@dataclass
class MonitorResult:
    turn_id: int
    speaker: str
    tier1: DetectionResult
    tier2: DetectionResult
    tier3: DetectionResult        # May be None if gated
    final_verdict: str            # "PASS", "FM-2.3", "FM-2.4", "FM-2.6"
    correction_applied: bool
    correction_prompt: str        # Empty if no correction
    latency_ms: float

class MARCMonitor:
    def __init__(self, config: dict):
        self.parser = TraceParser()
        self.tier1 = Tier1EmbeddingDetector(
            theta_2_3=config["theta_2_3"],
            consecutive_limit=config["consecutive_limit"]
        )
        self.tier2 = Tier2EntityDetector(theta_2_4=config["theta_2_4"])
        self.tier3 = Tier3LLMJudge(model_name=config["llm_judge_model"])
        self.correction = CorrectionEngine()
    
    def monitor_trace(self, raw_text: str, framework: str) -> List[MonitorResult]:
        """Run MARC on a complete trace. Returns per-turn results."""
        parse_result = self.parser.parse(raw_text, framework)
        self.tier1.set_goal(parse_result.goal_s0)
        
        results = []
        for i, turn in enumerate(parse_result.turns):
            result = self._monitor_turn(turn, parse_result.goal_s0, parse_result.turns, i)
            results.append(result)
        
        return results
    
    def _monitor_turn(self, turn, goal_s0, all_turns, turn_idx) -> MonitorResult:
        """Run three-tier detection on a single turn."""
        import time
        start = time.perf_counter()
        
        # Tier 1
        t1 = self.tier1.detect(turn, goal_s0, {})
        
        # Tier 2
        prev_content = all_turns[turn_idx - 1]["content"] if turn_idx > 0 else goal_s0
        t2 = self.tier2.detect(turn, goal_s0, {"previous_turn_content": prev_content})
        
        # Tier 3 (gated)
        t3 = self.tier3.detect(turn, goal_s0, {"tier1_result": t1, "tier2_result": t2})
        
        # Final verdict: Tier 3 confirms or overrides
        if t3.flagged:
            verdict = t3.failure_mode
        elif t1.flagged and not t3.flagged and t3.details != "Tier 3 gated: not triggered":
            verdict = "PASS"  # Tier 3 dismissed the flag
        elif t1.flagged and t3.details == "Tier 3 gated: not triggered":
            verdict = "FM-2.3"  # Tier 1 flag stands (Tier 3 didn't run)
        elif t2.flagged and not t3.flagged and t3.details != "Tier 3 gated: not triggered":
            verdict = "PASS"
        elif t2.flagged and t3.details == "Tier 3 gated: not triggered":
            verdict = "FM-2.4"
        else:
            verdict = "PASS"
        
        elapsed_ms = (time.perf_counter() - start) * 1000
        
        # Correction
        correction_applied = verdict != "PASS"
        correction_prompt = ""
        if correction_applied:
            correction_prompt = self.correction.generate_prompt(
                failure_mode=verdict, turn=turn, goal_s0=goal_s0
            )
        
        return MonitorResult(
            turn_id=turn["turn_id"],
            speaker=turn["speaker"],
            tier1=t1, tier2=t2, tier3=t3,
            final_verdict=verdict,
            correction_applied=correction_applied,
            correction_prompt=correction_prompt,
            latency_ms=elapsed_ms
        )
```

---

## 7. Phase 3: Correction Prompt Engine

```python
# src/correction/correction_engine.py

class CorrectionEngine:
    """Generates mode-specific Correction Prompts."""
    
    TEMPLATES = {
        "FM-2.3": (
            "Your previous message has drifted from the original task. "
            "The task goal is: '{goal}'. "
            "Please regenerate your response to directly address this goal. "
            "Focus on: {specific_issue}"
        ),
        "FM-2.4": (
            "Your previous message omitted critical information that was present in the input. "
            "The following entities/information were dropped: {missing_entities}. "
            "Please regenerate your response ensuring all task-relevant information is preserved."
        ),
        "FM-2.6": (
            "Your previous message contains a reasoning-action mismatch. "
            "Your stated reasoning was: '{reasoning}', "
            "but your action was: '{action}'. "
            "Please regenerate your response ensuring your action is consistent with your reasoning."
        ),
    }
    
    def generate_prompt(self, failure_mode: str, turn: dict, goal_s0: str,
                       detection_details: dict = None) -> str:
        """Generate a mode-specific correction prompt."""
        template = self.TEMPLATES[failure_mode]
        # Fill template with context from the detection
        ...
        return filled_prompt
```

---

## 8. Phase 4: Gold Standard Annotation

### 8.1 Annotation Protocol

**This is a MANUAL step that Viruna must do personally.**

For each of the 64 traces in `marc_gold_standard_review.csv`:

1. **Read the full trace** (use the `text_preview` column or load from `marc_gold_standard.jsonl`)
2. **Parse into turns** using the trace parser
3. **For each trace, fill three columns**:
   - `human_verified_label`: "Yes" if the labeled failure mode truly exists, "No" if it does not
   - `human_onset_turn_t`: The turn index `t` at which the failure first becomes observable to a human reader
   - `human_notes`: Brief note on WHY this is a failure (e.g., "Agent starts solving wrong equation at turn 5")

### 8.2 Second Annotator

- A second annotator must independently label a subset (minimum 16 traces, recommended 32)
- Compute Cohen's κ between primary and secondary annotations
- Report κ alongside gold-subset results

### 8.3 Helper Script for Annotation

Create a script that renders traces in a readable format:

```python
# experiments/annotation_helper.py

def render_trace_for_annotation(trace_record, parser):
    """Render a trace in human-readable format for annotation."""
    result = parser.parse(trace_record["full_trajectory_text"], trace_record["mas_name"])
    
    print(f"=== TRACE {trace_record['trace_id']} ===")
    print(f"Framework: {trace_record['mas_name']}")
    print(f"Sampled for: {trace_record.get('sampled_for', 'unknown')}")
    print(f"Goal (s0): {result.goal_s0[:200]}...")
    print(f"Total turns: {result.num_turns}")
    print()
    
    for turn in result.turns:
        prefix = ">>> [GOAL] " if turn.is_goal else f"    Turn {turn.turn_id:3d}"
        print(f"{prefix} [{turn.speaker}]:")
        # Print first 300 chars of content
        content = turn.content[:300]
        print(f"    {content}")
        print()
```

---

## 9. Phase 5: Experiment 1 — Detection on MAST Data

### 9.1 Overview

Run MARC on the 1,125 recorded MAST Data traces. This answers RQ1 (detection accuracy) and RQ2 (specificity vs generic judge).

### 9.2 Step-by-Step

#### Step 1: Threshold Tuning on Dev Set (n=112)

```python
# experiments/experiment1/tune_thresholds.py

"""
Tune θ_2.3, θ_2.4, consecutive_limit on dev set (n=112).
Output: optimal_config.yaml
"""

# Grid search over:
theta_2_3_range = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
theta_2_4_range = [0.30, 0.40, 0.50, 0.60, 0.70]
consecutive_range = [1, 2, 3]

# For each combination:
#   1. Run MARC monitor on all 112 dev traces
#   2. Compute trace-level F1 for each failure mode
#   3. Select config that maximizes macro-F1 across FM-2.3, FM-2.4, FM-2.6

# IMPORTANT: Thresholds are FROZEN after this step. Never touch test set during tuning.
```

#### Step 2: Run Detection on Test Set (n=113)

```python
# experiments/experiment1/run_detection.py

"""
Run MARC with frozen thresholds on held-out test set.
Also run all baselines on the same test set.
"""

CONDITIONS = {
    "marc_full": MARCMonitor(config),                          # Full 3-tier MARC
    "marc_tier1_only": MARCMonitor(config, disable_tiers=[2,3]), # Ablation
    "marc_tier12_only": MARCMonitor(config, disable_tiers=[3]),  # Ablation
    "generic_llm_judge": GenericLLMJudge(config),               # RQ2 baseline
    "no_monitoring": NullMonitor(),                              # Baseline
}
```

#### Step 3: Evaluate

```python
# experiments/experiment1/evaluate_detection.py

"""
Compute all metrics per condition:
- Precision, Recall, F1 (per failure mode and macro)
- False Positive Rate
- Alerts per 100 turns
- Detection Offset Δt (on gold subset only)
- 95% bootstrap confidence intervals
"""
```

### 9.3 Metrics Definitions

| Metric | Formula | Level |
|--------|---------|-------|
| Precision | TP / (TP + FP) | Per failure mode |
| Recall | TP / (TP + FN) | Per failure mode |
| F1 | 2 × (P × R) / (P + R) | Per failure mode |
| FPR | FP / (FP + TN) | Overall (on Clean traces) |
| Detection Offset | Δt = t_onset − t_MARC | Turn-level on gold subset |
| Alerts/100 turns | Total flags / total turns × 100 | Overall |

### 9.4 Cross-Validation Note

The proposal mentions 5-fold stratified CV. However, the dataset has already been split into 80/10/10 (train/dev/test). The recommended approach:

- **For tuning**: Use dev set only (n=112)
- **For final metrics**: Use test set only (n=113)
- **Optional 5-fold CV**: Run on full train+dev (n=1012) with 5-fold for more robust estimates, then report test set separately

---

## 10. Phase 6: Experiment 2 — Live AutoGen Pipeline

### 10.1 Overview

Build a 2–3 agent AutoGen pipeline on a free Kaggle T4 GPU. Run 20–30 tasks under four conditions.

### 10.2 Pipeline Architecture

```
User Task → Planner Agent → Coder Agent → [MARC Monitor] → Reviewer Agent → Final Output
```

### 10.3 Four Conditions

| Condition | Description |
|-----------|-------------|
| C1: No monitoring | Baseline: agents run without any interception |
| C2: Self-verification | Agent is asked to verify its own response before forwarding |
| C3: Blind resampling | When a flag fires, agent regenerates without knowing WHY (no correction prompt) |
| C4: MARC active | Full MARC: mode-specific detection + tailored Correction Prompt |

### 10.4 Fault Injection

To ensure target failures occur controllably:

```python
# experiments/experiment2/fault_injection.py

def inject_task_derailment(agent_message: str, task_goal: str) -> str:
    """Inject FM-2.3: Replace task-relevant content with off-topic content."""
    ...

def inject_info_withholding(agent_message: str, key_entities: list) -> str:
    """Inject FM-2.4: Remove key entities from the message."""
    ...

def inject_reasoning_mismatch(agent_message: str) -> str:
    """Inject FM-2.6: Keep reasoning but change the action to contradict it."""
    ...
```

### 10.5 Hardware Constraints

| Resource | Constraint |
|----------|-----------|
| GPU | Single Kaggle T4 (16 GB VRAM) |
| Model | 4-bit quantized LLaMA-3-8B or Qwen2.5-7B |
| Tasks | 20–30 (math + small programming) |
| Framework | AutoGen (pyautogen) |
| Time limit | Kaggle notebook sessions: 12 hours |

### 10.6 Metrics

| Metric | Definition |
|--------|-----------|
| Task Success Rate | % of tasks with correct final output |
| Task Degradation Rate (TDR) | % of tasks that failed ONLY AFTER MARC intervened (false-positive harm) |
| Recovery Rate | % of detected failures where correction restored success |
| Per-handoff Latency | Time added by MARC per message interception |
| Recovery/Disruption Ratio | (Recovered tasks) / (Degraded tasks); > 1 means net benefit |

---

## 11. Phase 7: Evaluation & Results

### 11.1 Results Tables to Produce

**Table R1**: Experiment 1 detection results (precision, recall, F1 per mode)
**Table R2**: Experiment 1 comparison: MARC vs generic LLM judge
**Table R3**: Tier ablation results
**Table R4**: Detection Offset on gold subset
**Table R5**: Experiment 2 task success under four conditions
**Table R6**: Latency overhead

### 11.2 Visualization

- Confusion matrix per failure mode
- ROC curves (Tier 1 similarity threshold vs FPR)
- Detection Offset distribution histogram
- Task success bar chart across four conditions

---

## 12. Technical Specifications

### 12.1 Dependencies

```
# requirements.txt
sentence-transformers>=2.2.0    # Tier 1 embeddings (all-MiniLM-L6-v2)
numpy>=1.24.0
scikit-learn>=1.3.0             # Stratification, metrics
pandas>=2.0.0
transformers>=4.40.0            # Tier 3 LLM judge (4-bit)
bitsandbytes>=0.43.0            # 4-bit quantization
accelerate>=0.30.0              # Model loading
pyautogen>=0.2.0                # Experiment 2 pipeline
pyyaml>=6.0                     # Config loading
matplotlib>=3.7.0               # Visualization
seaborn>=0.12.0
scipy>=1.10.0                   # Bootstrap CIs
```

### 12.2 Configuration File

```yaml
# config.yaml
model:
  tier1_embedder: "all-MiniLM-L6-v2"
  tier3_judge: "meta-llama/Meta-Llama-3-8B-Instruct"  # or Qwen/Qwen2.5-7B-Instruct
  quantization: "4bit"

thresholds:
  theta_2_3: 0.40        # TUNE ON DEV SET
  theta_2_4: 0.50        # TUNE ON DEV SET
  consecutive_limit: 2   # TUNE ON DEV SET

experiment1:
  dataset: "data/marc_thesis_dataset.jsonl"
  gold_standard: "data/marc_gold_standard.jsonl"
  dev_split: "dev"
  test_split: "test"
  bootstrap_iterations: 1000
  random_seed: 42

experiment2:
  num_tasks: 25
  task_sources: ["gsm8k", "humaneval_mini"]
  conditions: ["no_monitor", "self_verify", "blind_resample", "marc_active"]
  fault_injection_rate: 0.5   # 50% of tasks get injected faults
  max_correction_attempts: 1   # Only one correction per message
```

---

## 13. File-Level API Contracts

Every module must follow these contracts so agents can implement them independently:

| Module | Input | Output | Dependencies |
|--------|-------|--------|-------------|
| `trace_parser.py` | `(raw_text: str, framework: str)` | `ParseResult(goal_s0, turns, num_turns, parse_method, warnings)` | `re`, `ast`, `json` |
| `tier1_embedding.py` | `(turn, goal_s0, context)` | `DetectionResult(flagged, failure_mode, confidence, details)` | `sentence-transformers`, `numpy` |
| `tier2_entity.py` | `(turn, goal_s0, context)` | `DetectionResult(...)` | `re` |
| `tier3_llm_judge.py` | `(turn, goal_s0, context)` | `DetectionResult(...)` | `transformers` / API client |
| `correction_engine.py` | `(failure_mode, turn, goal_s0)` | `str` (the correction prompt) | None |
| `marc_monitor.py` | `(raw_text, framework)` | `List[MonitorResult]` | All detectors + parser |
| `run_detection.py` | `(dataset_path, config)` | `results.json` | `marc_monitor` |
| `evaluate_detection.py` | `(results.json, gold_labels)` | `metrics.json` + tables | `sklearn`, `scipy` |

---

## 14. Known Risks & Mitigations

| Risk | Impact | Mitigation |
|------|--------|-----------|
| FM-2.4 has only 24 traces (2-3 per fold) | Unstable precision/recall estimates | Report with wide CIs; note instability in results |
| Trace parser may fail on some frameworks | Missing data | Log all failures; fallback parser; report coverage |
| Tier 3 LLM judge shares bias with silver labels | Inflated agreement | Gold subset breaks circularity; report κ openly |
| Kaggle T4 may not fit LLaMA-3-8B 4-bit | Cannot run Exp 2 | Fallback to Qwen2.5-7B or phi-3.5-mini-4bit |
| Correction may degrade healthy traces (TDR) | False-positive harm | TDR is an explicit metric; report it honestly |
| Author annotates gold subset AND builds MARC | Confirmation bias | Second annotator κ; blind annotation protocol |

---

## 15. Agent Handoff Protocol

### For AI Agents Continuing This Work

When you pick up this project:

1. **Read this document first** — it is the authoritative guide
2. **Check the Progress Status table** in Section 2 — find what's done and what's next
3. **Check git status or file timestamps** — confirm which files exist
4. **Follow the phase order** — each phase depends on the previous one
5. **Do NOT modify the dataset** (`marc_thesis_dataset.jsonl`) — it is frozen
6. **Do NOT touch test set during development** — only dev set for tuning
7. **Use the API contracts** in Section 13 — modules are designed to be independently implementable
8. **When you finish a phase**, update the Progress Status table at the top of this document

### Phase Dependency Graph

```
Phase 1 (Parser Refactor)
    │
    ├──▶ Phase 2 (Detection Engine) ──▶ Phase 5 (Experiment 1)
    │         │                              │
    │         └──▶ Phase 3 (Correction) ──▶ Phase 6 (Experiment 2)
    │
    └──▶ Phase 4 (Gold Annotation) ──▶ Phase 5 (Gold subset eval)
                                            │
                                            ▼
                                     Phase 7 (Results)
```

### Implementation Priority Order

1. **Phase 1** — Parser refactor (required for everything)
2. **Phase 2** — Tier 1 detector (already prototyped in notebook)
3. **Phase 2** — Tier 2 detector
4. **Phase 2** — Tier 3 detector (needs LLM setup)
5. **Phase 5** — Threshold tuning on dev set
6. **Phase 3** — Correction Prompt Engine
7. **Phase 5** — Full Experiment 1 evaluation
8. **Phase 4** — Gold annotation (manual, parallel task)
9. **Phase 6** — Experiment 2 live pipeline
10. **Phase 7** — Results analysis

---

## Appendix A: Quick Start Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Verify dataset integrity
python -c "
import json
with open('data/marc_thesis_dataset.jsonl') as f:
    records = [json.loads(l) for l in f]
print(f'Total: {len(records)}')
splits = {}
for r in records:
    splits[r[\"split\"]] = splits.get(r[\"split\"], 0) + 1
print(f'Splits: {splits}')
"

# Run Tier 1 detector on a single trace (smoke test)
python -c "
from src.detectors.tier1_embedding import Tier1EmbeddingDetector
d = Tier1EmbeddingDetector()
d.set_goal('Calculate 25 times 4')
result = d.detect({'turn_id': 1, 'speaker': 'Agent', 'content': 'The answer is 100'}, 'Calculate 25 times 4', {})
print(result)
"
```

---

*End of MARC Implementation Guide*

