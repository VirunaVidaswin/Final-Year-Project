# MARC: Code Execution Runbook

**Author:** H M Viruna Vidaswin  
**Project:** MARC (Multi-Agent Realignment and Correction)  
**Date:** November 2026  

---

## Quick Start

Every command below assumes you are in the project root and using the `ml` conda environment.

```powershell
cd C:\Users\viruna\Desktop\research\CODE\Final-Year-Project
conda activate ml
```

> **Why `conda activate ml`?** The default conda `base` environment does not have `numpy`, `scikit-learn`, or `sentence-transformers` installed. The `ml` env has all the ML dependencies the project needs.

---

## Project Structure (Code Files Only)

```
Final-Year-Project/
├── data/
│   └── marc_thesis_dataset.jsonl        # 1,125 real multi-agent traces
├── src/
│   ├── parser/
│   │   └── trace_parser.py              # Universal Trace Parser (7 frameworks + fallback)
│   ├── detectors/
│   │   ├── base_detector.py             # DetectionResult dataclass + BaseDetector ABC
│   │   ├── tier1_embedding.py           # FM-2.3 cosine similarity drift detector
│   │   ├── tier2_entity.py              # FM-2.4 entity coverage detector
│   │   └── tier3_llm_judge.py           # FM-2.6 gated LLM judge
│   ├── correction/
│   │   └── correction_engine.py         # Mode-specific correction prompt generator
│   ├── baselines/
│   │   ├── generic_llm_judge.py         # Baseline: Generic LLM Judge
│   │   ├── self_verification.py         # Baseline: Self-Verification
│   │   └── blind_resampling.py          # Baseline: Blind Resampling
│   └── marc_monitor.py                  # Master Orchestrator (all 3 tiers + correction)
├── scripts/                             # ← Standalone test scripts (run these!)
│   ├── test_parser.py
│   ├── test_tier1.py
│   ├── test_tier2.py
│   ├── test_tier3.py
│   ├── test_correction.py
│   └── test_monitor.py
├── tests/
│   ├── test_parser.py                   # Unit tests (parser mock + full dataset coverage)
│   └── test_monitor.py                  # Unit tests (detectors + monitor mock)
├── config.yaml
└── requirements.txt
```

---

## 1. Test the Universal Trace Parser

Parses all 1,125 real traces from the dataset and prints which parser method was used for each framework, plus a sample output.

```powershell
python scripts/test_parser.py
```

**What it does:**
- Loads every trace from `data/marc_thesis_dataset.jsonl`
- Parses each one through the framework dispatcher (AG2, ChatDev, MetaGPT, etc.)
- Reports success/failure count, parser method breakdown, framework breakdown
- Shows the first parsed trace with goal, turns, and speakers

**Expected output:** `1125 traces processed, Successful: 1125 (100.0%)`

---

## 2. Test Tier 1 — Embedding Drift Detector (FM-2.3)

Detects Task Derailment by measuring cosine similarity between each turn and the original goal.

```powershell
python scripts/test_tier1.py
```

**What it does:**
- **Part 1 (Synthetic):** Feeds 4 hand-crafted turns (2 on-topic, 2 off-topic) and shows how the consecutive-drop counter triggers an FM-2.3 alert on the 2nd drift
- **Part 2 (Real Data):** Parses the first 5 real traces, runs every turn through the Tier 1 detector, and prints similarity scores + flag status

> **Note:** First run may take ~10s to load the `all-MiniLM-L6-v2` sentence-transformer model. Subsequent runs are faster.

---

## 3. Test Tier 2 — Entity Coverage Detector (FM-2.4)

Detects Information Withholding by checking if key entities (IDs, numbers, filenames) from the input are retained in the output.

```powershell
python scripts/test_tier2.py
```

**What it does:**
- **Part 1 (Entity Extraction):** Shows the regex-based entity extractor pulling numbers, proper nouns, code identifiers, and filenames from sample text
- **Part 2 (Synthetic):** Compares a healthy message (retains entities) vs a withholding message (drops all entities) — shows coverage ratio
- **Part 3 (Real Data):** Tests entity coverage on the first 5 real traces turn-by-turn

---

## 4. Test Tier 3 — Gated LLM Judge (FM-2.6)

Tests the gating logic (when does Tier 3 activate?), prompt construction, and verdict parsing. Uses a mock backend — no GPU or API key needed.

```powershell
python scripts/test_tier3.py
```

**What it does:**
- **Part 1 (Gating):** 6 test scenarios showing when Tier 3 runs (Tier 1/2 flagged, reasoning markers like "therefore") vs when it stays dormant
- **Part 2 (Prompt & Parsing):** Displays the exact prompt that would be sent to the LLM judge, then parses a mock FM-2.6 verdict and a PASS verdict
- **Part 3 (Full detect):** Calls the complete `detect()` method with mock backend

---

## 5. Test the Correction Prompt Engine

Generates mode-specific correction prompts for FM-2.3, FM-2.4, and FM-2.6.

```powershell
python scripts/test_correction.py
```

**What it does:**
- Generates and prints a correction prompt for each failure mode
- Shows how MARC would instruct the agent to re-generate its response with the original goal, missing entities, or corrected reasoning

---

## 6. Test the Full Monitor Pipeline

Runs the complete 3-tier architecture end-to-end: Parser → Tier 1 → Tier 2 → Tier 3 → Correction Engine.

```powershell
python scripts/test_monitor.py
```

**What it does:**
- **Part 1 (Synthetic):** Feeds 4 hand-crafted turns through `MARCMonitor.monitor_turn()` showing how an alert escalates through tiers and produces a correction prompt
- **Part 2 (Real Data):** Runs `MARCMonitor.monitor_trace()` on the first 3 real traces end-to-end, showing per-turn verdicts and any generated correction prompts

---

## 7. Run the Automated Unit Tests

The unit tests in `tests/` run both mock edge-case checks AND the full real dataset:

```powershell
python -m unittest discover -s tests -v
```

**What the parser unit test (`tests/test_parser.py`) covers:**
- `test_mock_ag2_trace` — Verifies AG2 dict format parsing on a synthetic trace
- `test_mock_chatdev_trace` — Verifies ChatDev timestamp format on a synthetic trace
- `test_dataset_coverage` — **Loops through all 1,125 real traces** and asserts every one produces a non-empty goal and ≥2 turns

**What the monitor unit test (`tests/test_monitor.py`) covers:**
- `test_tier1_consecutive_drops` — Verifies cosine drift counter logic with mock embedder
- `test_tier2_entity_coverage` — Verifies entity retention ratio detection
- `test_tier3_gating` — Verifies gating activates on reasoning markers
- `test_correction_engine` — Verifies correct template selection for each failure mode
- `test_marc_monitor_orchestrator` — Verifies full 3-tier pipeline orchestration

---

## Summary Command Cheat Sheet

| # | What to test | Command |
|---|---|---|
| 1 | Parser (all 1,125 traces) | `python scripts/test_parser.py` |
| 2 | Tier 1 — FM-2.3 drift detection | `python scripts/test_tier1.py` |
| 3 | Tier 2 — FM-2.4 entity withholding | `python scripts/test_tier2.py` |
| 4 | Tier 3 — FM-2.6 LLM judge gating | `python scripts/test_tier3.py` |
| 5 | Correction prompt engine | `python scripts/test_correction.py` |
| 6 | Full monitor pipeline | `python scripts/test_monitor.py` |
| 7 | All unit tests | `python -m unittest discover -s tests -v` |

> **Remember:** Always `cd Final-Year-Project` and `conda activate ml` first.

---

*All test scripts are in `scripts/` and run on the real dataset. Each prints clear, readable output so you can inspect goals, turns, scores, flags, and correction prompts.*
