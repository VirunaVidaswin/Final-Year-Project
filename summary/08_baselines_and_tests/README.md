# 08. Baselines and Automated Test Suites

## 1. Overview of Comparative Baselines (`src/baselines/`)

To scientifically validate that MARC's mode-specific design provides real value, we implemented three formal baseline systems for comparison:

### 1.1 Generic LLM Judge (`generic_llm_judge.py`) — Answers RQ2
* **Purpose**: Tests whether breaking failure modes into specialized tiers is actually better than simply asking a single LLM: *"Is there an error in this message?"*
* **Implementation**: Uses a single, mode-agnostic review prompt without Tier 1 or Tier 2 pre-filtering.

### 1.2 Self-Verification Baseline (`self_verification.py`) — Condition C2
* **Purpose**: Tests whether agents can self-correct without any external monitoring agent.
* **Prompt**: Injects: *"Please carefully double-check your preceding answer before sending it. Did you meet the user's requirements? If any errors exist, correct them now."*

### 1.3 Blind Resampling Baseline (`blind_resampling.py`) — Condition C3
* **Purpose**: Tests whether knowing the *specific failure mode* matters, or if simply asking the agent to try again is enough.
* **Prompt**: Injects: *"Your response could not be verified. Please regenerate your message and try again."* (No diagnosis provided).

---

## 2. Automated Regression Test Suites (`tests/`)

To guarantee stability as you continue developing, we implemented **8 automated unit and regression tests** spanning parser integrity, detector mathematics, and orchestrator pipelines:

### 2.1 Parser Test Suite ([`tests/test_parser.py`](file:///c:/Users/viruna/Desktop/research/CODE/Final-Year-Project/tests/test_parser.py))
1. **`test_mock_ag2_trace`**: Verifies that AG2 dictionary sequences are parsed into clean `Turn` objects with correct speaker and extracted math goal.
2. **`test_mock_chatdev_trace`**: Verifies that Markdown table headers (`| **task_prompt** |`) and role-playing dialogue turns are parsed cleanly.
3. **`test_dataset_coverage`**: Parses **all 1,125 traces** in `data/marc_thesis_dataset.jsonl` and asserts that every single trace produces $\ge 2$ turns and a non-empty goal $s_0$.

### 2.2 Monitor & Detection Engine Test Suite ([`tests/test_monitor.py`](file:///c:/Users/viruna/Desktop/research/CODE/Final-Year-Project/tests/test_monitor.py))
4. **`test_tier1_consecutive_drops`**: Validates the consecutive limit state machine—asserts that 1 low-similarity turn does **not** trigger an alert, but 2 consecutive low-similarity turns trigger `FM-2.3`.
5. **`test_tier2_entity_coverage`**: Asserts that messages retaining entities pass, while messages omitting required entities trigger `FM-2.4`.
6. **`test_tier3_gating`**: Asserts that simple messages are gated (Tier 3 skipped), while messages with reasoning markers (`therefore`, `because`) activate the judge.
7. **`test_correction_engine`**: Asserts that tailored templates for `FM-2.3`, `FM-2.4`, and `FM-2.6` format properly with goal and context details.
8. **`test_marc_monitor_orchestrator`**: Runs an end-to-end multi-turn trace through the full `MARCMonitor` pipeline.

---

## 3. How to Run the Test Suite

Run all tests from your terminal with a single command:

```bash
python -m unittest discover -s Final-Year-Project/tests
```

### Expected Output:
```
........
----------------------------------------------------------------------
Ran 8 tests in 3.643s

OK
```
All 8 tests execute and pass in under 4 seconds!

