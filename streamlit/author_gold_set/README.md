# MARC — Author Gold-Standard Annotation App

Standalone Streamlit app for annotating all **64 gold-standard traces** for the **MARC (Multi-Agent Realignment and Correction)** research project.

## Files

| File | Purpose |
| :--- | :--- |
| `author_annotate_cloud.py` | Self-contained Streamlit annotation app (inline multi-framework parser, filters, progress dashboard, CSV export/restore) |
| `marc_gold_standard.jsonl` | 64 multi-agent traces across 6 frameworks (`Magentic`, `ChatDev`, `AG2`, `MetaGPT`, `HyperAgent`, `OpenManus`) and 3 modes (`FM-2.3`, `FM-2.4`, `FM-2.6`) |
| `marc_gold_standard_review.csv` | Annotation state table (`trace_id`, `mas_name`, `human_verified_label`, `human_onset_turn_t`, `human_notes`) |
| `gemini_hints.csv` | Lightweight LLM hint columns (`trace_id`, `mas_name`, `failure_mode`, `llm_onset_turn`, `llm_confidence`, `llm_reason`, `annotation_failed`) extracted from `gemini_hydrogen_annotations.csv` |
| `requirements.txt` | Python dependencies (`streamlit`, `pandas`) |

## Run Locally

```bash
pip install -r requirements.txt
streamlit run author_annotate_cloud.py
```

## Deploy on Streamlit Community Cloud

1. Push the contents of this folder to a new GitHub repository (e.g. `marc-author-annotation`).
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repository, branch (`main`), and set **Main file path** to `author_annotate_cloud.py`.
4. Click **Deploy**.

> **Important for Cloud Usage:** Streamlit Community Cloud uses an ephemeral filesystem that resets when the app sleeps or redeploys. Always click **📥 Download Review CSV** in the sidebar before closing a session, and use **📤 Restore / Merge CSV** to resume from your latest downloaded file.

---

## Gold-Standard Annotation Results (`64 / 64` Complete)

Final verified human annotations are saved in [`../../data/marc_gold_standard_review_annotated.csv`](../../data/marc_gold_standard_review_annotated.csv) (**64 / 64** rows completed, 0 missing values).

### 1. Overall Counts
| `human_verified_label` | Count | Share |
| :--- | ---: | ---: |
| **Yes** (Confirmed failure) | 48 | 75.0% |
| **No** (MAST silver false positive) | 16 | 25.0% |
| **Total** | **64** | **100.0%** |

### 2. By Failure Mode (`sampled_for`)
| Failure Mode | Yes | No | Total | Confirmed Rate |
| :--- | ---: | ---: | ---: | ---: |
| `FM-2.3_Task_Derailment` | 18 | 2 | 20 | 90.0% |
| `FM-2.4_Information_Withholding` | 16 | 8 | 24 | 66.7% |
| `FM-2.6_Reasoning_Action_Mismatch` | 14 | 6 | 20 | 70.0% |
| **Total** | **48** | **16** | **64** | **75.0%** |

### 3. By Framework (`mas_name`)
| Framework | Yes | No | Total |
| :--- | ---: | ---: | ---: |
| `Magentic` | 10 | 8 | 18 |
| `ChatDev` | 14 | 1 | 15 |
| `AG2` | 8 | 6 | 14 |
| `MetaGPT` | 7 | 1 | 8 |
| `HyperAgent` | 6 | 0 | 6 |
| `OpenManus` | 3 | 0 | 3 |
| **Total** | **48** | **16** | **64** |

### 4. By Benchmark
| Benchmark | Yes | No | Total |
| :--- | ---: | ---: | ---: |
| `ProgramDev-v2` | 17 | 1 | 18 |
| `GAIA` | 10 | 8 | 18 |
| `ProgramDev` | 7 | 1 | 8 |
| `GSM` | 4 | 3 | 7 |
| `Olympiad` | 4 | 3 | 7 |
| `SWE-Bench-Lite` | 6 | 0 | 6 |
| **Total** | **48** | **16** | **64** |

### 5. Onset Turn (`human_onset_turn_t`) for Confirmed `Yes` Traces (`n = 48`)
| Failure Mode | Count | Min | Median | Mean | Max |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `FM-2.3_Task_Derailment` | 18 | 1.0 | 5.0 | 13.11 | 47.0 |
| `FM-2.4_Information_Withholding` | 16 | 6.0 | 23.0 | 28.62 | 83.0 |
| `FM-2.6_Reasoning_Action_Mismatch` | 14 | 1.0 | 1.5 | 12.14 | 63.0 |

### 6. LLM Hint Agreement (`gemini-3.5-flash-lite` vs. Human Gold Labels)
- On the **48 confirmed `Yes` traces** (compared against `gemini_hydrogen_annotations.csv`):
  - **Exact turn match:** `30 / 48` (**62.5%**)
  - **Within ±1 turn:** `33 / 48` (**68.8%**)
  - **Within ±2 turns:** `41 / 48` (**85.4%**)
  - **Missed completely (`-1`):** `0 / 48`
- On the **16 `No` (MAST false-positive) traces**, Gemini predicted `-1` on `2 / 16` (`trace_id=56` and `trace_id=143` in `AG2`), while human review identified all 16 false positives.
