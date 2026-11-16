# 00. Master Overview: MARC Architecture & Core Concepts

## 1. What is MARC?

**MARC (Multi-Agent Realignment and Correction)** is a lightweight, pluggable monitoring and correction agent designed to intercept messages in multi-agent LLM pipelines.

In modern multi-agent systems (e.g., AG2/AutoGen, ChatDev, MetaGPT), agents collaborate to solve complex programming, math, or reasoning problems. However, recent empirical research from the MAST benchmark (Cemri et al., 2025) shows that **41% to 86.7% of multi-agent runs fail**, and **32.3% of these failures stem from coordination breakdowns (FC2: Inter-Agent Misalignment)**.

Because agent outputs become the inputs of the next agent, a subtle mistake early on spreads silently downstream, leading to total task failure.

---

## 2. The Three Target Failure Modes

MARC specifically targets the three most common and disruptive organic coordination failures identified in MAST:

| Mode | Label | What Happens | Real-World Example | Detection Mechanism |
|---|---|---|---|---|
| **FM-2.3** | **Task Derailment** (7.4%) | An agent gradually drifts away from the user's original task into tangential topics. | User asks for a Python Checkers game; by turn 5, agents are debating generic web server architectures. | **Tier 1**: Cosine similarity $\sigma(m_t, s_0) < \theta_{2.3}$ over consecutive turns. |
| **FM-2.4** | **Information Withholding** (0.85%) | An agent drops crucial numbers, variables, or constraints provided in the previous turn. | User gives order #98234 with tax rate 8.5%; the agent's summary leaves out the order number and tax rate. | **Tier 2**: Entity coverage ratio $\text{overlap}(E_{\text{in}}, E_{\text{out}}) < \theta_{2.4}$. |
| **FM-2.6** | **Reasoning–Action Mismatch** (13.2%) | An agent's stated thought or chain-of-thought contradicts the actual action/code it emits. | Agent reasons: *"Algorithm A is $O(N)$ and uses less memory, so it is strictly superior to B."* Then code emits: `return run_algorithm_B()`. | **Tier 3**: Gated LLM Judge detecting logical inconsistency between reasoning and output. |

Together, these three failure modes account for **~21.45% of all multi-agent failures** in the MAST corpus.

---

## 3. Why a Three-Tier Gated Architecture?

A naive approach to multi-agent monitoring would be to send every single inter-agent message to a large language model (e.g. GPT-4 or LLaMA-3) to act as a judge. However, that approach suffers from three major fatal flaws:
1. **Severe Latency Overhead**: An LLM call adds 1,500ms to 3,000ms per turn. In a 25-turn conversation, that adds over 1 minute of pure waiting.
2. **High Compute & Token Cost**: Running a full LLM judge on every message multiplies the monetary and token costs by 2× or 3×.
3. **High False Positive Rate**: Generative judges often over-critique healthy, informal conversational turns, disrupting valid pipelines.

### MARC's Gated Solution:
```
Message m_t from Agent A
        │
        ▼
┌──────────────────────────────────────────────┐
│  TIER 1: Dense Embedding Cosine Similarity   │  ← ~20ms (CPU)
│  σ(m_t, s_0) < θ_2.3 ?                       │
│  Tracks semantic drift from original goal    │
└──────────────────────┬───────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────┐
│  TIER 2: Entity Retention Coverage           │  ← ~5ms (CPU)
│  coverage(E_input, E_output) < θ_2.4 ?       │
│  Flags dropped variables, numbers, constraints
└──────────────────────┬───────────────────────┘
                       │
                       ▼ (Gated: ONLY if Tier 1/2 flagged OR explicit reasoning markers present)
┌──────────────────────────────────────────────┐
│  TIER 3: Gated LLM Judge                     │  ← ~1-2s (Local 4-bit / GPU)
│  • Confirms or dismisses Tier 1/2 alerts     │
│  • Independently checks FM-2.6 mismatches    │
└──────────────────────┬───────────────────────┘
                       │
                  ┌────┴────┐
                  │ Failure │──Yes──▶ Correction Prompt Engine → Agent A regenerates m'_t
                  │confirmed│
                  └────┬────┘
                       │ No
                       ▼
             Pass m_t cleanly to Agent B
```

* **Tier 1 & Tier 2 run locally on CPU in under 25 milliseconds combined.**
* If a turn is completely healthy, **Tier 3 never runs**, saving huge latency and compute.
* If Tier 1 or Tier 2 raises a preliminary flag, **Tier 3 acts as an arbitrator**: it either confirms the failure or dismisses it as a false alarm.

---

## 4. In-Place Correction vs. Pipeline Redesign

Existing approaches to multi-agent reliability either:
- Diagnose failures post-hoc (after the run already crashed and wasted money).
- Force developers to rewrite the entire multi-agent framework from scratch.

MARC introduces **in-place correction prompts**:
When MARC blocks a failing message $m_t$, it does **not** crash the pipeline. Instead, it sends a targeted, mode-specific prompt back to Agent A:
> *"Your message drifted from the goal: '{s_0}'. Focus on: {specific issue}."*

Agent A regenerates the message ($m'_t$), MARC verifies it, and the corrected message continues downstream. The rest of the pipeline never even sees the faulty message.

