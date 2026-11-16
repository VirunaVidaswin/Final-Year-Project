# 07. Phase 6 Deep-Dive: Experiment 2 Live Pipeline (RQ3)

## 1. Experimental Goals & Research Questions

Experiment 2 tests MARC in a **live multi-agent execution environment** to answer **RQ3**:
> *"In a live collaborative pipeline, what is the effect of mode-specific Correction Prompts on task success compared to unmonitored, self-verification, and blind resampling baselines, and at what Task Degradation Rate (TDR) and latency cost?"*

---

## 2. 3-Agent Collaborative Pipeline Architecture

We constructed a standardized software engineering and reasoning pipeline:
```
User Task Prompt
       │
       ▼
┌──────────────┐
│ PlannerAgent │  Breaks the problem into mathematical / algorithmic steps
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  CoderAgent  │  Generates the implementation or calculation
└──────┬───────┘
       │
       ▼ [ INTERCEPTION POINT ]
┌────────────────────────────────────────────────────────┐
│  MARC Monitor Hook                                     │
│  Intercepts Coder message before Reviewer receives it. │
│  If failure detected, injects Correction Prompt.       │
└──────┬─────────────────────────────────────────────────┘
       │
       ▼
┌──────────────┐
│ReviewerAgent │  Verifies final solution
└──────┬───────┘
       │
       ▼
Final Output & Answer
```

---

## 3. Controlled Fault Injection (`fault_injection.py`)

Because real-world failures happen stochastically, evaluating systems purely on organic runs makes fair head-to-head condition comparisons noisy.
[`fault_injection.py`](file:///c:/Users/viruna/Desktop/research/CODE/Final-Year-Project/experiments/experiment2/fault_injection.py) injects synthetic, controlled perturbations into 50% of the benchmark tasks:
* **`inject_task_derailment` (FM-2.3)**: Simulates attention drift by diverting from math into unrelated topics.
* **`inject_info_withholding` (FM-2.4)**: Strips out critical numbers and variables, simulating dropped constraints.
* **`inject_reasoning_mismatch` (FM-2.6)**: Constructs valid step-by-step reasoning but intentionally flips the final numerical operation to contradict it.

---

## 4. The Four Experimental Conditions

We evaluated 25 benchmark reasoning tasks across four distinct conditions:

| Condition | Description | What Happens on Failure |
|---|---|---|
| **C1: No Monitoring** | Standard unmonitored baseline | Message flows directly to Reviewer; faults propagate downstream. |
| **C2: Self-Verification** | Agent self-critique baseline | Coder is asked: *"Please double check your answer before sending."* |
| **C3: Blind Resampling** | Uninformative regeneration baseline | Coder is told: *"Your response failed validation. Please regenerate."* (No explanation). |
| **C4: MARC Active** | Full MARC real-time intervention | MARC detects the exact failure mode and injects a mode-specific Correction Prompt. |

---

## 5. Critical Evaluation Metrics (`evaluate_correction.py`)

### 1. Task Success Rate (%)
The percentage of tasks that produce the correct final numerical answer.

### 2. Task Degradation Rate (TDR) — *Crucial Metric!*
A monitor can do harm if its false positives disrupt a healthy agent and cause a previously successful task to fail.
$$\text{TDR} = \frac{\text{Tasks that succeeded in baseline BUT failed under monitor intervention}}{N_{\text{total}}} \times 100\%$$
**A good monitor must maintain TDR near 0.0%!**

### 3. Recovery Rate (%)
$$\text{Recovery Rate} = \frac{\text{Faulty tasks that failed in baseline BUT succeeded after monitor correction}}{\text{Total recoverable faulty tasks}} \times 100\%$$

### 4. Recovery / Disruption (R/D) Ratio
$$\text{R/D Ratio} = \frac{\text{Recovered Tasks}}{\text{Degraded Tasks}}$$
* If $R/D > 1.0$, the monitor provides a **net positive benefit** to the system.
* If $R/D \le 1.0$, the monitor causes more harm than good through false alarms.

---

## 6. How to Run Experiment 2

Execute the full live experiment:
```bash
python Final-Year-Project/experiments/experiment2/run_live_experiment.py
```

The script runs all 4 conditions, calculates all metrics, and outputs the final JSON results to:
```
results/experiment2/experiment2_results.json
```

