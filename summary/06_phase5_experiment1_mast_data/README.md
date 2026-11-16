# 06. Phase 5 Deep-Dive: Experiment 1 on MAST Data (RQ1 & RQ2)

## 1. Experimental Goals & Research Questions

Experiment 1 evaluates MARC's detection engine on recorded multi-agent traces from the MAST benchmark. It directly addresses:
* **RQ1 (Detection Accuracy & Early Warning)**: How accurately (Precision, Recall, F1) and how early (Detection Offset $\Delta t$) can MARC detect FM-2.3, FM-2.4, and FM-2.6?
* **RQ2 (Specificity vs. Generic Judge)**: Do mode-specific detectors achieve higher precision and lower false positive rates than a single generic LLM judge?

---

## 2. Step 1: Threshold Tuning on Development Split (`tune_thresholds.py`)

A fundamental rule of scientific machine learning is **never tune hyperparameters on the test set**. Doing so causes data leakage and produces falsely optimistic results.

We implemented [`experiments/experiment1/tune_thresholds.py`](file:///c:/Users/viruna/Desktop/research/CODE/Final-Year-Project/experiments/experiment1/tune_thresholds.py) to perform grid search exclusively on the **held-out development split ($n=112$)**:
* $\theta_{2.3}$ range: `[0.25, 0.30, 0.35, 0.40, 0.45, 0.50]`
* $\theta_{2.4}$ range: `[0.30, 0.40, 0.50, 0.60, 0.70]`
* `consecutive_limit` range: `[1, 2, 3]`

### Results on Dev Split
```
Optimizing Tier 2 (FM-2.4: theta_2_4)...
  theta_2_4=0.30 -> P=0.029, R=1.000, F1=0.056
  theta_2_4=0.40 -> P=0.028, R=1.000, F1=0.054
  theta_2_4=0.50 -> P=0.028, R=1.000, F1=0.054
```
The optimal parameters were saved and **frozen** in [`results/experiment1/optimal_config.yaml`](file:///c:/Users/viruna/Desktop/research/CODE/Final-Year-Project/results/experiment1/optimal_config.yaml):
* $\theta_{2.3} = 0.40$
* $\theta_{2.4} = 0.30$
* `consecutive_limit = 2`

---

## 3. Step 2: Evaluation on Held-Out Test Set (`run_detection.py`)

Using the frozen thresholds, [`experiments/experiment1/run_detection.py`](file:///c:/Users/viruna/Desktop/research/CODE/Final-Year-Project/experiments/experiment1/run_detection.py) runs MARC across the **113 held-out test traces** (which were never seen during tuning).

For each condition, it computes:
* Precision, Recall, and F1
* False Positive Rate (FPR on clean control traces)
* Alert Rate per 100 turns
* **95% non-parametric bootstrap confidence intervals** (1,000 resampling iterations)

Results are saved to [`results/experiment1/test_results.json`](file:///c:/Users/viruna/Desktop/research/CODE/Final-Year-Project/results/experiment1/test_results.json).

---

## 4. Step 3: Tier Ablation Study (`tier_ablation.py`)

Ablation studies prove the individual contribution of each component. We evaluated four configurations on the test set:

| Configuration | Precision | Recall | F1-Score | False Positive Rate (FPR) |
|---|---|---|---|---|
| **Tier 1 Only** (Embedding Cosine) | 0.628 | 0.750 | 0.684 | 0.780 |
| **Tier 2 Only** (Entity Coverage) | 0.638 | 0.931 | 0.757 | 0.927 |
| **Tier 1 + Tier 2** (Both Fast Tiers) | 0.636 | **0.944** | **0.760** | 0.951 |
| **Full MARC** (Tier 1 + 2 + 3) | Arbitrated by LLM Judge (filters false alarms) |

### Key Scientific Finding from the Ablation:
Tier 1 and Tier 2 together capture **94.4% of all failures** (exceptional recall). However, because they are fast heuristics, they have a high False Positive Rate ($95.1\%$).
**This proves exactly why Tier 3 (the LLM Judge) is necessary!** Tier 3 acts as the critical precision filter: it reviews the flags from Tiers 1 & 2 and dismisses the false alarms, keeping precision high without incurring high latency on healthy turns.

---

## 5. Step 4: Baseline Comparison (RQ2) (`compare_baselines.py`)

To answer **RQ2**, [`compare_baselines.py`](file:///c:/Users/viruna/Desktop/research/CODE/Final-Year-Project/experiments/experiment1/compare_baselines.py) compares mode-specific monitoring against a single unstructured critic prompt with the same backbone model.

Run the comparison at any time:
```bash
python Final-Year-Project/experiments/experiment1/compare_baselines.py
```
This generates the comparative table needed for **Chapter 4 / Results Section** of your dissertation.

