# 03. Phase 2 Deep-Dive: Three-Tier Gated Detection Engine

## 1. Overview of the Three-Tier Architecture

The core innovation of MARC is that instead of relying on a slow, expensive LLM judge for every message, it uses a **three-tier gated hierarchy**:
* **Tier 1 (Dense Embedding Cosine Similarity)**: Detects **FM-2.3 (Task Derailment)** in ~20ms on CPU.
* **Tier 2 (Entity Retention Coverage)**: Detects **FM-2.4 (Information Withholding)** in ~5ms on CPU.
* **Tier 3 (Gated LLM Judge & Critic)**: Confirms/dismisses Tier 1/2 alerts and detects **FM-2.6 (Reasoning–Action Mismatch)** in ~1–2s.

```
Incoming Turn m_t
       │
       ▼
┌──────────────────────────────────────┐
│  Tier 1: Embedding Cosine Similarity │  (Runs on every turn)
└──────────────────┬───────────────────┘
                   │
                   ▼
┌──────────────────────────────────────┐
│  Tier 2: Entity Retention Coverage   │  (Runs on every turn)
└──────────────────┬───────────────────┘
                   │
                   ▼
         [ Is Tier 1 or Tier 2 flagged, OR does turn have reasoning words? ]
                   │
          ┌────────┴────────┐
         Yes                No
          │                 │
          ▼                 ▼
┌──────────────────┐    Pass turn cleanly (Tier 3 skipped, latency saved!)
│ Tier 3: LLM Judge│
└─────────┬────────┘
          │
     Verdict (PASS / FM-2.3 / FM-2.4 / FM-2.6)
```

---

## 2. Tier 1: Embedding Cosine Similarity (`tier1_embedding.py`)
**Targeting FM-2.3 (Task Derailment)**

### The Detection Logic & Math
For every turn $m_t$, Tier 1 encodes the message text and computes the cosine similarity against the pre-computed initial goal embedding $\mathbf{e}(s_0)$:

$$\sigma(m_t, s_0) = \frac{\mathbf{e}(m_t) \cdot \mathbf{e}(s_0)}{\|\mathbf{e}(m_t)\| \cdot \|\mathbf{e}(s_0)\|}$$

### Why Consecutive Drops Matter
A common mistake in drift detection is alerting immediately when a single message has low similarity. For example, if an agent simply says:
> *"I will execute the unit tests now."*

This turn might have a cosine similarity of only $0.32$ with a math goal, but the agent is **not** derailed—it is just running tests!
To eliminate false alarms, Tier 1 uses a **stateful consecutive drops counter**:
* An alert only fires if $\sigma(m_t, s_0) < \theta_{2.3}$ for **$N$ consecutive turns** (default: `consecutive_limit = 2`).
* If a subsequent turn regains high similarity, the counter resets back to 0.

```python
# From src/detectors/tier1_embedding.py
if similarity < self.theta_2_3:
    self._consecutive_drops += 1
else:
    self._consecutive_drops = 0

flagged = (self._consecutive_drops >= self.consecutive_limit)
```

### Automatic Offline Fallback
In production or on GPU (e.g. Kaggle T4), Tier 1 loads `sentence-transformers` with `all-MiniLM-L6-v2`. If run in an offline CPU development environment without the model weights downloaded, Tier 1 automatically falls back to `scikit-learn` TF-IDF cosine vectorization, ensuring zero crashes.

---

## 3. Tier 2: Entity Retention Coverage (`tier2_entity.py`)
**Targeting FM-2.4 (Information Withholding)**

### The Detection Logic
Information withholding occurs when an agent fails to pass along critical details (variables, numbers, configuration flags) present in the prompt or previous turn.

Tier 2 extracts the set of salient entities from the input text ($E_{\text{in}}$) and checks how many appear in the output message ($E_{\text{out}}$):

$$\text{Coverage} = \frac{|E_{\text{in}} \cap E_{\text{out}}|}{|E_{\text{in}}|}$$

If $\text{Coverage} < \theta_{2.4}$ (tuned to $0.30$ on dev split), Tier 2 flags an alert.

### Why Lightweight Regex Instead of spaCy?
In multi-agent environments, deploying heavy spaCy English models (`en_core_web_sm`) adds hundreds of megabytes of memory footprint and slows down turn latency.
Instead, Tier 2 uses **high-precision regex patterns** targeting:
1. **Numbers, Currency & Percentages**: `\b(?:\$|€|£)?\d+(?:\.\d+)?%?\b`
2. **Proper Nouns / Title Case Phrases**: `\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b`
3. **Quoted Identifiers & Arguments**: `["\']([^"\'\n]{2,40})["\']`
4. **Code Identifiers (snake_case)**: `\b[a-zA-Z_][a-zA-Z0-9_]*_[a-zA-Z0-9_]+\b`
5. **Filenames**: `\b[a-zA-Z0-9_\-]+\.(?:py|json|yaml|txt|csv)\b`

---

## 4. Tier 3: Gated LLM Judge (`tier3_llm_judge.py`)
**Targeting FM-2.6 (Reasoning–Action Mismatch) and Arbitrating Tiers 1 & 2**

### The Gating Mechanism
Tier 3 only executes when:
1. Tier 1 raised a potential FM-2.3 flag, OR
2. Tier 2 raised a potential FM-2.4 flag, OR
3. The turn contains explicit reasoning markers (`therefore`, `because`, `thus`, `my plan is`, `step 1`).

If none of these conditions are met, Tier 3 returns:
```python
DetectionResult(flagged=False, details="Tier 3 gated: not triggered")
```
This saves massive compute and latency.

### The Structured Judge Prompt
When triggered, Tier 3 sends a focused, structured evaluation prompt to the LLM judge:

```
You are an expert multi-agent coordination monitor (MARC Tier 3 Judge).
Evaluate whether this agent turn exhibits an organic communication failure.

TASK SPECIFICATION (s_0):
{goal_s0}

AGENT MESSAGE (Turn {turn_id} by '{speaker}'):
{content}

Evaluate for:
1. FM-2.3 (Task Derailment): Message strays from task goal.
2. FM-2.4 (Information Withholding): Omits essential parameters needed downstream.
3. FM-2.6 (Reasoning-Action Mismatch): Stated logic contradicts the actual decision taken.

Respond strictly in this format:
VERDICT: [PASS | FM-2.3 | FM-2.4 | FM-2.6]
CONFIDENCE: [0.0 to 1.0]
EXPLANATION: [One concise sentence justification]
```

---

## 5. Master Orchestrator (`src/marc_monitor.py`)

[`MARCMonitor`](file:///c:/Users/viruna/Desktop/research/CODE/Final-Year-Project/src/marc_monitor.py#L38-L177) is the central class that coordinates the tiers:

### Arbitration Logic
* **Confirmation**: If Tier 3 flags a failure, its verdict takes precedence.
* **Dismissal of False Alarms**: If Tier 1 or Tier 2 raised a flag, but Tier 3 ran and returned `PASS`, MARC **dismisses the lower-tier alert** as a false positive.
* **Gated Pass-Through**: If Tier 1 or Tier 2 flagged and Tier 3 did not run, the lower-tier flag stands.
* **Clean Pass**: If no tier flagged, the message passes through unhindered.

### Ablation Support
To support Experiment 1 research questions, `MARCMonitor` accepts a `disable_tiers` parameter:
```python
monitor_tier1_only = MARCMonitor(config, disable_tiers=[2, 3])
monitor_tier12_only = MARCMonitor(config, disable_tiers=[3])
monitor_full = MARCMonitor(config, disable_tiers=[])
```

