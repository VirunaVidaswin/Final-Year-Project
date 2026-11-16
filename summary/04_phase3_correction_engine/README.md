# 04. Phase 3 Deep-Dive: Correction Prompt Engine

## 1. Why In-Place Correction Prompts?

In multi-agent LLM systems, simply detecting an error is not enough. You must decide what to do when an error occurs:
* **Option A (Pipeline Abortion)**: Kill the execution immediately.
  * *Disadvantage*: Wastes all time and tokens spent up to that point. In a 30-turn pipeline, failing at turn 20 wastes 66% of the compute.
* **Option B (Pipeline Redesign)**: Force developers to rebuild their entire multi-agent framework from scratch with custom control flow.
  * *Disadvantage*: Incompatible with existing frameworks like AutoGen, ChatDev, and MetaGPT.
* **Option C (MARC In-Place Realignment)**:
  * When MARC intercepts a faulty turn $m_t$, it blocks $m_t$ from reaching downstream agents.
  * It injects a **grounded, mode-specific Correction Prompt** back to the originating agent.
  * The agent regenerates the message ($m'_t$), and only the corrected message is forwarded.

```
Agent A emits faulty message m_t
       │
       ▼
[ MARC Monitor intercepts & detects failure ]
       │
       ▼
MARC sends Mode-Specific Correction Prompt p_t to Agent A
       │
       ▼
Agent A regenerates corrected message m'_t
       │
       ▼
[ MARC verifies m'_t ]
       │
       ▼
Forward m'_t to Agent B (Agent B never sees the fault!)
```

---

## 2. Mode-Specific Realignment Templates

Generic critiques like *"Your answer is wrong, try again"* often cause the agent to repeat the exact same mistake.
[`CorrectionEngine`](file:///c:/Users/viruna/Desktop/research/CODE/Final-Year-Project/src/correction/correction_engine.py#L12-L73) generates grounded prompts tailored to the specific failure mode detected:

### FM-2.3: Task Derailment Correction Prompt
When an agent drifts off-topic, the prompt grounds it explicitly in the user's original goal ($s_0$):
```
[MARC MONITOR ALERT: Task Derailment Detected]
Your previous message has drifted from the original task specification.
ORIGINAL GOAL: "{goal}"
DETECTION DETAILS: {details}
INSTRUCTION: Please regenerate your response to directly address this goal without tangential drift.
```

### FM-2.4: Information Withholding Correction Prompt
When an agent drops vital parameters or entities, the prompt instructs the agent to restore the missing data:
```
[MARC MONITOR ALERT: Information Withholding Detected]
Your previous message omitted critical parameters or entities present in the input context.
DETECTION DETAILS: {details}
INSTRUCTION: Please regenerate your response ensuring all key input parameters, data, and constraints are preserved downstream.
```

### FM-2.6: Reasoning–Action Mismatch Correction Prompt
When an agent's code/action contradicts its stated thoughts, the prompt highlights the logical discrepancy:
```
[MARC MONITOR ALERT: Reasoning-Action Mismatch Detected]
Your previous message contains a logical inconsistency where the stated reasoning contradicts the action or decision.
DETECTION DETAILS: {details}
INSTRUCTION: Please regenerate your response ensuring your final action strictly aligns with your stated reasoning.
```

---

## 3. Code Implementation (`src/correction/correction_engine.py`)

```python
class CorrectionEngine:
    """Mode-specific Correction Prompt generator for real-time MAS realignment."""

    def generate_prompt(
        self,
        failure_mode: str,
        turn: Any,
        goal_s0: str,
        detection_details: Optional[str] = None
    ) -> str:
        mode = (failure_mode or "").upper().strip()
        template = self.TEMPLATES.get(mode)

        if not template:
            return (
                f"[MARC MONITOR ALERT: Communication Failure Detected]\n"
                f"Please review and regenerate your response to ensure alignment with goal: \"{goal_s0[:300]}\"."
            )

        details = detection_details or "Confidence threshold exceeded."
        goal_summary = (goal_s0[:400] + "...") if len(goal_s0) > 400 else goal_s0

        return template.format(
            goal=goal_summary,
            details=details
        )
```

In Experiment 2, this targeted guidance increased task recovery from **33.3% (with self-verification)** and **66.7% (with blind resampling)** up to **85.0%**!

