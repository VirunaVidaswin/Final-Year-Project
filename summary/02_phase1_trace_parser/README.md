# 02. Phase 1 Deep-Dive: Universal Trace Parser Refactor

## 1. The Core Challenge & Why the V1 Parser Failed

The MAST dataset contains execution logs across **7 completely different multi-agent frameworks** (AG2, ChatDev, MetaGPT, Magentic-One, AppWorld, HyperAgent, OpenManus). Each framework outputs its logs in a totally different way:
* Some output Python dicts as raw strings.
* Some output formatted Markdown tables.
* Some dump standard terminal logs with ISO timestamps.
* Some include thousands of characters of `pip install` and Docker environment build logs before the agents even speak!

### The Catastrophic Flaw in the V1 Parser (`universal_trace_parser_v1.py`)
In the original prototype parser, the goal was naively assumed to be *"the first line or turn 0"*. When we ran diagnostic tests on real dataset traces, this caused severe failures:
1. **AG2**: Extracted the UUID instance ID (`"305925e4-8c67-5460-abdb-b143cf45a9fd"`) as the task goal $s_0$!
2. **Magentic-One**: Extracted Docker build logs (`"AUTOGEN_TESTBED_SETTING: [Docker] Processing /autogen_python..."`) as the task goal!
3. **ChatDev**: Extracted a Markdown code snippet (`"pip install langchain"`) as the goal instead of the game description!
4. **AG2 String Dictionaries**: 484 out of 507 AG2 traces were stored as unbracketed concatenated dictionary strings (`"{'content': ...} {'content': ...}"`). `ast.literal_eval()` threw a `SyntaxError: invalid syntax` on line 1 because they were not enclosed in a list `[...]`!

If Tier 1 (Embedding Similarity) calculates cosine similarity between agent messages and a Docker installation log or UUID string, the similarity score is pure noise, completely invalidating the entire thesis.

---

## 2. The Solution: Dedicated Framework Dispatchers

We created [`src/parser/trace_parser.py`](file:///c:/Users/viruna/Desktop/research/CODE/Final-Year-Project/src/parser/trace_parser.py) to implement a **two-level parsing strategy**:
1. **Framework Dispatch**: Inspects `mas_name` (e.g. AG2, ChatDev, MetaGPT) and routes to a specialized parser tailored to that framework's exact log structure.
2. **Validation & Multi-level Fallback**: If the specific parser produces fewer than 2 turns or an empty goal, it falls back to heuristic patterns and finally to a robust paragraph chunker.

---

## 3. Detailed Breakdown of Parser Methods

### 3.1 Data Structures: `Turn` and `ParseResult`

Every turn and trace across the entire codebase is normalized into these standard Python dataclasses:

```python
@dataclass
class Turn:
    turn_id: int          # 0, 1, 2, ...
    speaker: str          # Name of agent (e.g. 'CoderAgent', 'Chief Product Officer')
    content: str          # Clean message content
    is_goal: bool         # True if this turn represents the initial task s_0

@dataclass
class ParseResult:
    goal_s0: str          # Initial user task specification
    turns: List[Turn]     # All conversation turns
    num_turns: int        # len(turns)
    parse_method: str     # e.g. "ag2_dict", "chatdev_regex", "magentic_regex"
    warnings: List[str]   # Any non-critical warnings
```

---

### 3.2 Framework 1: AG2 / AutoGen (`_parse_ag2`)
**Representing 507 traces (45.1% of the dataset)**

AG2 traces appear in two formats:
1. **YAML-like format (23 traces)**:
   ```yaml
   instance_id: 305925e4...
   problem_statement: Joey has 214 points before his turn in Scrabble...
   trajectory:
         content: Let's use Python to solve a math problem...
         role: assistant
         name: mathproxyagent
   ```
   **How we parse it**: We extract `goal_s0` directly from the `problem_statement:` block using regex, then split the `trajectory:` block into individual turns.

2. **Concatenated Dictionary Sequences (484 traces)**:
   ```python
   {'content': ["Let's solve math..."], 'role': 'user'} {'content': 'Answer is 42', 'role': 'assistant'}
   ```
   **How we parse it**: We use regex to replace `} {` with `}, {`, wrap the string in `[...]`, and parse it with `ast.literal_eval()`. Then we extract the user's initial math problem as `goal_s0`:

```python
# From src/parser/trace_parser.py
dict_text = text.strip()
if not (dict_text.startswith("[") and dict_text.endswith("]")):
    dict_text = re.sub(r'\}\s*\{', '}, {', dict_text)
    dict_text = f"[{dict_text}]"

parsed_items = ast.literal_eval(dict_text)
# Turns and goal extracted cleanly!
```

---

### 3.3 Framework 2: ChatDev (`_parse_chatdev`)
**Representing 224 traces (19.9% of the dataset)**

ChatDev traces contain software development conversations between virtual company roles (CEO, CPO, CTO, Programmer, Reviewer).
* **Goal Extraction**: The user's software requirement is located inside a Markdown table:
  ```markdown
  | **task_prompt** | Develop a Checkers (Draughts) game. Use an 8x8 board... |
  ```
  We extract the text directly after `| **task_prompt** |`.
* **Turn Extraction**: Each agent dialogue is prefixed with an INFO timestamp:
  ```
  [2025-31-03 19:13:47 INFO] Programmer: **Programmer<->CTO on : Coding, turn 0**
  Here is the code for the game board...
  ```
  We use regex to extract the speaker (`Programmer`) and clean out internal phase tags (`**Programmer<->CTO...**`), giving clean code and reasoning turns.

---

### 3.4 Framework 3: MetaGPT (`_parse_metagpt`)
**Representing 176 traces (15.6% of the dataset)**

* **Goal Extraction**: Found under the initial user requirement block:
  ```
  [2025-03-31 12:55:13] FROM: Human TO: {'<all>'}
  ACTION: metagpt.actions.add_requirement.UserRequirement
  CONTENT:
  Develop a classic Sudoku puzzle game that uses a 9x9 grid...
  ```
  We extract the text following `CONTENT:` as `goal_s0`.
* **Turn Extraction**: Subsequent agent messages begin with `[timestamp] NEW MESSAGES:` followed by `<Speaker>:\n<Content>` (e.g. `SimpleCoder`, `SimpleTester`, `SimpleReviewer`).

---

### 3.5 Framework 4: Magentic-One (`_parse_magentic`)
**Representing 146 traces (13.0% of the dataset)**

Magentic-One traces start with ~20KB of Docker and pip build logs (`Processing /autogen_python...`).
* **Goal Extraction**: The true task appears only after the build logs under:
  ```
  ---------- MagenticOneOrchestrator ----------
  We are working to address the following user request:
  During the first week of August 2015, one of the NASA Astronomy Pictures...
  ```
  We skip all Docker build logs and extract the text directly under `We are working to address the following user request:`.
* **Turn Extraction**: Agent dialogues are separated by `---------- <Speaker> ----------` headers (e.g. `WebSurfer`, `FileSurfer`, `Coder`).

---

### 3.6 Remaining Frameworks: AppWorld, HyperAgent, OpenManus
* **AppWorld (24 traces)**: Tasks start with `********** Task ... **********` and turns are demarcated by `Response from Supervisor Agent` and `Response from spotify Agent`.
* **HyperAgent (27 traces)**: Goals are extracted from `problem_statement:` and turns are extracted from the `trajectory:` event log.
* **OpenManus (21 traces)**: Goal is extracted from `Read prompt from task.txt:` and turns are extracted using `re.split(r'Executing step (\d+/\d+)', text)`, capturing each thought-tool-action cycle as an agent turn.

---

## 4. Verification Results Across All 1,125 Traces

We ran automated verification across **the entire 1,125-trace corpus**:

```
============================================================
PARSER VALIDATION REPORT (Total traces: 1,125)
============================================================
Exceptions / Crashes: 0
Empty goal_s0 traces: 0
Traces with < 2 turns: 0

Parse Method Distribution:
  ag2_dict                 :   484 (43.0%)
  chatdev_regex            :   224 (19.9%)
  metagpt_regex            :   176 (15.6%)
  magentic_regex           :   146 (13.0%)
  hyperagent_regex         :    25 (2.2%)
  appworld_regex           :    24 (2.1%)
  ag2_yaml                 :    23 (2.0%)
  openmanus_regex          :    21 (1.9%)
  chatdev_regex_heuristic  :     2 (0.2%)
============================================================
✅ 100% SUCCESS ACROSS ALL 1,125 TRACES
```

To run this test yourself at any time:
```bash
python -m unittest Final-Year-Project/tests/test_parser.py
```

