"""
MARC: Author Annotation App (Cloud-Ready, Self-Contained)
Rich Streamlit app for the author to annotate all 64 gold-standard traces.

Zero external `src/` dependencies — includes an inline multi-framework trace parser
and Download/Upload CSV buttons for Streamlit Community Cloud deployment.

Expected files in the same folder (or in ./data/):
    - marc_gold_standard.jsonl
    - marc_gold_standard_review.csv

Run locally with:
    streamlit run author_annotate_cloud.py

Author: Viruna (RGU 2331420 / IIT 20231903)
Project: MARC — Multi-Agent Realignment and Correction
"""

import ast
import datetime
import html
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

# ─── Paths (cloud-first: same folder, with ./data/ fallback for local repo) ───
HERE = Path(__file__).parent.resolve()
if (HERE / "marc_gold_standard.jsonl").exists():
    DATA_DIR = HERE
elif (HERE / "data" / "marc_gold_standard.jsonl").exists():
    DATA_DIR = HERE / "data"
else:
    DATA_DIR = HERE

JSONL_PATH = DATA_DIR / "marc_gold_standard.jsonl"
CSV_PATH = DATA_DIR / "marc_gold_standard_review.csv"
HINTS_PATH = DATA_DIR / "gemini_hints.csv"
ALT_HINTS_PATHS = [
    DATA_DIR / "gemini_hydrogen_annotations.csv",
    HERE.parent / "gemini_hydrogen_annotations.csv",
]

STATUS_ICON = {"done": "✅", "inprogress": "🟡", "untouched": "⬜"}

MODE_DESCRIPTIONS = {
    "FM-2.3": "**FM-2.3 — Task Derailment / Specification Drift**: Agents deviate from the original task specification $s_0$, pursue unrequested subtasks, or lose track of core constraints.",
    "FM-2.4": "**FM-2.4 — Information Withholding / Context Loss**: An agent fails to pass critical information, intermediate results, or constraints to downstream agents, causing silent errors.",
    "FM-2.6": "**FM-2.6 — Reasoning–Action Mismatch / Premature Termination**: Agents state a plan or claim completion/verification without actually executing or verifying the required action.",
}

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MARC Author Annotation (Cloud)",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
.goal-box {
    background: #1e3a5f;
    border-left: 4px solid #4a9eff;
    border-radius: 6px;
    padding: 14px 18px;
    margin: 8px 0 16px 0;
    color: #e8f4fd;
    font-size: 0.93em;
    line-height: 1.55;
    white-space: pre-wrap;
    word-wrap: break-word;
}
.trace-header {
    background: linear-gradient(135deg, #0f2d4a 0%, #163b5c 100%);
    border: 1px solid #2b547e;
    border-radius: 8px;
    padding: 14px 18px;
    margin-bottom: 14px;
    color: #f0f6fc;
    line-height: 1.7;
}
.badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 0.82em;
    font-weight: 600;
    margin-right: 6px;
}
.badge-mode { background: #7c2d12; color: #fed7aa; border: 1px solid #c2410c; }
.badge-fw   { background: #1e3a8a; color: #bfdbfe; border: 1px solid #3b82f6; }
.badge-bm   { background: #14532d; color: #bbf7d0; border: 1px solid #22c55e; }
.turn-card-header {
    font-weight: 700;
    color: #60a5fa;
    margin-bottom: 4px;
}
.gemini-hint-box {
    background: #1e293b;
    border-left: 4px solid #a855f7;
    border-radius: 6px;
    padding: 12px 16px;
    margin: 8px 0 16px 0;
    color: #f3e8ff;
    font-size: 0.92em;
    line-height: 1.5;
}
.save-info { font-size: 0.78em; color: #9ca3af; }
</style>
""",
    unsafe_allow_html=True,
)


# ─── Inline Multi-Framework Trace Parser ──────────────────────────────────────
def _make_turn(turn_id: int, speaker: str, content: str, is_goal: bool = False) -> dict:
    return {
        "turn_id": turn_id,
        "speaker": speaker.strip() or f"Agent_{turn_id}",
        "content": content.strip(),
        "is_goal": is_goal,
    }


def _parse_ag2(text: str) -> Optional[dict]:
    turns: List[dict] = []
    goal_s0 = ""

    # 1. YAML-like header format
    if "problem_statement:" in text:
        m_goal = re.search(
            r"problem_statement:\s*\n*(.*?)(?=\n[a-zA-Z_]+:|\Z)", text, re.DOTALL
        )
        if m_goal:
            goal_s0 = m_goal.group(1).strip()

        m_traj = re.search(r"trajectory:\s*\n(.*)", text, re.DOTALL)
        if m_traj:
            items = re.split(r"\n\s*content:\s*\n", m_traj.group(1))
            for idx, item in enumerate(items):
                if not item.strip():
                    continue
                role_m = re.search(r"\n\s*role:\s*([^\n]+)", item)
                name_m = re.search(r"\n\s*name:\s*([^\n]+)", item)
                role = role_m.group(1).strip() if role_m else "assistant"
                name = name_m.group(1).strip() if name_m else f"Agent_{idx}"
                speaker = name or role
                content_clean = re.sub(
                    r"\n\s*(?:role|name):\s*[^\n]+", "", item
                ).strip()
                turns.append(
                    _make_turn(
                        len(turns), speaker, content_clean, len(turns) == 0 and not goal_s0
                    )
                )

        if not goal_s0 and turns:
            goal_s0 = turns[0]["content"]
            turns[0]["is_goal"] = True

        if len(turns) >= 2 and goal_s0:
            return {
                "goal_s0": goal_s0,
                "turns": turns,
                "num_turns": len(turns),
                "parse_method": "ag2_yaml",
            }

    # 2. Dictionary sequence format
    dict_text = text.strip()
    if not (dict_text.startswith("[") and dict_text.endswith("]")):
        dict_text = re.sub(r"\}\s*\{", "}, {", dict_text)
        dict_text = f"[{dict_text}]"

    parsed_items = None
    try:
        parsed_items = ast.literal_eval(dict_text)
    except Exception:
        try:
            parsed_items = json.loads(dict_text)
        except Exception:
            parsed_items = None

    if isinstance(parsed_items, list) and len(parsed_items) >= 1:
        turns = []
        for idx, item in enumerate(parsed_items):
            if not isinstance(item, dict):
                continue
            speaker = str(
                item.get("name") or item.get("role") or f"Agent_{idx}"
            ).strip()
            raw_c = item.get("content") or item.get("message") or ""
            if isinstance(raw_c, list):
                content = "\n".join(str(x) for x in raw_c).strip()
            else:
                content = str(raw_c).strip()
            turns.append(_make_turn(len(turns), speaker, content, idx == 0))

        if len(turns) >= 2:
            first_content = turns[0]["content"]
            prob_m = re.search(
                r"Problem:\s*\n*(.*?)(?=\n\n|\Z)", first_content, re.DOTALL
            )
            goal_s0 = prob_m.group(1).strip() if prob_m else first_content
            return {
                "goal_s0": goal_s0,
                "turns": turns,
                "num_turns": len(turns),
                "parse_method": "ag2_dict",
            }

    return None


def _parse_chatdev(text: str) -> Optional[dict]:
    goal_s0 = ""
    m_goal = re.search(r"\|\s*\*\*task_prompt\*\*\s*\|\s*([^|\n]+)", text)
    if not m_goal:
        m_goal = re.search(r"\*\*task_prompt\*\*[:\s]+([^\n]+)", text)
    if m_goal:
        goal_s0 = m_goal.group(1).strip()

    pattern = re.compile(
        r"\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} INFO\] ([A-Za-z\s]+?):\s*(.*?)"
        r"(?=\n\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} INFO\]|\Z)",
        re.DOTALL,
    )
    turns: List[dict] = []
    for m in pattern.finditer(text):
        speaker = m.group(1).strip()
        content = m.group(2).strip()
        if speaker.lower() in [
            "system",
            "http request",
            "flask app",
            "openai_usage_info receive",
        ]:
            continue
        content = re.sub(r"^\*\*[^*]+<->[^*]+\*\*\s*", "", content).strip()
        if content:
            turns.append(_make_turn(len(turns), speaker, content, False))

    if not goal_s0 and turns:
        goal_s0 = turns[0]["content"]
        turns[0]["is_goal"] = True

    if len(turns) >= 2 and goal_s0:
        return {
            "goal_s0": goal_s0,
            "turns": turns,
            "num_turns": len(turns),
            "parse_method": "chatdev_regex",
        }
    return None


def _parse_metagpt(text: str) -> Optional[dict]:
    goal_s0 = ""
    m_human = re.search(
        r"FROM:\s*Human.*?CONTENT:\s*\n(.*?)(?=\n\[\d{4}|\n-+\n|\n===|\Z)",
        text,
        re.DOTALL,
    )
    if m_human:
        goal_s0 = m_human.group(1).strip()
    else:
        m_req = re.search(
            r"UserRequirement.*?CONTENT:\s*\n(.*?)(?=\n\[\d{4}|\n-+\n|\n===|\Z)",
            text,
            re.DOTALL,
        )
        if m_req:
            goal_s0 = m_req.group(1).strip()

    turns: List[dict] = []
    if goal_s0:
        turns.append(_make_turn(0, "Human", goal_s0, True))

    pattern = re.compile(
        r"\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\] NEW MESSAGES:\s*\n+([A-Za-z0-9_]+):\s*(.*?)"
        r"(?=\n-+\n|\n\[\d{4}-\d{2}-\d{2}|\Z)",
        re.DOTALL,
    )
    matches = list(pattern.finditer(text))
    if matches:
        for m in matches:
            speaker = m.group(1).strip()
            content = m.group(2).strip()
            if speaker not in ["CONTENT", "ACTION", "MESSAGES"] and content:
                turns.append(_make_turn(len(turns), speaker, content, False))
    else:
        pattern2 = re.compile(
            r"\n([A-Za-z0-9_]+):\s*(.*?)(?=\n[A-Za-z0-9_]+:|\n\[\d{4}|\Z)",
            re.DOTALL,
        )
        for m in pattern2.finditer(text):
            speaker = m.group(1).strip()
            content = m.group(2).strip()
            if (
                speaker not in ["CONTENT", "ACTION", "MESSAGES", "Human"]
                and len(content) > 10
            ):
                turns.append(_make_turn(len(turns), speaker, content, False))

    if not goal_s0 and turns:
        goal_s0 = turns[0]["content"]
        turns[0]["is_goal"] = True

    if len(turns) >= 2 and goal_s0:
        return {
            "goal_s0": goal_s0,
            "turns": turns,
            "num_turns": len(turns),
            "parse_method": "metagpt_regex",
        }
    return None


def _parse_magentic(text: str) -> Optional[dict]:
    goal_s0 = ""
    m_goal = re.search(
        r"We are working to address the following user request:\s*\n*(.*?)(?=\n\n|\n----------|\Z)",
        text,
        re.DOTALL,
    )
    if m_goal:
        goal_s0 = m_goal.group(1).strip()
    else:
        m_alt = re.search(
            r"MagenticOneOrchestrator\s*----------\s*\n*(.*?)(?=\n----------|\Z)",
            text,
            re.DOTALL,
        )
        if m_alt:
            goal_s0 = m_alt.group(1).strip()

    pattern = re.compile(
        r"----------\s*([A-Za-z0-9_\-\s]+?)\s*----------\s*\n(.*?)(?=\n----------|\Z)",
        re.DOTALL,
    )
    turns: List[dict] = []
    for m in pattern.finditer(text):
        speaker = m.group(1).strip()
        content = m.group(2).strip()
        if content:
            turns.append(
                _make_turn(len(turns), speaker, content, len(turns) == 0 and not goal_s0)
            )

    if not goal_s0 and turns:
        goal_s0 = turns[0]["content"]
        turns[0]["is_goal"] = True

    if len(turns) >= 2 and goal_s0:
        return {
            "goal_s0": goal_s0,
            "turns": turns,
            "num_turns": len(turns),
            "parse_method": "magentic_regex",
        }
    return None


def _parse_hyperagent(text: str) -> Optional[dict]:
    goal_s0 = ""
    m_goal = re.search(
        r"problem_statement:\s*\n*(.*?)(?=\n[a-z_]+:|\Z)", text, re.DOTALL
    )
    if m_goal:
        goal_s0 = m_goal.group(1).strip()

    turns: List[dict] = []
    m_traj = re.search(r"trajectory:\s*\n(.*)", text, re.DOTALL)
    if m_traj:
        lines = [l.strip() for l in m_traj.group(1).split("\n") if l.strip()]
        current_speaker = "HyperAgent"
        current_content: List[str] = []
        for line in lines:
            spk_m = re.match(
                r"^([A-Za-z0-9_\-]+)\s*-\s*(?:INFO|WARNING|ERROR)?\s*-\s*(.*)", line
            )
            if spk_m:
                if current_content:
                    turns.append(
                        _make_turn(
                            len(turns), current_speaker, "\n".join(current_content), False
                        )
                    )
                    current_content = []
                current_speaker = spk_m.group(1).strip()
                current_content.append(spk_m.group(2).strip())
            else:
                current_content.append(line)
        if current_content:
            turns.append(
                _make_turn(len(turns), current_speaker, "\n".join(current_content), False)
            )

    if not goal_s0 and turns:
        goal_s0 = turns[0]["content"]
        turns[0]["is_goal"] = True

    if len(turns) >= 2 and goal_s0:
        return {
            "goal_s0": goal_s0,
            "turns": turns,
            "num_turns": len(turns),
            "parse_method": "hyperagent_regex",
        }
    return None


def _parse_openmanus(text: str) -> Optional[dict]:
    goal_s0 = ""
    m_goal = re.search(r"Read prompt from task\.txt:\s*([^\n]+)", text)
    if m_goal:
        goal_s0 = m_goal.group(1).strip()

    parts = re.split(r"Executing step (\d+/\d+)", text)
    turns: List[dict] = []
    for i in range(1, len(parts), 2):
        step_num = parts[i].strip()
        content = parts[i + 1].strip() if i + 1 < len(parts) else ""
        if content:
            turns.append(_make_turn(len(turns), f"Manus_Step_{step_num}", content, False))

    if not goal_s0 and turns:
        goal_s0 = turns[0]["content"]
        turns[0]["is_goal"] = True

    if len(turns) >= 2 and goal_s0:
        return {
            "goal_s0": goal_s0,
            "turns": turns,
            "num_turns": len(turns),
            "parse_method": "openmanus_regex",
        }
    return None


def _parse_fallback(text: str) -> dict:
    paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 30]
    if not paragraphs:
        paragraphs = [p.strip() for p in text.split("\n") if len(p.strip()) > 20]
    if not paragraphs:
        paragraphs = [text[i : i + 2000] for i in range(0, len(text), 2000)]

    turns: List[dict] = []
    for idx, para in enumerate(paragraphs):
        lines = para.split("\n", 1)
        first_line = lines[0].strip()
        if ":" in first_line and len(first_line.split(":")[0]) < 30:
            speaker, rest = first_line.split(":", 1)
            content = rest.strip() + ("\n" + lines[1].strip() if len(lines) > 1 else "")
        else:
            speaker = f"Segment_{idx}"
            content = para
        turns.append(_make_turn(idx, speaker, content, idx == 0))

    goal_s0 = turns[0]["content"][:800] if turns else ""
    return {
        "goal_s0": goal_s0,
        "turns": turns,
        "num_turns": len(turns),
        "parse_method": "fallback_chunker",
    }


def parse_trace_inline(raw_text: str, framework: str = "") -> dict:
    """Self-contained multi-framework trace parser."""
    if not raw_text or not isinstance(raw_text, str) or not raw_text.strip():
        return {"goal_s0": "", "turns": [], "num_turns": 0, "parse_method": "empty"}

    text = raw_text.strip()
    fw = (framework or "").strip().lower()

    dispatch = [
        ("ag2" in fw or "autogen" in fw, _parse_ag2),
        ("chatdev" in fw, _parse_chatdev),
        ("metagpt" in fw, _parse_metagpt),
        ("magentic" in fw, _parse_magentic),
        ("hyperagent" in fw, _parse_hyperagent),
        ("openmanus" in fw or "manus" in fw, _parse_openmanus),
    ]
    for cond, fn in dispatch:
        if cond:
            res = fn(text)
            if res:
                return res

    # Heuristic fallback across patterns
    if "{" in text and "content" in text:
        res = _parse_ag2(text)
        if res:
            res["parse_method"] += "_heuristic"
            return res
    if "task_prompt" in text.lower():
        res = _parse_chatdev(text)
        if res:
            res["parse_method"] += "_heuristic"
            return res
    if "FROM: Human" in text or "NEW MESSAGES:" in text:
        res = _parse_metagpt(text)
        if res:
            res["parse_method"] += "_heuristic"
            return res
    if "MagenticOneOrchestrator" in text or "----------" in text:
        res = _parse_magentic(text)
        if res:
            res["parse_method"] += "_heuristic"
            return res

    return _parse_fallback(text)


# ─── Data Loading & Persistence ───────────────────────────────────────────────
@st.cache_data
def load_jsonl():
    if not JSONL_PATH.exists():
        return None, f"JSONL not found at `{JSONL_PATH}`"
    records = []
    with open(JSONL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records, None


@st.cache_data
def parse_all_traces(records_json: str) -> List[dict]:
    records = json.loads(records_json)
    parsed = []
    for r in records:
        text = r.get("full_trajectory_text", "")
        mas = r.get("mas_name", "")
        try:
            parsed.append(parse_trace_inline(text, mas))
        except Exception as e:
            parsed.append(
                {
                    "goal_s0": f"[Parse error: {e}]",
                    "turns": [],
                    "num_turns": 0,
                    "parse_method": "error",
                }
            )
    return parsed


def load_csv():
    if CSV_PATH.exists():
        try:
            df = pd.read_csv(CSV_PATH, encoding="utf-8")
            return df, None
        except Exception as e:
            return None, str(e)
    return None, "missing"


def create_csv_from_jsonl(records: List[dict]) -> pd.DataFrame:
    rows = []
    for r in records:
        rows.append(
            {
                "trace_id": r.get("trace_id"),
                "mas_name": r.get("mas_name", ""),
                "benchmark": r.get("benchmark", ""),
                "sampled_for": r.get("sampled_for", ""),
                "human_verified_label": "",
                "human_onset_turn_t": "",
                "human_notes": "",
                "char_length": r.get("char_length", 0),
                "text_preview": r.get("full_trajectory_text", "")[:300],
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(CSV_PATH, index=False, encoding="utf-8")
    return df


def save_annotation(
    df: pd.DataFrame,
    trace_id: int,
    mas_name: str,
    label: Optional[str],
    onset: Optional[int],
    notes: str,
) -> Tuple[pd.DataFrame, Optional[str]]:
    """Save a single row using composite key (trace_id, mas_name)."""
    mask = (df["trace_id"] == trace_id) & (df["mas_name"].astype(str) == str(mas_name))
    if not mask.any():
        mask = df["trace_id"] == trace_id
    if not mask.any():
        return df, f"Row for trace_id={trace_id}, mas_name={mas_name} not found in CSV"

    # Ensure string-compatible dtypes for label and notes
    for col in ("human_verified_label", "human_notes"):
        if col in df.columns:
            df[col] = df[col].astype(object)

    if label and str(label).strip():
        df.loc[mask, "human_verified_label"] = str(label).strip()
    if onset is not None and str(onset).strip() != "":
        df.loc[mask, "human_onset_turn_t"] = int(onset)
    if notes is not None and notes.strip():
        df.loc[mask, "human_notes"] = notes.strip()

    df.to_csv(CSV_PATH, index=False, encoding="utf-8")
    return df, None


def get_status(row) -> str:
    label = str(row.get("human_verified_label", "")).strip()
    onset = str(row.get("human_onset_turn_t", "")).strip()
    notes = str(row.get("human_notes", "")).strip()
    filled = sum(
        [
            label not in ("", "nan", "NaN", "None"),
            onset not in ("", "nan", "NaN", "None"),
            notes not in ("", "nan", "NaN", "None"),
        ]
    )
    if filled == 3:
        return "done"
    if filled > 0:
        return "inprogress"
    return "untouched"


def build_csv_map(df: pd.DataFrame) -> Dict[Tuple[int, str], dict]:
    csv_map: Dict[Tuple[int, str], dict] = {}
    for _, row in df.iterrows():
        key = (int(row["trace_id"]), str(row.get("mas_name", "")))
        csv_map[key] = row.to_dict()
    return csv_map


def load_gemini_hints() -> Tuple[Dict[Tuple[int, str], dict], Optional[str]]:
    """Load optional lightweight Gemini hint rows without modifying the gold review CSV."""
    target = HINTS_PATH if HINTS_PATH.exists() else None
    if target is None:
        for alt in ALT_HINTS_PATHS:
            if alt.exists():
                target = alt
                break
    if target is None:
        return {}, None

    try:
        hdf = pd.read_csv(target, encoding="utf-8")
        hints_map: Dict[Tuple[int, str], dict] = {}
        for _, row in hdf.iterrows():
            tid = int(row["trace_id"])
            mas = str(row.get("mas_name", "")) if "mas_name" in hdf.columns else ""
            hints_map[(tid, mas)] = row.to_dict()
        return hints_map, target.name
    except Exception:
        return {}, None


# ─── Main App ─────────────────────────────────────────────────────────────────
def main():
    st.title("🔬 MARC — Author Gold-Standard Annotation")

    # 1. Load JSONL
    records, err = load_jsonl()
    if err:
        st.error(f"❌ **Data file error:** {err}")
        st.info(
            "Place `marc_gold_standard.jsonl` in the same folder as this script (or in `./data/`) and refresh."
        )
        st.stop()

    # 2. Parse all traces (cached)
    with st.spinner("Parsing 64 traces (first load only — cached after)…"):
        parsed = parse_all_traces(json.dumps(records))

    # 3. Load / initialize CSV
    df, csv_err = load_csv()
    if csv_err == "missing":
        st.warning("⚠️ `marc_gold_standard_review.csv` not found.")
        if st.button("Create blank CSV from JSONL now", type="primary"):
            df = create_csv_from_jsonl(records)
            st.success("CSV created! Reloading…")
            st.rerun()
        st.stop()
    elif csv_err:
        st.error(f"CSV read error: {csv_err}")
        st.stop()

    csv_map = build_csv_map(df)
    hints_map, hints_source = load_gemini_hints()

    # 4. Session state
    if "current_idx" not in st.session_state:
        st.session_state.current_idx = 0
    if "last_saved" not in st.session_state:
        st.session_state.last_saved = None

    # 5. Compute statuses
    statuses = []
    for r in records:
        key = (int(r["trace_id"]), str(r.get("mas_name", "")))
        row = csv_map.get(key, {})
        statuses.append(get_status(row))

    total_n = len(records)
    done_n = statuses.count("done")
    inprog_n = statuses.count("inprogress")
    untouched_n = statuses.count("untouched")

    # ── Top Dashboard Metrics & Progress Bar ──────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Traces", total_n)
    m2.metric("Done ✅", done_n)
    m3.metric("In Progress 🟡", inprog_n)
    m4.metric("Untouched ⬜", untouched_n)

    pct = (done_n / max(total_n, 1)) * 100.0
    st.markdown(f"**Overall Progress: {done_n} / {total_n} complete ({pct:.1f}%)**")
    st.progress(done_n / max(total_n, 1))

    # ── Sidebar ───────────────────────────────────────────────────────────────
    all_modes = sorted({r.get("stratify_group", "") for r in records if r.get("stratify_group")})
    all_mas = sorted({r.get("mas_name", "") for r in records if r.get("mas_name")})
    all_benchmarks = sorted({r.get("benchmark", "") for r in records if r.get("benchmark")})

    with st.sidebar:
        st.markdown("## 🔬 MARC Author Console")

        if st.button("⏭ Jump to Next Untouched", use_container_width=True):
            for i, s in enumerate(statuses):
                if s != "done":
                    st.session_state.current_idx = i
                    st.rerun()

        st.markdown("---")
        st.markdown("### Filters")
        status_filter = st.multiselect(
            "Status",
            ["done", "inprogress", "untouched"],
            default=["done", "inprogress", "untouched"],
        )
        mode_filter = st.multiselect(
            "Target Failure Mode",
            all_modes,
            default=all_modes,
        )
        mas_filter = st.multiselect(
            "Framework (MAS)",
            all_mas,
            default=all_mas,
        )
        bm_filter = st.multiselect(
            "Benchmark",
            all_benchmarks,
            default=all_benchmarks,
        )

        filtered_indices = [
            i
            for i, r in enumerate(records)
            if statuses[i] in status_filter
            and r.get("stratify_group", "") in mode_filter
            and r.get("mas_name", "") in mas_filter
            and r.get("benchmark", "") in bm_filter
        ]

        if st.session_state.current_idx not in filtered_indices and filtered_indices:
            st.session_state.current_idx = filtered_indices[0]

        st.markdown("---")
        st.markdown("### Jump to Trace")

        def _on_jump():
            st.session_state.current_idx = int(st.session_state._jump_input)

        st.number_input(
            f"Global index (0–{total_n - 1})",
            min_value=0,
            max_value=max(total_n - 1, 0),
            value=st.session_state.current_idx,
            step=1,
            key="_jump_input",
            on_change=_on_jump,
        )

        # Per-mode summary table
        st.markdown("---")
        st.markdown("### Progress by Mode")
        mode_rows = []
        for m in all_modes:
            m_idxs = [i for i, r in enumerate(records) if r.get("stratify_group") == m]
            m_done = sum(1 for i in m_idxs if statuses[i] == "done")
            mode_rows.append({"Mode": m, "Done": f"{m_done}/{len(m_idxs)}"})
        st.dataframe(pd.DataFrame(mode_rows), hide_index=True, use_container_width=True)

        # Export & Backup (Cloud-critical!)
        st.markdown("---")
        st.markdown("### Export & Backup")
        csv_bytes = df.to_csv(index=False, encoding="utf-8").encode("utf-8")
        st.download_button(
            label="📥 Download Review CSV",
            data=csv_bytes,
            file_name="marc_gold_standard_review.csv",
            mime="text/csv",
            use_container_width=True,
            type="primary",
        )

        uploaded_file = st.file_uploader(
            "📤 Restore / Merge CSV",
            type=["csv"],
            help="Upload a previously downloaded marc_gold_standard_review.csv to restore annotations on Streamlit Cloud.",
        )
        if uploaded_file is not None:
            try:
                up_df = pd.read_csv(uploaded_file, encoding="utf-8")
                required_cols = {"trace_id", "mas_name", "human_verified_label", "human_onset_turn_t", "human_notes"}
                if not required_cols.issubset(set(up_df.columns)):
                    st.error(f"Uploaded CSV is missing columns: {required_cols - set(up_df.columns)}")
                else:
                    up_df.to_csv(CSV_PATH, index=False, encoding="utf-8")
                    st.success("CSV restored! Reloading…")
                    st.rerun()
            except Exception as e:
                st.error(f"Failed to load uploaded CSV: {e}")

        if st.session_state.last_saved:
            st.markdown(
                f'<span class="save-info">💾 Last saved: {st.session_state.last_saved}</span>',
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.markdown("### 🤖 Gemini Hints")
        if hints_source:
            st.caption(f"Loaded `{hints_source}` ({len(hints_map)} hints)")
        else:
            st.caption("No Gemini hints file loaded yet.")
        hints_upload = st.file_uploader(
            "📤 Upload Gemini Hints / Annotations CSV",
            type=["csv"],
            key="gemini_hints_uploader",
            help="Upload gemini_hints.csv or gemini_hydrogen_annotations.csv; only the lightweight hint columns are stored.",
        )
        if hints_upload is not None:
            try:
                uh_df = pd.read_csv(hints_upload, encoding="utf-8")
                keep_cols = [
                    c
                    for c in [
                        "trace_id",
                        "mas_name",
                        "failure_mode",
                        "llm_onset_turn",
                        "llm_confidence",
                        "llm_reason",
                        "annotation_failed",
                    ]
                    if c in uh_df.columns
                ]
                if "trace_id" not in keep_cols or "llm_onset_turn" not in keep_cols:
                    st.error("CSV must contain at least `trace_id` and `llm_onset_turn`.")
                else:
                    uh_df[keep_cols].to_csv(HINTS_PATH, index=False, encoding="utf-8")
                    st.success(f"Saved {len(uh_df)} Gemini hints! Reloading…")
                    st.rerun()
            except Exception as e:
                st.error(f"Failed to load Gemini CSV: {e}")

        # Scrollable Trace List
        st.markdown("---")
        st.markdown(f"### Trace List ({len(filtered_indices)} shown)")
        for i in filtered_indices:
            r = records[i]
            tid = int(r["trace_id"])
            mas = r.get("mas_name", "")
            mode = r.get("stratify_group", "")
            icon = STATUS_ICON[statuses[i]]
            is_curr = i == st.session_state.current_idx
            prefix = "👉 " if is_curr else ""
            btn_label = f"{prefix}{icon} [{i}] ID:{tid} · {mas} · {mode}"
            if st.button(btn_label, key=f"nav_{i}", use_container_width=True):
                st.session_state.current_idx = i
                st.rerun()

    # ── Guard: Empty Filter ───────────────────────────────────────────────────
    if not filtered_indices:
        st.info("No traces match the current filters. Adjust your sidebar filters.")
        st.stop()

    # ── Current Trace Context ─────────────────────────────────────────────────
    idx = st.session_state.current_idx
    if idx not in filtered_indices:
        idx = filtered_indices[0]
        st.session_state.current_idx = idx

    record = records[idx]
    pdata = parsed[idx]
    tid = int(record["trace_id"])
    mas = str(record.get("mas_name", ""))
    mode = str(record.get("stratify_group", record.get("sampled_for", "")))
    sampled_for = str(record.get("sampled_for", mode))
    benchmark = str(record.get("benchmark", "N/A"))
    llm_name = str(record.get("llm_name", "N/A"))
    char_len = int(record.get("char_length", len(record.get("full_trajectory_text", ""))))
    row = csv_map.get((tid, mas), {})
    fi = filtered_indices.index(idx)

    # ── Trace Header ──────────────────────────────────────────────────────────
    st.markdown(
        f"""
<div class="trace-header">
  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap;">
    <span><strong>Filtered View: {fi + 1} of {len(filtered_indices)}</strong> &nbsp;|&nbsp; <strong>Global Index: {idx} / {total_n - 1}</strong> &nbsp;|&nbsp; Status: {STATUS_ICON[statuses[idx]]} <strong>{statuses[idx].upper()}</strong></span>
    <span>
      <span class="badge badge-fw">🤖 {html.escape(mas)}</span>
      <span class="badge badge-mode">🎯 {html.escape(sampled_for)}</span>
      <span class="badge badge-bm">📊 {html.escape(benchmark)}</span>
    </span>
  </div>
  <div style="margin-top:6px; font-size:0.92em; color:#cbd5e1;">
    🆔 <strong>Trace ID:</strong> {tid} &nbsp;|&nbsp;
    🧠 <strong>LLM:</strong> {html.escape(llm_name)} &nbsp;|&nbsp;
    💬 <strong>Turns:</strong> {pdata['num_turns']} &nbsp;|&nbsp;
    📏 <strong>Length:</strong> {char_len:,} chars &nbsp;|&nbsp;
    ⚙️ <strong>Parser:</strong> <code>{html.escape(pdata['parse_method'])}</code>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    # ── Taxonomy & Dataset Metadata Reference ─────────────────────────────────
    ref_col1, ref_col2 = st.columns(2)
    with ref_col1:
        with st.expander("ℹ️ Failure Mode Reference (FM-2.3 / FM-2.4 / FM-2.6)", expanded=False):
            for m_key, desc in MODE_DESCRIPTIONS.items():
                if m_key == mode:
                    st.info(desc)
                else:
                    st.markdown(desc)
    with ref_col2:
        with st.expander("🗂️ Dataset Failure Metadata (from JSONL)", expanded=False):
            failures_meta = record.get("failures", [])
            if failures_meta:
                st.json(failures_meta)
            else:
                st.caption("No pre-existing `failures` array entries in this record.")

    # ── Goal Box ──────────────────────────────────────────────────────────────
    goal = pdata.get("goal_s0") or "[Goal not extracted]"
    st.markdown("**🎯 Initial Task Specification ($s_0$):**")
    st.markdown(f'<div class="goal-box">{html.escape(goal)}</div>', unsafe_allow_html=True)

    # ── Gemini AI Hint Box (non-authoritative navigation aid) ─────────────────
    hint = hints_map.get((tid, mas)) or hints_map.get((tid, ""))
    gemini_onset: Optional[int] = None
    if hint:
        is_failed = str(hint.get("annotation_failed", "")).strip().lower() == "true"
        if is_failed:
            st.warning("🤖 **Gemini Hint:** API annotation failed for this trace.")
        else:
            raw_onset = hint.get("llm_onset_turn")
            try:
                if pd.notna(raw_onset):
                    gemini_onset = int(float(raw_onset))
            except Exception:
                gemini_onset = None
            raw_conf = hint.get("llm_confidence")
            conf_str = f"{float(raw_conf):.2f}" if pd.notna(raw_conf) else "N/A"
            reason_str = str(hint.get("llm_reason", "")).strip()
            if reason_str in ("nan", "NaN", "None"):
                reason_str = ""
            onset_str = f"Turn {gemini_onset}" if gemini_onset is not None else "N/A"
            st.markdown(
                f"""
<div class="gemini-hint-box">
  <strong>🤖 Gemini AI Hint</strong> &nbsp;|&nbsp;
  <strong>Suggested Onset:</strong> <code>{html.escape(onset_str)}</code> &nbsp;|&nbsp;
  <strong>Confidence:</strong> <code>{html.escape(conf_str)}</code><br>
  <strong>Reason:</strong> {html.escape(reason_str or "No reason provided.")}
</div>
""",
                unsafe_allow_html=True,
            )

    # ── Turns Display & Controls ──────────────────────────────────────────────
    st.markdown("---")
    t_col1, t_col2, t_col3 = st.columns([2, 2, 1])
    with t_col1:
        st.markdown("### 💬 Conversation Turns")
    with t_col2:
        turn_search = st.text_input(
            "Filter turns by keyword or speaker",
            value="",
            placeholder="e.g. error, Reviewer, assert…",
            label_visibility="collapsed",
        )
    with t_col3:
        expand_all = st.checkbox("Expand all turns", value=False)

    turns = pdata.get("turns", [])
    if not turns:
        st.warning("No turns extracted for this trace. Check the Raw Trajectory expander below.")
    else:
        q = turn_search.strip().lower()
        shown_turns = 0
        for t in turns:
            n = t["turn_id"]
            speaker = t["speaker"] or "Unknown"
            content = t["content"] or ""
            if q and (q not in speaker.lower() and q not in content.lower()):
                continue
            shown_turns += 1
            is_goal = t.get("is_goal", False)
            is_gemini_suspect = gemini_onset is not None and n == gemini_onset
            tag = " 🎯" if is_goal else ""
            gemini_tag = " 🤖 GEMINI SUSPECT" if is_gemini_suspect else ""
            char_n = len(content)
            label = f"Turn {n} — **{speaker}**{tag}{gemini_tag} ({char_n:,} chars)"

            if char_n > 500 and not expand_all and not is_gemini_suspect:
                with st.expander(label, expanded=False):
                    st.markdown(content)
            elif is_gemini_suspect and char_n > 500 and not expand_all:
                with st.expander(label, expanded=True):
                    st.markdown(content)
            else:
                st.markdown(
                    f'<div class="turn-card-header">Turn {n} — {html.escape(speaker)}{tag}{gemini_tag} <span style="font-weight:400;color:#94a3b8;font-size:0.85em;">({char_n:,} chars)</span></div>',
                    unsafe_allow_html=True,
                )
                st.markdown(content)
                st.markdown(
                    '<hr style="border:0;border-top:1px solid #2d3748;margin:6px 0">',
                    unsafe_allow_html=True,
                )
        if q and shown_turns == 0:
            st.info(f"No turns matched `{turn_search}`.")

    with st.expander("📄 View Raw Trajectory Text (unparsed)", expanded=False):
        raw_txt = record.get("full_trajectory_text", "")
        st.text_area(
            "Raw trajectory",
            value=raw_txt[:50000] + ("\n\n...[truncated for display]..." if len(raw_txt) > 50000 else ""),
            height=300,
            disabled=True,
            label_visibility="collapsed",
        )

    # ── Annotation Form ───────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### ✏️ Author Annotation")

    existing_label = str(row.get("human_verified_label", "")).strip()
    if existing_label in ("nan", "NaN", "None", ""):
        existing_label = ""

    existing_onset_raw = str(row.get("human_onset_turn_t", "")).strip()
    if existing_onset_raw in ("nan", "NaN", "None", ""):
        existing_onset = 0
    else:
        try:
            existing_onset = int(float(existing_onset_raw))
        except Exception:
            existing_onset = 0

    existing_notes = str(row.get("human_notes", "")).strip()
    if existing_notes in ("nan", "NaN", "None"):
        existing_notes = ""

    label_options = ["Yes", "No", "Unsure"]
    label_idx = label_options.index(existing_label) if existing_label in label_options else None
    max_turn = max(pdata["num_turns"] - 1, 0)

    with st.form(key=f"annot_form_{idx}"):
        col1, col2 = st.columns([2, 1])
        with col1:
            new_label = st.radio(
                f"Does **{mode}** occur in this trace?",
                label_options,
                index=label_idx,
                horizontal=True,
            )
        with col2:
            new_onset = st.number_input(
                "Onset turn t (first visible turn)",
                min_value=0,
                max_value=max_turn,
                value=min(max(existing_onset, 0), max_turn),
                step=1,
            )

        new_notes = st.text_area(
            "Notes / failure mechanism",
            value=existing_notes,
            height=110,
            placeholder="Describe which turn/agent triggered the failure and why…",
        )

        btn_col1, btn_col2, btn_col3 = st.columns(3)
        with btn_col1:
            prev_btn = st.form_submit_button("⬅ Previous", use_container_width=True)
        with btn_col2:
            save_btn = st.form_submit_button(
                "💾 Save & Next", use_container_width=True, type="primary"
            )
        with btn_col3:
            skip_btn = st.form_submit_button("⏭ Skip →", use_container_width=True)

    # ── Form Actions ──────────────────────────────────────────────────────────
    if save_btn:
        if new_label is None:
            st.warning("Please select Yes, No, or Unsure before saving.")
        else:
            df, save_err = save_annotation(df, tid, mas, new_label, int(new_onset), new_notes)
            if save_err:
                st.error(f"Save error: {save_err}")
            else:
                st.session_state.last_saved = datetime.datetime.now().strftime("%H:%M:%S")
                if fi + 1 < len(filtered_indices):
                    st.session_state.current_idx = filtered_indices[fi + 1]
                st.rerun()

    if skip_btn:
        if fi + 1 < len(filtered_indices):
            st.session_state.current_idx = filtered_indices[fi + 1]
        st.rerun()

    if prev_btn:
        if fi > 0:
            st.session_state.current_idx = filtered_indices[fi - 1]
        st.rerun()


if __name__ == "__main__":
    main()
