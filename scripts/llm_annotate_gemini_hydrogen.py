"""
MARC: LLM-Assisted Gold Set Annotation Script (Google Gemini API)

Reads execution traces from `traces_to_annotate.csv`, queries the Gemini
API (`gemini-4-hydrogen`) with JSON MIME output mode to identify the onset
turn for each trace's failure mode (FM-2.3, FM-2.4, or FM-2.6), and writes the
results to `gemini_hydrogen_annotations.csv`.

Usage:
    set GEMINI_API_KEY=your_key_here       # Windows CMD
    $env:GEMINI_API_KEY="your_key_here"    # Windows PowerShell
    python scripts/llm_annotate_gemini_hydrogen.py

Author: Viruna (RGU 2331420 / IIT 20231903)
Project: MARC — Multi-Agent Realignment and Correction
"""

import argparse
import itertools
import json
import logging
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Tuple

from google import genai
from google.genai import types
import pandas as pd

# ─── Configuration ────────────────────────────────────────────────────────────
# Change MODEL_NAME here if your exact API model string differs.
MODEL_NAME = "gemini-3.5-flash-lite"

INPUT_CSV = Path("traces_to_annotate.csv")
OUTPUT_CSV = Path("gemini_hydrogen_annotations.csv")
RATE_LIMIT_DELAY_SEC = 4.0  # 15 RPM free-tier rate limit

REQUIRED_INPUT_COLUMNS = {"trace_id", "goal", "trace_text", "failure_mode"}

SYSTEM_INSTRUCTION = (
    "You are an expert annotator for multi-agent LLM failure analysis. Identify the "
    "exact turn where a specified failure mode first becomes visible in an execution "
    "trace. Respond ONLY with a valid JSON object."
)

USER_PROMPT_TEMPLATE = """TASK GOAL (s0):
{goal}

EXECUTION TRACE:
{trace_text}

MAST FAILURE MODE: {failure_mode}

DEFINITIONS:
- FM-2.3 (Task Derailment): The agent's message becomes semantically inconsistent with the original goal.
- FM-2.4 (Information Withholding): The agent omits input information that a downstream agent needs.
- FM-2.6 (Reasoning-Action Mismatch): The agent's stated reasoning and its produced action are logically inconsistent.

INSTRUCTIONS:
1. Read the full trace carefully.
2. Identify the FIRST turn where the symptom of {failure_mode} becomes visible.
3. Output a JSON object with this schema:
{{
  "onset_turn": <integer>,
  "failure_mode": "<FM-2.3|FM-2.4|FM-2.6>",
  "reason": "<one sentence explaining why this turn is the onset>",
  "confidence": <float between 0 and 1>
}}"""

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_env_file() -> None:
    """Load key=value pairs from .env (in cwd or project root) into os.environ if unset."""
    candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parent.parent / ".env",
    ]
    for env_path in candidates:
        if not env_path.exists():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
        break


def strip_markdown_fences(raw_text: str) -> str:
    """Strip leading/trailing markdown code fences (e.g., ```json ... ```) from LLM output."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*\n?", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\n?```\s*$", "", cleaned)
    return cleaned.strip()


def build_user_prompt(goal: str, trace_text: str, failure_mode: str) -> str:
    """Format the user prompt for a single trace."""
    return USER_PROMPT_TEMPLATE.format(
        goal=goal,
        trace_text=trace_text,
        failure_mode=failure_mode,
    )


def annotate_trace(
    client: genai.Client,
    trace_id: Any,
    goal: str,
    trace_text: str,
    failure_mode: str,
    model_name: str = MODEL_NAME,
) -> Tuple[Dict[str, Any], bool]:
    """Call Gemini for one trace, strip markdown fences, and parse JSON response.

    Returns:
        (result_fields_dict, annotation_failed_flag)
    """
    prompt = build_user_prompt(goal, trace_text, failure_mode)
    max_attempts = 3

    for attempt in range(1, max_attempts + 1):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    response_mime_type="application/json",
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(
                        disable=True
                    ),
                ),
            )
            raw_text = response.text or ""
            cleaned_json = strip_markdown_fences(raw_text)
            parsed = json.loads(cleaned_json)

            return {
                "llm_onset_turn": int(parsed["onset_turn"]),
                "llm_reason": str(parsed.get("reason", "")).strip(),
                "llm_confidence": float(parsed["confidence"]),
                "annotation_failed": False,
            }, False

        except Exception as exc:
            err_str = str(exc)
            is_rate_limit = "429" in err_str or "RESOURCE_EXHAUSTED" in err_str
            is_unavailable = "503" in err_str or "UNAVAILABLE" in err_str
            if (is_rate_limit or is_unavailable) and attempt < max_attempts:
                wait_s = 60 if is_rate_limit else 10 * attempt
                logger.warning(
                    "Trace %s hit transient error (%s). Retrying in %ds (attempt %d/%d)...",
                    trace_id,
                    err_str[:80],
                    wait_s,
                    attempt + 1,
                    max_attempts,
                )
                time.sleep(wait_s)
                continue
            logger.error("Trace %s annotation failed: %s", trace_id, exc)
            return {
                "llm_onset_turn": None,
                "llm_reason": None,
                "llm_confidence": None,
                "annotation_failed": True,
            }, True


def _spinner_worker(stop_event: threading.Event, label: str, start_time: float) -> None:
    """Display a live terminal spinner with elapsed seconds while waiting on the API."""
    frames = itertools.cycle(["|", "/", "-", "\\"])
    while not stop_event.is_set():
        elapsed = time.perf_counter() - start_time
        sys.stdout.write(f"\r  {next(frames)} {label} ({elapsed:5.1f}s)")
        sys.stdout.flush()
        stop_event.wait(0.2)
    sys.stdout.write("\r" + " " * 72 + "\r")
    sys.stdout.flush()


def format_progress_bar(done: int, total: int, width: int = 24) -> str:
    """Return an ASCII progress bar like [██████░░░░░░░░] 12/64 (18.8%)."""
    ratio = done / max(total, 1)
    filled = int(width * ratio)
    bar = "#" * filled + "-" * (width - filled)
    return f"[{bar}] {done}/{total} ({ratio * 100:5.1f}%)"


def annotate_trace_with_spinner(
    client: genai.Client,
    trace_id: Any,
    goal: str,
    trace_text: str,
    failure_mode: str,
    model_name: str = MODEL_NAME,
) -> Tuple[Dict[str, Any], bool, float]:
    """Run annotate_trace with a live elapsed-time spinner and return elapsed seconds."""
    stop_event = threading.Event()
    t0 = time.perf_counter()
    spinner = threading.Thread(
        target=_spinner_worker,
        args=(stop_event, f"Waiting for {model_name} (trace_id={trace_id})...", t0),
        daemon=True,
    )
    spinner.start()
    try:
        result, failed = annotate_trace(
            client=client,
            trace_id=trace_id,
            goal=goal,
            trace_text=trace_text,
            failure_mode=failure_mode,
            model_name=model_name,
        )
    finally:
        stop_event.set()
        spinner.join(timeout=1.0)
    return result, failed, time.perf_counter() - t0


def load_input_csv(input_path: Path) -> pd.DataFrame:
    """Load and validate the input traces CSV."""
    if not input_path.exists():
        # Fallback: check next to script if not in current working directory
        script_dir_path = Path(__file__).resolve().parent / input_path.name
        if script_dir_path.exists():
            input_path = script_dir_path
        else:
            raise FileNotFoundError(f"Input CSV not found: {input_path.resolve()}")

    df = pd.read_csv(input_path, encoding="utf-8")
    missing = REQUIRED_INPUT_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {sorted(missing)}")
    return df


def main() -> None:
    """Orchestrate Gemini-assisted annotation over all rows in traces_to_annotate.csv."""
    parser = argparse.ArgumentParser(description="MARC Gemini Gold-Set Annotator")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip traces that already succeeded in the output CSV",
    )
    parser.add_argument(
        "--model",
        default=MODEL_NAME,
        help=f"Gemini model name (default: {MODEL_NAME})",
    )
    parser.add_argument(
        "--output",
        default=str(OUTPUT_CSV),
        help=f"Output CSV path (default: {OUTPUT_CSV})",
    )
    args, _ = parser.parse_known_args()
    active_model = args.model
    out_csv = Path(args.output)

    load_env_file()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        logger.error("GEMINI_API_KEY is not set. Add it to .env or set the environment variable.")
        sys.exit(1)

    try:
        df = load_input_csv(INPUT_CSV)
    except Exception as exc:
        logger.error("Failed to load input data: %s", exc)
        sys.exit(1)

    client = genai.Client(api_key=api_key)

    total = len(df)
    logger.info("Loaded %d traces from %s (model=%s, out=%s)", total, INPUT_CSV, active_model, out_csv)

    existing_rows: Dict[int, Dict[str, Any]] = {}
    if args.resume and out_csv.exists():
        prev_df = pd.read_csv(out_csv, encoding="utf-8")
        for r_idx, prev_row in prev_df.iterrows():
            if not bool(prev_row.get("annotation_failed", True)):
                existing_rows[r_idx] = {
                    "llm_onset_turn": prev_row.get("llm_onset_turn"),
                    "llm_reason": prev_row.get("llm_reason"),
                    "llm_confidence": prev_row.get("llm_confidence"),
                    "annotation_failed": False,
                }
        if existing_rows:
            logger.info("Resuming: skipping %d already-succeeded trace(s).", len(existing_rows))

    llm_onset_turns = []
    llm_reasons = []
    llm_confidences = []
    annotation_failed_flags = []
    auto_run = False
    run_start = time.perf_counter()

    for idx, row in df.iterrows():
        trace_id = row["trace_id"]
        goal = "" if pd.isna(row["goal"]) else str(row["goal"])
        trace_text = "" if pd.isna(row["trace_text"]) else str(row["trace_text"])
        failure_mode = "" if pd.isna(row["failure_mode"]) else str(row["failure_mode"])

        if idx in existing_rows:
            cached = existing_rows[idx]
            llm_onset_turns.append(cached["llm_onset_turn"])
            llm_reasons.append(cached["llm_reason"])
            llm_confidences.append(cached["llm_confidence"])
            annotation_failed_flags.append(False)
            continue

        logger.info("[%d/%d] Annotating trace_id=%s (%s, %s chars)...", idx + 1, total, trace_id, failure_mode, f"{len(trace_text):,}")
        result, failed, call_secs = annotate_trace_with_spinner(
            client=client,
            trace_id=trace_id,
            goal=goal,
            trace_text=trace_text,
            failure_mode=failure_mode,
            model_name=active_model,
        )

        llm_onset_turns.append(result["llm_onset_turn"])
        llm_reasons.append(result["llm_reason"])
        llm_confidences.append(result["llm_confidence"])
        annotation_failed_flags.append(failed)

        # Save incrementally after every trace so progress is never lost
        processed_count = len(llm_onset_turns)
        out_df = df.iloc[:processed_count].copy()
        out_df["llm_onset_turn"] = llm_onset_turns
        out_df["llm_reason"] = llm_reasons
        out_df["llm_confidence"] = llm_confidences
        out_df["annotation_failed"] = annotation_failed_flags
        out_df.to_csv(out_csv, index=False, encoding="utf-8")

        failed_so_far = sum(annotation_failed_flags)
        ok_so_far = processed_count - failed_so_far
        total_elapsed = time.perf_counter() - run_start
        pbar = format_progress_bar(processed_count, total)
        print(f"  {pbar} | ok: {ok_so_far} | failed: {failed_so_far} | call: {call_secs:.1f}s | total: {total_elapsed:.1f}s")

        if failed:
            print(f"  -> FAILED for trace_id={trace_id}")
        else:
            print(
                f"  -> onset_turn={result['llm_onset_turn']} | "
                f"confidence={result['llm_confidence']} | "
                f"reason={result['llm_reason']}"
            )

        if idx < total - 1:
            if not auto_run:
                choice = input(
                    "Next? [Enter/c = next | a = run all remaining | q = save & quit]: "
                ).strip().lower()
                if choice in ("q", "quit"):
                    logger.info("Stopping early after %d trace(s).", processed_count)
                    break
                if choice in ("a", "all"):
                    auto_run = True
            time.sleep(RATE_LIMIT_DELAY_SEC)

    processed_count = len(llm_onset_turns)
    if processed_count > 0:
        out_df = df.iloc[:processed_count].copy()
        out_df["llm_onset_turn"] = llm_onset_turns
        out_df["llm_reason"] = llm_reasons
        out_df["llm_confidence"] = llm_confidences
        out_df["annotation_failed"] = annotation_failed_flags
        out_df.to_csv(out_csv, index=False, encoding="utf-8")

    failed_count = sum(annotation_failed_flags)
    logger.info(
        "Saved %d annotated rows to %s (%d succeeded, %d failed).",
        processed_count,
        out_csv,
        processed_count - failed_count,
        failed_count,
    )


if __name__ == "__main__":
    main()
