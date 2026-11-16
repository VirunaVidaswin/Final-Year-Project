"""
MARC: Universal Multi-Agent Trace Parser (Production Refactor)
Framework-agnostic parser with dedicated dispatchers for AG2/AutoGen,
ChatDev, MetaGPT, Magentic-One, AppWorld, HyperAgent, OpenManus, and robust fallback.

Author: Viruna
Project: MARC (Multi-Agent Realignment and Correction)
"""

import re
import ast
import json
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict, Any


@dataclass
class Turn:
    turn_id: int
    speaker: str
    content: str
    is_goal: bool


@dataclass
class ParseResult:
    goal_s0: str                     # Initial task specification
    turns: List[Turn]                # All extracted turn messages
    num_turns: int
    parse_method: str                # e.g. "ag2_dict", "chatdev_regex", "metagpt_regex", etc.
    warnings: List[str] = field(default_factory=list)


class TraceParser:
    """Production-grade parser converting raw trajectory text into structured turn sequences."""

    def parse(self, raw_text: str, framework: str = "") -> ParseResult:
        """Parse raw trace text into structured turns with framework-specific dispatch.
        
        Args:
            raw_text: full_trajectory_text string
            framework: mas_name string (AG2, ChatDev, MetaGPT, Magentic, etc.)
            
        Returns:
            ParseResult object with goal_s0, turns, num_turns, parse_method, and warnings
        """
        if not raw_text or not isinstance(raw_text, str) or not raw_text.strip():
            return ParseResult(
                goal_s0="",
                turns=[],
                num_turns=0,
                parse_method="empty_input",
                warnings=["Raw trajectory text is empty"]
            )

        text = raw_text.strip()
        fw = (framework or "").strip().lower()

        # 1. Framework Dispatcher
        if "ag2" in fw or "autogen" in fw:
            res = self._parse_ag2(text)
            if self._is_valid(res):
                return res

        elif "chatdev" in fw:
            res = self._parse_chatdev(text)
            if self._is_valid(res):
                return res

        elif "metagpt" in fw:
            res = self._parse_metagpt(text)
            if self._is_valid(res):
                return res

        elif "magentic" in fw:
            res = self._parse_magentic(text)
            if self._is_valid(res):
                return res

        elif "appworld" in fw:
            res = self._parse_appworld(text)
            if self._is_valid(res):
                return res

        elif "hyperagent" in fw:
            res = self._parse_hyperagent(text)
            if self._is_valid(res):
                return res

        elif "openmanus" in fw or "manus" in fw:
            res = self._parse_openmanus(text)
            if self._is_valid(res):
                return res

        # 2. General heuristic dispatch if framework-specific parser did not yield >= 2 turns
        # Try AG2 dictionary sequence
        if "{" in text and "content" in text:
            res = self._parse_ag2(text)
            if self._is_valid(res):
                res.parse_method += "_heuristic"
                return res

        # Try ChatDev pattern
        if "task_prompt" in text.lower():
            res = self._parse_chatdev(text)
            if self._is_valid(res):
                res.parse_method += "_heuristic"
                return res

        # Try MetaGPT pattern
        if "FROM: Human" in text or "NEW MESSAGES:" in text:
            res = self._parse_metagpt(text)
            if self._is_valid(res):
                res.parse_method += "_heuristic"
                return res

        # Try Magentic pattern
        if "MagenticOneOrchestrator" in text or "----------" in text:
            res = self._parse_magentic(text)
            if self._is_valid(res):
                res.parse_method += "_heuristic"
                return res

        # 3. Robust Fallback Parser
        return self._parse_fallback(text)

    def _is_valid(self, res: ParseResult) -> bool:
        """Check if parse result meets minimum criteria: non-empty goal and >= 2 turns."""
        return res is not None and len(res.turns) >= 2 and bool(res.goal_s0.strip())

    # -------------------------------------------------------------------------
    # Framework: AG2 / AutoGen
    # -------------------------------------------------------------------------
    def _parse_ag2(self, text: str) -> ParseResult:
        warnings = []
        goal_s0 = ""
        turns = []

        # Check for YAML-like header format first: problem_statement: ...
        if "problem_statement:" in text:
            m_goal = re.search(r'problem_statement:\s*\n*(.*?)(?=\n[a-zA-Z_]+:|\Z)', text, re.DOTALL)
            if m_goal:
                goal_s0 = m_goal.group(1).strip()

            # Extract turns under trajectory:
            m_traj = re.search(r'trajectory:\s*\n(.*)', text, re.DOTALL)
            if m_traj:
                traj_text = m_traj.group(1)
                # Split turns by content: blocks
                items = re.split(r'\n\s*content:\s*\n', traj_text)
                for idx, item in enumerate(items):
                    if not item.strip():
                        continue
                    # role and name extraction
                    role_m = re.search(r'\n\s*role:\s*([^\n]+)', item)
                    name_m = re.search(r'\n\s*name:\s*([^\n]+)', item)
                    role = role_m.group(1).strip() if role_m else "assistant"
                    name = name_m.group(1).strip() if name_m else f"Agent_{idx}"
                    speaker = name if name else role
                    
                    # Clean content (strip out role and name trailing lines)
                    content_clean = re.sub(r'\n\s*(?:role|name):\s*[^\n]+', '', item).strip()
                    turns.append(Turn(
                        turn_id=len(turns),
                        speaker=speaker,
                        content=content_clean,
                        is_goal=(len(turns) == 0 and not goal_s0)
                    ))

            if not goal_s0 and turns:
                goal_s0 = turns[0].content
                turns[0].is_goal = True

            if len(turns) >= 2:
                return ParseResult(
                    goal_s0=goal_s0,
                    turns=turns,
                    num_turns=len(turns),
                    parse_method="ag2_yaml",
                    warnings=warnings
                )

        # Dictionary sequence format: {'content': [...], 'role': ...} {'content': ...}
        # Wrap consecutive dicts into a list
        dict_text = text.strip()
        if not (dict_text.startswith("[") and dict_text.endswith("]")):
            dict_text = re.sub(r'\}\s*\{', '}, {', dict_text)
            dict_text = f"[{dict_text}]"

        parsed_items = None
        try:
            parsed_items = ast.literal_eval(dict_text)
        except Exception:
            try:
                parsed_items = json.loads(dict_text)
            except Exception as e:
                warnings.append(f"AG2 AST/JSON parse failed: {str(e)}")

        if isinstance(parsed_items, list) and len(parsed_items) >= 1:
            for idx, item in enumerate(parsed_items):
                if not isinstance(item, dict):
                    continue
                speaker = str(item.get("name") or item.get("role") or f"Agent_{idx}").strip()
                raw_c = item.get("content") or item.get("message") or ""
                if isinstance(raw_c, list):
                    content = "\n".join(str(x) for x in raw_c).strip()
                else:
                    content = str(raw_c).strip()

                is_first = (idx == 0)
                turns.append(Turn(
                    turn_id=idx,
                    speaker=speaker,
                    content=content,
                    is_goal=is_first
                ))

            if turns:
                # Goal s0 is the first turn (or prompt extracted from it)
                first_content = turns[0].content
                prob_m = re.search(r'Problem:\s*\n*(.*?)(?=\n\n|\Z)', first_content, re.DOTALL)
                goal_s0 = prob_m.group(1).strip() if prob_m else first_content

                return ParseResult(
                    goal_s0=goal_s0,
                    turns=turns,
                    num_turns=len(turns),
                    parse_method="ag2_dict",
                    warnings=warnings
                )

        return ParseResult(goal_s0="", turns=[], num_turns=0, parse_method="ag2_failed", warnings=warnings)

    # -------------------------------------------------------------------------
    # Framework: ChatDev
    # -------------------------------------------------------------------------
    def _parse_chatdev(self, text: str) -> ParseResult:
        warnings = []
        
        # 1. Goal extraction
        goal_s0 = ""
        m_goal = re.search(r'\|\s*\*\*task_prompt\*\*\s*\|\s*([^|\n]+)', text)
        if not m_goal:
            m_goal = re.search(r'\*\*task_prompt\*\*[:\s]+([^\n]+)', text)
        if m_goal:
            goal_s0 = m_goal.group(1).strip()

        # 2. Extract dialogue turns
        # Patterns like: [2025-31-03 19:13:47 INFO] Speaker: content
        pattern = re.compile(
            r'\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} INFO\] ([A-Za-z\s]+?):\s*(.*?)(?=\n\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} INFO\]|\Z)',
            re.DOTALL
        )
        
        turns = []
        for m in pattern.finditer(text):
            speaker = m.group(1).strip()
            content = m.group(2).strip()
            # Filter non-agent log noise
            if speaker.lower() in ['system', 'http request', 'flask app', 'openai_usage_info receive']:
                continue
            # Strip metadata annotations from content
            content = re.sub(r'^\*\*[^*]+<->[^*]+\*\*\s*', '', content).strip()
            if content:
                turns.append(Turn(
                    turn_id=len(turns),
                    speaker=speaker,
                    content=content,
                    is_goal=False
                ))

        if not goal_s0 and turns:
            goal_s0 = turns[0].content
            turns[0].is_goal = True

        return ParseResult(
            goal_s0=goal_s0,
            turns=turns,
            num_turns=len(turns),
            parse_method="chatdev_regex",
            warnings=warnings
        )

    # -------------------------------------------------------------------------
    # Framework: MetaGPT
    # -------------------------------------------------------------------------
    def _parse_metagpt(self, text: str) -> ParseResult:
        warnings = []
        
        # 1. Goal extraction from Human requirement
        goal_s0 = ""
        m_human = re.search(r'FROM:\s*Human.*?CONTENT:\s*\n(.*?)(?=\n\[\d{4}|\n-+\n|\n===|\Z)', text, re.DOTALL)
        if m_human:
            goal_s0 = m_human.group(1).strip()
        else:
            m_req = re.search(r'UserRequirement.*?CONTENT:\s*\n(.*?)(?=\n\[\d{4}|\n-+\n|\n===|\Z)', text, re.DOTALL)
            if m_req:
                goal_s0 = m_req.group(1).strip()

        turns = []
        if goal_s0:
            turns.append(Turn(
                turn_id=0,
                speaker="Human",
                content=goal_s0,
                is_goal=True
            ))

        # 2. Extract agent messages: [timestamp] NEW MESSAGES: \n\n Speaker: content
        # Also handles direct Speaker: content sections
        pattern = re.compile(
            r'\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\] NEW MESSAGES:\s*\n+([A-Za-z0-9_]+):\s*(.*?)(?=\n-+\n|\n\[\d{4}-\d{2}-\d{2}|\Z)',
            re.DOTALL
        )
        
        matches = list(pattern.finditer(text))
        if matches:
            for m in matches:
                speaker = m.group(1).strip()
                content = m.group(2).strip()
                if speaker not in ['CONTENT', 'ACTION', 'MESSAGES'] and content:
                    turns.append(Turn(
                        turn_id=len(turns),
                        speaker=speaker,
                        content=content,
                        is_goal=False
                    ))
        else:
            # Alternate pattern: ## Role: Speaker or [Speaker]:
            pattern2 = re.compile(r'\n([A-Za-z0-9_]+):\s*(.*?)(?=\n[A-Za-z0-9_]+:|\n\[\d{4}|\Z)', re.DOTALL)
            for m in pattern2.finditer(text):
                speaker = m.group(1).strip()
                content = m.group(2).strip()
                if speaker not in ['CONTENT', 'ACTION', 'MESSAGES', 'Human'] and len(content) > 10:
                    turns.append(Turn(
                        turn_id=len(turns),
                        speaker=speaker,
                        content=content,
                        is_goal=False
                    ))

        if not goal_s0 and turns:
            goal_s0 = turns[0].content
            turns[0].is_goal = True

        return ParseResult(
            goal_s0=goal_s0,
            turns=turns,
            num_turns=len(turns),
            parse_method="metagpt_regex",
            warnings=warnings
        )

    # -------------------------------------------------------------------------
    # Framework: Magentic-One
    # -------------------------------------------------------------------------
    def _parse_magentic(self, text: str) -> ParseResult:
        warnings = []
        
        # 1. Goal extraction: We are working to address the following user request:
        goal_s0 = ""
        m_goal = re.search(r'We are working to address the following user request:\s*\n*(.*?)(?=\n\n|\n----------|\Z)', text, re.DOTALL)
        if m_goal:
            goal_s0 = m_goal.group(1).strip()
        else:
            m_alt = re.search(r'MagenticOneOrchestrator\s*----------\s*\n*(.*?)(?=\n----------|\Z)', text, re.DOTALL)
            if m_alt:
                goal_s0 = m_alt.group(1).strip()

        # 2. Extract agent turns separated by ---------- Speaker ----------
        pattern = re.compile(r'----------\s*([A-Za-z0-9_\-\s]+?)\s*----------\s*\n(.*?)(?=\n----------|\Z)', re.DOTALL)
        turns = []
        for m in pattern.finditer(text):
            speaker = m.group(1).strip()
            content = m.group(2).strip()
            # Clean content from common orchestration wrappers
            if content:
                turns.append(Turn(
                    turn_id=len(turns),
                    speaker=speaker,
                    content=content,
                    is_goal=(len(turns) == 0 and not goal_s0)
                ))

        if not goal_s0 and turns:
            goal_s0 = turns[0].content
            turns[0].is_goal = True

        return ParseResult(
            goal_s0=goal_s0,
            turns=turns,
            num_turns=len(turns),
            parse_method="magentic_regex",
            warnings=warnings
        )

    # -------------------------------------------------------------------------
    # Framework: AppWorld
    # -------------------------------------------------------------------------
    def _parse_appworld(self, text: str) -> ParseResult:
        warnings = []
        
        # Goal extraction: under ********** Task ... **********
        goal_s0 = ""
        m_goal = re.search(r'\*{10,}\s*Task[^\n]*\*{10,}\s*\n*(.*?)(?=\nResponse from|\nMessage to|\Z)', text, re.DOTALL)
        if m_goal:
            goal_s0 = m_goal.group(1).strip()

        # Turns: Response from ... or Message to ...
        pattern = re.compile(r'(Response from [^\n]+|Message to [^\n]+)\s*\n(.*?)(?=\n(?:Response from|Message to)|\Z)', re.DOTALL)
        turns = []
        for m in pattern.finditer(text):
            speaker = m.group(1).strip()
            content = m.group(2).strip()
            if content:
                turns.append(Turn(
                    turn_id=len(turns),
                    speaker=speaker,
                    content=content,
                    is_goal=False
                ))

        if not goal_s0 and turns:
            goal_s0 = turns[0].content
            turns[0].is_goal = True

        return ParseResult(
            goal_s0=goal_s0,
            turns=turns,
            num_turns=len(turns),
            parse_method="appworld_regex",
            warnings=warnings
        )

    # -------------------------------------------------------------------------
    # Framework: HyperAgent
    # -------------------------------------------------------------------------
    def _parse_hyperagent(self, text: str) -> ParseResult:
        warnings = []
        
        # Goal extraction from problem_statement:
        goal_s0 = ""
        m_goal = re.search(r'problem_statement:\s*\n*(.*?)(?=\n[a-z_]+:|\Z)', text, re.DOTALL)
        if m_goal:
            goal_s0 = m_goal.group(1).strip()

        turns = []
        # Trajectory turns
        m_traj = re.search(r'trajectory:\s*\n(.*)', text, re.DOTALL)
        if m_traj:
            traj_text = m_traj.group(1)
            lines = [l.strip() for l in traj_text.split('\n') if l.strip()]
            # Group by agent actions/info lines
            current_speaker = "HyperAgent"
            current_content = []
            for line in lines:
                spk_m = re.match(r'^([A-Za-z0-9_\-]+)\s*-\s*(?:INFO|WARNING|ERROR)?\s*-\s*(.*)', line)
                if spk_m:
                    if current_content:
                        turns.append(Turn(
                            turn_id=len(turns),
                            speaker=current_speaker,
                            content="\n".join(current_content),
                            is_goal=False
                        ))
                        current_content = []
                    current_speaker = spk_m.group(1).strip()
                    current_content.append(spk_m.group(2).strip())
                else:
                    current_content.append(line)
            if current_content:
                turns.append(Turn(
                    turn_id=len(turns),
                    speaker=current_speaker,
                    content="\n".join(current_content),
                    is_goal=False
                ))

        if not goal_s0 and turns:
            goal_s0 = turns[0].content
            turns[0].is_goal = True

        return ParseResult(
            goal_s0=goal_s0,
            turns=turns,
            num_turns=len(turns),
            parse_method="hyperagent_regex",
            warnings=warnings
        )

    # -------------------------------------------------------------------------
    # Framework: OpenManus
    # -------------------------------------------------------------------------
    def _parse_openmanus(self, text: str) -> ParseResult:
        warnings = []
        
        # Goal: Read prompt from task.txt: ...
        goal_s0 = ""
        m_goal = re.search(r'Read prompt from task\.txt:\s*([^\n]+)', text)
        if m_goal:
            goal_s0 = m_goal.group(1).strip()

        # Turns: Executing step X/Y
        parts = re.split(r'Executing step (\d+/\d+)', text)
        turns = []
        
        # parts[0] is preamble, then pairs (step_num, step_content)
        for i in range(1, len(parts), 2):
            step_num = parts[i].strip()
            content = parts[i+1].strip() if i+1 < len(parts) else ""
            if content:
                turns.append(Turn(
                    turn_id=len(turns),
                    speaker=f"Manus_Step_{step_num}",
                    content=content,
                    is_goal=False
                ))

        if not goal_s0 and turns:
            goal_s0 = turns[0].content
            turns[0].is_goal = True

        return ParseResult(
            goal_s0=goal_s0,
            turns=turns,
            num_turns=len(turns),
            parse_method="openmanus_regex",
            warnings=warnings
        )

    # -------------------------------------------------------------------------
    # Fallback Chunking Parser
    # -------------------------------------------------------------------------
    def _parse_fallback(self, text: str) -> ParseResult:
        warnings = ["Used fallback paragraph splitter"]
        paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 30]
        
        if not paragraphs:
            # Fallback by single newlines if no double newlines
            paragraphs = [p.strip() for p in text.split("\n") if len(p.strip()) > 20]

        turns = []
        for idx, para in enumerate(paragraphs):
            lines = para.split("\n", 1)
            first_line = lines[0].strip()
            if ":" in first_line and len(first_line.split(":")[0]) < 30:
                speaker, rest = first_line.split(":", 1)
                content = rest.strip() + ("\n" + lines[1].strip() if len(lines) > 1 else "")
            else:
                speaker = f"Agent_{idx}"
                content = para

            turns.append(Turn(
                turn_id=idx,
                speaker=speaker.strip(),
                content=content.strip(),
                is_goal=(idx == 0)
            ))

        goal_s0 = turns[0].content if turns else ""
        return ParseResult(
            goal_s0=goal_s0,
            turns=turns,
            num_turns=len(turns),
            parse_method="fallback_chunker",
            warnings=warnings
        )
