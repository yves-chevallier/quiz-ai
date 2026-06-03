"""
Helpers for grading analysis JSON files against the official solution using an LLM.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import anthropic

from .llm import DEFAULT_GRADING_MODEL, build_client, complete_json
from .utils import read_yaml

PROMPT_PATH = Path(__file__).resolve().parent / "assets" / "prompts" / "grading.prompt.md"


@dataclass(frozen=True)
class Solution:
    """Wrapper around the solution YAML specification."""

    raw: Dict[str, Any] = field(repr=False)
    path: Optional[Path] = None
    source_text: Optional[str] = field(default=None, repr=False)

    @property
    def questions(self) -> Dict[int, Dict[str, Any]]:
        return {qid: entry for qid, entry in self.iter_questions()}

    @property
    def total_points(self) -> float:
        if isinstance(self.raw, dict) and "total_points" in self.raw:
            try:
                return float(self.raw["total_points"])
            except (TypeError, ValueError):
                pass
        return sum(float(entry.get("points", 1.0)) for _, entry in self.iter_questions())

    def iter_questions(self) -> Iterable[Tuple[int, Dict[str, Any]]]:
        """
        Yield (question_id, entry) pairs with normalised integer identifiers.
        """
        raw_questions = self.raw.get("questions", []) if isinstance(self.raw, dict) else []
        if not isinstance(raw_questions, list):
            return []

        seen_ids: set[int] = set()
        for index, raw_entry in enumerate(raw_questions, start=1):
            if not isinstance(raw_entry, dict):
                continue
            entry = dict(raw_entry)
            normalised_id = _normalise_question_id(entry.get("id"), fallback=index)
            while normalised_id in seen_ids:
                normalised_id += 1
            seen_ids.add(normalised_id)
            entry.setdefault("_original_id", entry.get("id"))
            entry.setdefault("label", _question_label(entry, normalised_id))
            entry["_normalised_id"] = normalised_id
            yield normalised_id, entry


def load_solution(path: Path) -> Solution:
    """
    Load the solution YAML file and normalise question identifiers to integers.
    """
    text = path.read_text(encoding="utf-8")
    data = read_yaml(path)
    if not isinstance(data, dict):
        raise ValueError("Solution YAML should contain a top-level mapping.")
    if "questions" not in data:
        raise ValueError("Solution YAML must define a 'questions' list.")
    return Solution(raw=data, path=path, source_text=text)


def solution_points_map(solution: Solution) -> Dict[int, float]:
    """
    Return a mapping question_id -> point_value.
    """
    out: Dict[int, float] = {}
    for qid, entry in solution.iter_questions():
        try:
            out[qid] = float(entry.get("points", 1.0))
        except (TypeError, ValueError):
            out[qid] = 1.0
    return out


def run_grading(
    analysis: Dict[str, Any],
    solution: Solution,
    *,
    client: Optional[anthropic.Anthropic] = None,
    model: str = DEFAULT_GRADING_MODEL,
    user_label: Optional[str] = None,
    prompt_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Invoke the grading LLM to evaluate the student's answers.

    The grading prompt is sent as a cached system prompt (identical across every
    copy in a class) and the response is constrained to a JSON schema, so the
    result is guaranteed to be valid JSON.
    """
    client = client or build_client()
    prompt_file = prompt_path or PROMPT_PATH
    prompt_text = prompt_file.read_text(encoding="utf-8")
    solution_text = solution.source_text or json.dumps(solution.raw, ensure_ascii=False)
    content = [
        {"type": "text", "text": "Student analysis JSON:"},
        {"type": "text", "text": json.dumps(analysis, ensure_ascii=False)},
        {"type": "text", "text": "Official quiz YAML source:"},
        {"type": "text", "text": solution_text},
    ]
    grades, _usage = complete_json(
        client,
        model=model,
        system=prompt_text,
        content=content,
        schema=grading_response_schema(),
        max_tokens=16000,
        user_label=user_label,
    )
    return grades


def grading_response_schema() -> Dict[str, Any]:
    """JSON schema the grading model must satisfy (structured outputs)."""
    question_schema = {
        "type": "object",
        "required": [
            "id",
            "label",
            "max_points",
            "awarded_ratio",
            "awarded_points",
            "status",
            "answer_summary",
            "justification",
            "remarks",
            "flags",
            "confidence",
        ],
        "additionalProperties": False,
        "properties": {
            "id": {"type": "integer"},
            "label": {"type": "string"},
            "max_points": {"type": "number"},
            "awarded_ratio": {"type": "number"},
            "awarded_points": {"type": "number"},
            "status": {
                "type": "string",
                "enum": ["correct", "partial", "incorrect", "missing", "invalid"],
            },
            "answer_summary": {"type": "string"},
            "justification": {"type": "string"},
            "remarks": {"type": "string"},
            "flags": {"type": "array", "items": {"type": "string"}},
            "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        },
    }
    return {
        "type": "object",
        "required": ["student", "quiz", "questions", "score", "final_report"],
        "additionalProperties": False,
        "properties": {
            "student": {
                "type": "object",
                "required": ["name", "identifier", "date"],
                "additionalProperties": False,
                "properties": {
                    "name": {"type": "string"},
                    "identifier": {"type": "string"},
                    "date": {"type": "string"},
                },
            },
            "quiz": {
                "type": "object",
                "required": ["title", "source_reference", "total_questions"],
                "additionalProperties": False,
                "properties": {
                    "title": {"type": "string"},
                    "source_reference": {"type": "string"},
                    "total_questions": {"type": "integer"},
                },
            },
            "questions": {"type": "array", "items": question_schema},
            "score": {
                "type": "object",
                "required": ["points_obtained", "points_total", "percentage"],
                "additionalProperties": False,
                "properties": {
                    "points_obtained": {"type": "number"},
                    "points_total": {"type": "number"},
                    "percentage": {"type": "number"},
                },
            },
            "final_report": {"type": "string"},
        },
    }


def compute_points_from_grades(
    grades: Dict[str, Any],
    solution: Solution,
) -> Tuple[float, float]:
    """
    Convert 'granted_ratio' values to actual points using the solution weighting.
    """
    mapping = solution_points_map(solution)
    got = 0.0
    for idx, q in enumerate(grades.get("questions", []), start=1):
        if not isinstance(q, dict):
            continue
        qid = _normalise_question_id(q.get("id"), fallback=idx)
        max_points = float(mapping.get(qid, 1.0))
        ratio_value = q.get("awarded_ratio")
        if ratio_value is None:
            ratio_value = q.get("granted_ratio")
        ratio = 0.0
        if ratio_value is not None:
            try:
                ratio = max(0.0, min(1.0, float(ratio_value)))
            except (TypeError, ValueError):
                ratio = 0.0
        elif "awarded_points" in q:
            try:
                ratio = float(q.get("awarded_points", 0.0)) / max_points if max_points else 0.0
            except (TypeError, ValueError):
                ratio = 0.0
        got += ratio * max_points
    return got, solution.total_points


def _normalise_question_id(raw_id: Any, *, fallback: int) -> int:
    """
    Convert various id representations (strings like 'q5') into an integer identifier.
    """
    if raw_id is None:
        return fallback
    if isinstance(raw_id, int):
        return raw_id
    if isinstance(raw_id, float) and raw_id.is_integer():
        return int(raw_id)
    if isinstance(raw_id, str):
        stripped = raw_id.strip()
        if stripped.isdigit():
            return int(stripped)
        match = re.search(r"(\d+)", stripped)
        if match:
            return int(match.group(1))
    return fallback


def _question_label(entry: Dict[str, Any], normalised_id: int) -> str:
    """
    Provide a human-readable label for a quiz question.
    """
    for key in ("label", "title", "question", "prompt", "_original_id", "id"):
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return f"Question {normalised_id}"
