"""
High-level orchestrator to run the analysis step on scanned quiz responses.

The analysis sends the **whole scanned PDF** to Claude in a single call and
asks for a structured, per-question description plus the student's identity.
There is no region cropping anymore: modern vision models read a full page (and
the cross-page context that matters when handwriting bleeds between questions)
directly from the PDF.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import anthropic

from .anchors import Anchors, extract_anchors, load_anchors
from .llm import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_VISION_MODEL,
    build_client,
    complete_json,
    pdf_document_block,
)
from .utils import ensure_directory, write_json

PROMPT_PATH = Path(__file__).resolve().parent / "assets" / "prompts" / "analysis.prompt.md"
# Prompt used when annotation coordinates must be produced alongside the analysis.
LOCATED_PROMPT_PATH = Path(__file__).resolve().parent / "assets" / "prompts" / "analysis.located.prompt.md"
# Kept for backward compatibility with callers that still pass a title prompt.
TITLE_PROMPT_PATH = Path(__file__).resolve().parent / "assets" / "prompts" / "title_page.prompt.md"

ProgressCallback = Callable[[str, Dict[str, Any]], None]


@dataclass(frozen=True)
class AnalysisItem:
    """Single analyzed question."""

    question_id: int
    page_index: int
    region_index: int
    image_path: Optional[Path]
    raw_response: str
    parsed_json: Optional[object]
    question_kind: Optional[str] = None
    summary: Optional[str] = None
    usage: Optional[Dict[str, int]] = None


@dataclass(frozen=True)
class UsageSummary:
    """Aggregated token usage for the whole run."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True)
class AnalysisResult:
    """Rich result returned by :func:`run_analysis`."""

    items: List[AnalysisItem]
    usage: UsageSummary
    elapsed_seconds: float
    total_pages: int
    pages_with_regions: int
    pages_processed: int
    total_regions_expected: int
    questions_processed: int
    question_ids: List[int]
    expected_question_ids: List[int]
    missing_question_ids: List[int]
    ambiguous_question_ids: List[int]

    def __iter__(self) -> Iterable[AnalysisItem]:
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> AnalysisItem:
        return self.items[index]


def load_or_extract_anchors(
    *,
    anchors_path: Optional[Path],
    source_pdf: Optional[Path],
    anchor_overlap_mm: float = 3.0,
) -> Anchors:
    """
    Load anchors from a JSON file or extract them from the source PDF if needed.

    Anchors are no longer used to crop the analysis input — they are kept only
    to know the expected question identifiers and for the annotation step.
    """
    if anchors_path:
        return load_anchors(anchors_path)
    if not source_pdf:
        raise ValueError("Either anchors_path or source_pdf must be provided.")
    return extract_anchors(source_pdf, overlap=anchor_overlap_mm)


def expected_ids_from_anchors(anchors: Optional[Anchors]) -> List[int]:
    """Collect the question identifiers declared by the anchors, if any."""
    if anchors is None:
        return []
    return sorted({region.qnum for page in anchors.pages for region in page.regions_mm})


def _utc_now_iso() -> str:
    """Return the current UTC timestamp formatted as ISO 8601 with second precision."""
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def _count_pages(pdf_path: Path) -> int:
    """Best-effort page count (used for progress display only)."""
    try:
        import fitz  # PyMuPDF, already a dependency

        with fitz.open(str(pdf_path)) as doc:
            return doc.page_count
    except Exception:  # pragma: no cover - defensive
        return 0


def _coerce_int(value: Any, fallback: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback


def _extract_question_kind(parsed: Optional[object]) -> Optional[str]:
    """Identify the question type from a parsed question payload."""
    if isinstance(parsed, dict):
        kind = parsed.get("kind")
        if isinstance(kind, str) and kind.strip():
            return kind.strip()
    return None


def _extract_summary_text(parsed: Optional[object], max_len: int = 160) -> str:
    """Build a short human-readable summary from the parsed question payload."""
    text = ""
    if isinstance(parsed, dict):
        for key in ("analysis", "summary", "handwriting"):
            value = parsed.get(key)
            if isinstance(value, str) and value.strip():
                text = value.strip()
                break
    text = " ".join(text.split())
    if not text:
        return "No summary available."
    if len(text) > max_len:
        text = text[: max_len - 1].rstrip() + "…"
    return text


def _detect_ambiguity(parsed: Optional[object]) -> bool:
    """Heuristic to detect ambiguous markings in a parsed question payload."""
    markers = ("ambig", "uncertain", "doute", "indet", "dubious", "incertain")

    def _hit(value: Any) -> bool:
        return isinstance(value, str) and any(marker in value.lower() for marker in markers)

    if not isinstance(parsed, dict):
        return False
    for key in ("analysis", "summary", "comment", "status"):
        if _hit(parsed.get(key)):
            return True
    choices = parsed.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if isinstance(choice, dict):
                for key in ("mark", "analysis", "comment"):
                    if _hit(choice.get(key)):
                        return True
    return False


def _question_range(ids: Iterable[int]) -> Optional[Dict[str, int]]:
    values = sorted(set(ids))
    if not values:
        return None
    return {"min": values[0], "max": values[-1]}


def run_analysis(
    *,
    responses_pdf: Path,
    output_dir: Path,
    client: Optional[anthropic.Anthropic] = None,
    prompt_path: Path = PROMPT_PATH,
    model: str = DEFAULT_VISION_MODEL,
    anchors: Optional[Anchors] = None,
    expected_question_ids: Optional[Sequence[int]] = None,
    user_label: Optional[str] = None,
    progress: Optional[ProgressCallback] = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    located: bool = False,
    # Accepted for backward compatibility; ignored now that there is no crop.
    title_prompt_path: Optional[Path] = None,
    dpi: Optional[int] = None,
) -> AnalysisResult:
    """
    Analyse ``responses_pdf`` in a single Claude call and return an
    :class:`AnalysisResult`.
    """
    if not responses_pdf.exists():
        raise FileNotFoundError(f"Responses PDF does not exist: {responses_pdf}")

    prompt_text = prompt_path.read_text(encoding="utf-8")
    client = client or build_client()
    ensure_directory(output_dir)

    if expected_question_ids is None:
        expected_question_ids = expected_ids_from_anchors(anchors)
    expected_question_ids = sorted({int(q) for q in expected_question_ids})
    expected_question_id_set = set(expected_question_ids)

    def emit(event: str, payload: Optional[Dict[str, Any]] = None) -> None:
        if progress is not None:
            progress(event, payload or {})

    start_perf = time.perf_counter()
    started_at = _utc_now_iso()

    total_pages = _count_pages(responses_pdf)

    aggregated: Dict[str, Any] = {
        "source_pdf": str(responses_pdf),
        "model": model,
        "prompt_path": str(prompt_path),
        "user_label": user_label,
        "started_at": started_at,
        "completed_at": None,
        "duration_seconds": None,
        "stats": {
            "total_pages": total_pages,
            "pages_with_regions": total_pages,
            "pages_processed": 0,
            "total_regions_expected": len(expected_question_ids),
            "questions_processed": 0,
            "question_ids": [],
            "question_range": None,
            "missing_question_ids": [],
            "ambiguous_question_ids": [],
        },
        "usage": {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "total_tokens": 0,
        },
        "metadata": {
            "student_name": "",
            "student_name_confidence": "",
            "student_name_raw": "",
            "notes": "",
            "grading_date": started_at.split("T")[0],
            "raw_response": "",
        },
        "items": [],
    }
    analysis_path = output_dir / "analysis.json"
    write_json(analysis_path, aggregated)

    emit(
        "run:init",
        {
            "total_regions_expected": len(expected_question_ids),
            "pages_with_regions": total_pages,
        },
    )
    emit("run:pages_ready", {"total_pages": total_pages})

    instruction = (
        "Analyse this scanned quiz. It contains one student's answers across "
        "all pages. First read the top of the first page to identify the "
        "student. Then enumerate EVERY question in printed order, keeping the "
        "printed question numbers as ids, and describe the visible marks and "
        "handwriting for each. Do not crop or skip any question."
    )
    if located:
        instruction += (
            " Number the questions with GLOBAL integer ids in printed order "
            "(1, 2, 3, …) regardless of the per-problem letter labels, and put "
            "the printed label (e.g. '1(a)') in the `label` field. For every "
            "question also return a `location`: the zero-based `page_index` of "
            "the page holding the question's printed number, and `marker_y`, "
            "the vertical position of that printed number/label as a fraction "
            "of page height from the TOP (0..1). marker_y must line up with the "
            "question's `(x)` label, not the answer or blank space below it."
        )
    if expected_question_ids:
        instruction += (
            f" The quiz is expected to contain {len(expected_question_ids)} "
            f"questions (ids {expected_question_ids[0]}..{expected_question_ids[-1]})."
        )

    response_schema = analysis_response_schema_located() if located else analysis_response_schema()

    content = [
        pdf_document_block(responses_pdf),
        {"type": "text", "text": instruction},
    ]

    emit("question:request", {"position": 0, "total": len(expected_question_ids)})

    # Bound the reasoning so the model never spends the whole budget thinking
    # and leaves no room for the (large) structured transcription.
    analysis_max_tokens = max(max_tokens, 48000)
    parsed, usage = complete_json(
        client,
        model=model,
        system=prompt_text,
        content=content,
        schema=response_schema,
        max_tokens=analysis_max_tokens,
        thinking_budget=12000,
        user_label=user_label,
    )

    metadata = parsed.get("student_metadata") if isinstance(parsed, dict) else {}
    if isinstance(metadata, dict):
        meta_block = aggregated["metadata"]
        meta_block["student_name"] = str(metadata.get("student_name") or "").strip()
        meta_block["student_name_confidence"] = str(metadata.get("student_name_confidence") or "").strip()
        meta_block["student_name_raw"] = str(
            metadata.get("student_name_raw") or metadata.get("student_name") or ""
        ).strip()
        notes = metadata.get("notes")
        if isinstance(notes, str) and notes.strip():
            meta_block["notes"] = notes.strip()
    aggregated["metadata"]["raw_response"] = ""

    raw_questions = parsed.get("questions") if isinstance(parsed, dict) else []
    if not isinstance(raw_questions, list):
        raw_questions = []

    items: List[AnalysisItem] = []
    question_ids_seen: set[int] = set()
    ambiguous_questions: set[int] = set()
    total_questions = len(raw_questions) or len(expected_question_ids)

    for position, raw in enumerate(raw_questions, start=1):
        if not isinstance(raw, dict):
            continue
        qid = _coerce_int(raw.get("id"), position)
        page_index = _coerce_int(raw.get("page_index"), -1)
        kind = _extract_question_kind(raw)
        summary_text = _extract_summary_text(raw)
        if _detect_ambiguity(raw):
            ambiguous_questions.add(qid)

        # Surface the whole-call token usage once, on the first question, so the
        # progress display and aggregates stay correct without double-counting.
        item_usage = usage if position == 1 else {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
        }

        emit(
            "question:start",
            {
                "question_id": qid,
                "region_index": 0,
                "position": position,
                "total": total_questions,
                "question_kind": kind,
            },
        )

        item = AnalysisItem(
            question_id=qid,
            page_index=page_index,
            region_index=0,
            image_path=None,
            raw_response="",
            parsed_json=raw,
            question_kind=kind,
            summary=summary_text,
            usage=item_usage,
        )
        items.append(item)
        question_ids_seen.add(qid)

        aggregated["items"].append(
            {
                "question_id": item.question_id,
                "page_index": item.page_index,
                "region_index": item.region_index,
                "image": "",
                "raw_response": item.raw_response,
                "json": item.parsed_json,
                "question_kind": item.question_kind,
                "summary": item.summary,
                "usage": item.usage,
            }
        )

        emit(
            "question:result",
            {
                "question_id": qid,
                "page_number": (page_index + 1) if page_index >= 0 else None,
                "question_kind": kind,
                "summary": summary_text,
                "usage": item_usage,
                "position": position,
                "total": total_questions,
            },
        )

    elapsed_seconds = time.perf_counter() - start_perf
    completed_at = _utc_now_iso()

    missing_ids = sorted(expected_question_id_set - question_ids_seen) if expected_question_id_set else []

    aggregated["completed_at"] = completed_at
    aggregated["duration_seconds"] = elapsed_seconds
    aggregated["usage"] = dict(usage)
    stats = aggregated["stats"]
    stats["pages_processed"] = total_pages
    stats["questions_processed"] = len(items)
    stats["question_ids"] = sorted(question_ids_seen)
    stats["question_range"] = _question_range(question_ids_seen)
    stats["missing_question_ids"] = missing_ids
    stats["ambiguous_question_ids"] = sorted(ambiguous_questions)
    write_json(analysis_path, aggregated)

    emit(
        "run:complete",
        {
            "elapsed_seconds": elapsed_seconds,
            "questions_processed": len(items),
            "total_pages": total_pages,
        },
    )

    usage_summary = UsageSummary(
        input_tokens=usage["input_tokens"],
        output_tokens=usage["output_tokens"],
        total_tokens=usage["total_tokens"],
    )

    return AnalysisResult(
        items=items,
        usage=usage_summary,
        elapsed_seconds=elapsed_seconds,
        total_pages=total_pages,
        pages_with_regions=total_pages,
        pages_processed=total_pages,
        total_regions_expected=len(expected_question_ids),
        questions_processed=len(items),
        question_ids=sorted(question_ids_seen),
        expected_question_ids=list(expected_question_ids),
        missing_question_ids=missing_ids,
        ambiguous_question_ids=sorted(ambiguous_questions),
    )


def analysis_response_schema() -> Dict[str, Any]:
    """JSON schema the vision model must satisfy (structured outputs)."""
    choice_schema = {
        "type": "object",
        "required": ["text", "mark", "comment", "analysis"],
        "additionalProperties": False,
        "properties": {
            "text": {"type": "string"},
            "mark": {"type": "string"},
            "comment": {"type": "string"},
            "analysis": {"type": "string"},
        },
    }
    question_schema = {
        "type": "object",
        "required": [
            "id",
            "page_index",
            "kind",
            "question_text",
            "choices",
            "handwriting",
            "drawings",
            "analysis",
        ],
        "additionalProperties": False,
        "properties": {
            "id": {"type": "integer"},
            "page_index": {"type": "integer"},
            "kind": {"type": "string", "enum": ["mcq", "fillin", "open", "other"]},
            "question_text": {"type": "string"},
            "choices": {"type": "array", "items": choice_schema},
            "handwriting": {"type": "string"},
            "drawings": {"type": "string"},
            "analysis": {"type": "string"},
        },
    }
    metadata_schema = {
        "type": "object",
        "required": [
            "student_name",
            "student_name_confidence",
            "student_name_raw",
            "notes",
        ],
        "additionalProperties": False,
        "properties": {
            "student_name": {"type": "string"},
            "student_name_confidence": {
                "type": "string",
                "enum": ["high", "medium", "low", ""],
            },
            "student_name_raw": {"type": "string"},
            "notes": {"type": "string"},
        },
    }
    return {
        "type": "object",
        "required": ["student_metadata", "questions"],
        "additionalProperties": False,
        "properties": {
            "student_metadata": metadata_schema,
            "questions": {"type": "array", "items": question_schema},
        },
    }


def analysis_response_schema_located() -> Dict[str, Any]:
    """
    Variant of :func:`analysis_response_schema` that also asks the model for a
    printed ``label`` and an annotation ``location`` (free-space box) per
    question, so the annotated PDF can be produced without anchors.
    """
    choice_schema = {
        "type": "object",
        "required": ["text", "mark", "comment", "analysis"],
        "additionalProperties": False,
        "properties": {
            "text": {"type": "string"},
            "mark": {"type": "string"},
            "comment": {"type": "string"},
            "analysis": {"type": "string"},
        },
    }
    # Note: structured outputs reject numeric `minimum`/`maximum` constraints, so
    # the [0, 1] range is enforced by the prompt and clamped at render time.
    location_schema = {
        "type": "object",
        "required": ["page_index", "marker_y"],
        "additionalProperties": False,
        "properties": {
            "page_index": {"type": "integer"},
            "marker_y": {"type": "number"},
        },
    }
    question_schema = {
        "type": "object",
        "required": [
            "id",
            "label",
            "page_index",
            "kind",
            "question_text",
            "choices",
            "handwriting",
            "drawings",
            "analysis",
            "legibility",
            "location",
        ],
        "additionalProperties": False,
        "properties": {
            "id": {"type": "integer"},
            "label": {"type": "string"},
            "page_index": {"type": "integer"},
            "kind": {"type": "string", "enum": ["mcq", "fillin", "open", "other"]},
            "question_text": {"type": "string"},
            "choices": {"type": "array", "items": choice_schema},
            "handwriting": {"type": "string"},
            "drawings": {"type": "string"},
            "analysis": {"type": "string"},
            "legibility": {"type": "string", "enum": ["high", "medium", "low"]},
            "location": location_schema,
        },
    }
    metadata_schema = {
        "type": "object",
        "required": [
            "student_name",
            "student_name_confidence",
            "student_name_raw",
            "notes",
        ],
        "additionalProperties": False,
        "properties": {
            "student_name": {"type": "string"},
            "student_name_confidence": {
                "type": "string",
                "enum": ["high", "medium", "low", ""],
            },
            "student_name_raw": {"type": "string"},
            "notes": {"type": "string"},
        },
    }
    return {
        "type": "object",
        "required": ["student_metadata", "questions"],
        "additionalProperties": False,
        "properties": {
            "student_metadata": metadata_schema,
            "questions": {"type": "array", "items": question_schema},
        },
    }


def analysis_output_schema() -> Dict[str, Any]:
    """Return the JSON Schema describing the analysis.json output file."""
    usage_schema = {
        "type": "object",
        "properties": {
            "input_tokens": {"type": "integer", "minimum": 0},
            "output_tokens": {"type": "integer", "minimum": 0},
            "cache_read_input_tokens": {"type": "integer", "minimum": 0},
            "cache_creation_input_tokens": {"type": "integer", "minimum": 0},
            "total_tokens": {"type": "integer", "minimum": 0},
        },
        "additionalProperties": True,
    }

    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "QuizAIAnalysis",
        "type": "object",
        "required": ["source_pdf", "model", "items", "stats", "usage", "metadata"],
        "properties": {
            "source_pdf": {"type": "string"},
            "model": {"type": "string"},
            "prompt_path": {"type": "string"},
            "user_label": {"type": ["string", "null"]},
            "started_at": {"type": "string", "format": "date-time"},
            "completed_at": {"type": ["string", "null"], "format": "date-time"},
            "duration_seconds": {"type": ["number", "null"], "minimum": 0},
            "metadata": {
                "type": "object",
                "required": [
                    "student_name",
                    "student_name_confidence",
                    "student_name_raw",
                    "notes",
                    "grading_date",
                    "raw_response",
                ],
                "properties": {
                    "student_name": {"type": "string"},
                    "student_name_confidence": {"type": "string"},
                    "student_name_raw": {"type": "string"},
                    "notes": {"type": "string"},
                    "grading_date": {"type": "string"},
                    "raw_response": {"type": "string"},
                },
                "additionalProperties": True,
            },
            "stats": {
                "type": "object",
                "required": [
                    "total_pages",
                    "pages_processed",
                    "total_regions_expected",
                    "questions_processed",
                    "question_ids",
                    "question_range",
                    "missing_question_ids",
                    "ambiguous_question_ids",
                ],
                "properties": {
                    "total_pages": {"type": "integer", "minimum": 0},
                    "pages_with_regions": {"type": "integer", "minimum": 0},
                    "pages_processed": {"type": "integer", "minimum": 0},
                    "total_regions_expected": {"type": "integer", "minimum": 0},
                    "questions_processed": {"type": "integer", "minimum": 0},
                    "question_ids": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 0},
                        "uniqueItems": True,
                    },
                    "question_range": {
                        "type": ["object", "null"],
                        "required": ["min", "max"],
                        "properties": {
                            "min": {"type": "integer"},
                            "max": {"type": "integer"},
                        },
                        "additionalProperties": False,
                    },
                    "missing_question_ids": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 0},
                        "uniqueItems": True,
                    },
                    "ambiguous_question_ids": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 0},
                        "uniqueItems": True,
                    },
                },
                "additionalProperties": True,
            },
            "usage": usage_schema,
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": [
                        "question_id",
                        "json",
                        "question_kind",
                        "summary",
                        "usage",
                    ],
                    "properties": {
                        "question_id": {"type": "integer"},
                        "page_index": {"type": "integer"},
                        "region_index": {"type": "integer"},
                        "image": {"type": "string"},
                        "raw_response": {"type": "string"},
                        "json": {
                            "type": [
                                "object",
                                "array",
                                "string",
                                "number",
                                "boolean",
                                "null",
                            ],
                        },
                        "question_kind": {"type": ["string", "null"]},
                        "summary": {"type": ["string", "null"]},
                        "usage": usage_schema,
                    },
                    "additionalProperties": True,
                },
            },
        },
        "additionalProperties": True,
    }
