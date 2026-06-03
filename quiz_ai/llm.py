"""
Thin helpers around the Anthropic SDK used by the CLI commands.

The project used to target the OpenAI Responses API; it now talks to Claude
through the official ``anthropic`` SDK. The three pipeline stages use tiered
models: a fast vision model for the descriptive analysis (run once per copy on
the whole PDF) and the most capable model for the reasoning-heavy grading.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import anthropic

# Tiered defaults --------------------------------------------------------------
# Vision analysis is high volume and reads handwriting from full pages: Sonnet
# is strong and cheap enough here. Grading is reasoning-heavy: use Opus.
DEFAULT_VISION_MODEL = "claude-sonnet-4-6"
DEFAULT_GRADING_MODEL = "claude-opus-4-8"
DEFAULT_FEEDBACK_MODEL = "claude-sonnet-4-6"

# Default upper bound on generated tokens for the long structured outputs.
DEFAULT_MAX_TOKENS = 32000


def build_client(timeout: float = 600.0, max_retries: int = 4) -> anthropic.Anthropic:
    """
    Instantiate an Anthropic client.

    Credentials are resolved from the environment (``ANTHROPIC_API_KEY`` or an
    ``ant auth login`` profile). The SDK already retries 429/5xx with backoff;
    we only widen the defaults for the long-running vision calls.
    """
    return anthropic.Anthropic(timeout=timeout, max_retries=max_retries)


def _media_type_for(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".png":
        return "image/png"
    if suffix == ".webp":
        return "image/webp"
    if suffix == ".gif":
        return "image/gif"
    return "image/jpeg"


def image_block(image_path: Path, *, cache: bool = False) -> Dict[str, Any]:
    """Build a base64 image content block for the Messages API."""
    if not image_path.exists():
        raise FileNotFoundError(f"Image does not exist: {image_path}")
    encoded = base64.standard_b64encode(image_path.read_bytes()).decode("ascii")
    block: Dict[str, Any] = {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": _media_type_for(image_path),
            "data": encoded,
        },
    }
    if cache:
        block["cache_control"] = {"type": "ephemeral"}
    return block


def pdf_document_block(pdf_path: Path, *, cache: bool = False) -> Dict[str, Any]:
    """
    Build a native PDF ``document`` content block (base64).

    Claude ingests the PDF directly — both the rendered pages and any text
    layer — so we no longer rasterise or crop the scan ourselves.
    """
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF does not exist: {pdf_path}")
    encoded = base64.standard_b64encode(pdf_path.read_bytes()).decode("ascii")
    block: Dict[str, Any] = {
        "type": "document",
        "source": {
            "type": "base64",
            "media_type": "application/pdf",
            "data": encoded,
        },
    }
    if cache:
        block["cache_control"] = {"type": "ephemeral"}
    return block


def system_blocks(prompt_text: str, *, cache: bool = True) -> List[Dict[str, Any]]:
    """
    Wrap a system prompt as a cacheable text block.

    The system prompt is identical across every copy in a class, so caching it
    means each subsequent request only pays ~10% of its input cost.
    """
    block: Dict[str, Any] = {"type": "text", "text": prompt_text}
    if cache:
        block["cache_control"] = {"type": "ephemeral"}
    return [block]


def extract_text(message: Any) -> str:
    """Concatenate the text content blocks of a Messages API response."""
    parts: List[str] = []
    for block in getattr(message, "content", []) or []:
        if getattr(block, "type", None) == "text":
            parts.append(getattr(block, "text", "") or "")
    return "".join(parts).strip()


def usage_dict(message: Any) -> Dict[str, int]:
    """
    Normalise token usage from a Messages API response.

    ``total_tokens`` accounts for the full prompt (uncached + cache read +
    cache write) plus generated tokens, so cached runs still report the true
    amount of context processed.
    """
    usage = getattr(message, "usage", None)

    def _pluck(name: str) -> int:
        value = getattr(usage, name, None) if usage is not None else None
        return int(value) if isinstance(value, int) else 0

    input_tokens = _pluck("input_tokens")
    output_tokens = _pluck("output_tokens")
    cache_read = _pluck("cache_read_input_tokens")
    cache_creation = _pluck("cache_creation_input_tokens")
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_input_tokens": cache_read,
        "cache_creation_input_tokens": cache_creation,
        "total_tokens": input_tokens + output_tokens + cache_read + cache_creation,
    }


def complete_json(
    client: anthropic.Anthropic,
    *,
    model: str,
    system: str,
    content: List[Dict[str, Any]],
    schema: Dict[str, Any],
    max_tokens: int = DEFAULT_MAX_TOKENS,
    thinking: bool = True,
    thinking_budget: Optional[int] = None,
    user_label: Optional[str] = None,
) -> tuple[Any, Dict[str, int]]:
    """
    Run a single message that is constrained to a JSON schema and return the
    parsed object plus token usage.

    Structured outputs guarantee the response matches ``schema`` — there is no
    fragile ``json.loads`` of free-form text to fail on. The request is
    streamed so large outputs do not trip the SDK's HTTP timeout guard.

    ``thinking_budget`` caps the reasoning tokens. Without it the model uses
    *adaptive* thinking, which on a large transcription task can consume the
    whole ``max_tokens`` budget before any JSON is emitted (the response then
    stops on ``max_tokens`` with thinking only). A bounded budget reserves room
    for the structured output; ``max_tokens`` must stay strictly larger.
    """
    if thinking and thinking_budget is not None and max_tokens <= thinking_budget:
        max_tokens = thinking_budget + DEFAULT_MAX_TOKENS

    kwargs: Dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "system": system_blocks(system),
        "messages": [{"role": "user", "content": content}],
        "output_config": {"format": {"type": "json_schema", "schema": schema}},
    }
    if thinking:
        if thinking_budget is not None:
            kwargs["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
        else:
            kwargs["thinking"] = {"type": "adaptive"}
    if user_label:
        kwargs["metadata"] = {"user_id": user_label}

    with client.messages.stream(**kwargs) as stream:
        message = stream.get_final_message()

    raw_text = extract_text(message)
    if not raw_text:
        stop_reason = getattr(message, "stop_reason", None)
        if stop_reason == "max_tokens":
            raise RuntimeError(
                f"Model {model} hit max_tokens ({max_tokens}) before returning JSON "
                "(likely spent on thinking). Lower thinking_budget or raise max_tokens."
            )
        raise RuntimeError(f"Model {model} returned an empty response.")
    return json.loads(raw_text), usage_dict(message)


def complete_text(
    client: anthropic.Anthropic,
    *,
    model: str,
    system: str,
    content: List[Dict[str, Any]],
    max_tokens: int = 4000,
    thinking: bool = True,
    user_label: Optional[str] = None,
) -> tuple[str, Dict[str, int]]:
    """Run a single message that returns free-form text (e.g. an email)."""
    kwargs: Dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "system": system_blocks(system),
        "messages": [{"role": "user", "content": content}],
    }
    if thinking:
        kwargs["thinking"] = {"type": "adaptive"}
    if user_label:
        kwargs["metadata"] = {"user_id": user_label}

    with client.messages.stream(**kwargs) as stream:
        message = stream.get_final_message()
    return extract_text(message), usage_dict(message)
