"""Compatibility helpers for TRL/Transformers chat-template APIs.

TRL has moved its response helpers between releases.  Keep the experiment
protocol independent of that optional helper module while preserving the TRL
implementation whenever it is available.
"""

from __future__ import annotations

import json
import re
from typing import Any


def add_response_schema(processing_class: Any) -> Any:
    """Add TRL's response schema when the installed TRL exposes it."""
    try:
        from trl.chat_template_utils import add_response_schema as add_schema
    except (ImportError, ModuleNotFoundError):
        return processing_class
    return add_schema(processing_class)


def get_training_chat_template(
    processing_class: Any, *, required: bool = False
) -> str | None:
    """Return TRL's assistant-masking template.

    Inference can safely keep the model's native template. Training and mask
    audits must require TRL's patched template because it supplies the
    assistant-mask markers used by the loss contract.
    """
    try:
        from trl.chat_template_utils import (
            get_training_chat_template as get_template,
        )
    except (ImportError, ModuleNotFoundError):
        if required:
            raise RuntimeError(
                "This operation requires trl.chat_template_utils, but it is "
                "missing. Reinstall the pinned TRL package before training or "
                "auditing assistant-only loss."
            ) from None
        return None
    return get_template(processing_class)


def parse_response(tokenizer: Any, ids: list[int], prefix: list[int] | None = None) -> dict[str, Any]:
    """Parse a generated assistant response across TRL/Transformers versions.

    The final text fallback is intentional: ``normalize_tool_response`` still
    validates the exact tool-call JSON shape and leaves malformed calls as
    ordinary content for the environment to penalize.
    """
    try:
        from trl.chat_template_utils import parse_response as trl_parse_response
    except (ImportError, ModuleNotFoundError):
        trl_parse_response = None

    if trl_parse_response is not None:
        try:
            return trl_parse_response(tokenizer, ids, prefix=prefix)
        except (AttributeError, TypeError, ValueError):
            pass

    tokenizer_parser = getattr(tokenizer, "parse_response", None)
    if callable(tokenizer_parser):
        try:
            if prefix is not None:
                try:
                    parsed = tokenizer_parser(ids, prefix=prefix)
                except TypeError:
                    parsed = tokenizer_parser(ids)
            else:
                parsed = tokenizer_parser(ids)
            if parsed is not None:
                return parsed
        except (AttributeError, TypeError, ValueError):
            pass

    # Qwen3's native tokenizer format is stable across the Transformers 5.x
    # versions used by this project: tool calls are JSON inside <tool_call>
    # markers and turns end with <|im_end|>. Parse only complete valid blocks.
    text = tokenizer.decode(ids, skip_special_tokens=False)
    text = text.removeprefix("<|im_start|>assistant\n")
    text = re.sub(r"<think>[\s\S]*?</think>\s*", "", text, count=1)
    calls: list[dict[str, Any]] = []
    for match in re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", text, flags=re.DOTALL):
        try:
            candidate = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if (
            isinstance(candidate, dict)
            and isinstance(candidate.get("name"), str)
            and isinstance(candidate.get("arguments"), dict)
        ):
            calls.append(
                {
                    "type": "function",
                    "function": {
                        "name": candidate["name"],
                        "arguments": candidate["arguments"],
                    },
                }
            )
    if calls:
        content = re.sub(r"<tool_call>\s*.*?\s*</tool_call>", "", text, flags=re.DOTALL)
        content = re.sub(r"(?:<\|im_end\|>|<\|endoftext\|>)\s*$", "", content).strip()
        return {"role": "assistant", "content": content, "tool_calls": calls}

    text = re.sub(r"(?:<\|im_end\|>|<\|endoftext\|>)\s*$", "", text).strip()
    return {"role": "assistant", "content": text}
