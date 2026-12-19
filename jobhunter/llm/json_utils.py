"""Helpers to get reliable JSON out of LLMs (any provider, any size)."""
from __future__ import annotations

import json
import re
import types
import typing
from typing import Any, Literal, get_args, get_origin

from pydantic import BaseModel


class JSONExtractionError(ValueError):
    pass


def _strip_thinking(text: str) -> str:
    # Reasoning models served locally (qwen3, deepseek-r1) may wrap thoughts in <think> tags.
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)


def _balanced_candidates(text: str):
    """Yield every balanced {...} or [...] substring, outermost first."""
    for start, ch in enumerate(text):
        if ch not in "{[":
            continue
        close = "}" if ch == "{" else "]"
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == ch:
                depth += 1
            elif c == close:
                depth -= 1
                if depth == 0:
                    yield text[start:i + 1]
                    break


def _repair(s: str) -> str:
    s = re.sub(r",\s*([}\]])", r"\1", s)  # trailing commas
    s = s.replace("“", '"').replace("”", '"')
    return s


def extract_json(text: str) -> Any:
    """Find and parse the JSON payload inside an LLM answer.

    Handles: ```json fences, prose before/after, <think> blocks, trailing commas.
    """
    if text is None:
        raise JSONExtractionError("empty answer")
    text = _strip_thinking(text).strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    attempts = [fence.group(1).strip()] if fence else []
    attempts.append(text)
    for att in attempts:
        for candidate in (att, _repair(att)):
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass
        for cand in _balanced_candidates(att):
            for c in (cand, _repair(cand)):
                try:
                    return json.loads(c)
                except json.JSONDecodeError:
                    continue
    raise JSONExtractionError(f"no valid JSON found in: {text[:200]!r}")


# ---------------------------------------------------------------------------- schema hints
def _type_hint(tp: Any, indent: int) -> str:
    origin = get_origin(tp)
    args = get_args(tp)
    if origin in (typing.Union, types.UnionType):
        non_none = [a for a in args if a is not type(None)]
        return _type_hint(non_none[0], indent) if non_none else "null"
    if origin is Literal:
        return " | ".join(json.dumps(a) for a in args)
    if origin in (list, tuple, set):
        inner = _type_hint(args[0], indent) if args else "any"
        return f"[{inner}, ...]"
    if origin is dict:
        return "{string: " + (_type_hint(args[1], indent) if len(args) > 1 else "any") + "}"
    if isinstance(tp, type) and issubclass(tp, BaseModel):
        return schema_hint(tp, indent)
    return {str: "string", int: "integer", float: "number", bool: "boolean"}.get(tp, "any")


def schema_hint(model: type[BaseModel], indent: int = 0) -> str:
    """A compact, human-like description of the JSON we expect.

    Much shorter than ``model_json_schema()`` (fewer tokens) and easier for small models.
    """
    pad = "  " * (indent + 1)
    lines = ["{"]
    for name, field in model.model_fields.items():
        hint = _type_hint(field.annotation, indent + 1)
        desc = f"  // {field.description}" if field.description else ""
        lines.append(f'{pad}"{name}": {hint},{desc}')
    lines.append("  " * indent + "}")
    return "\n".join(lines)
