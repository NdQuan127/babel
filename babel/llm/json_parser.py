"""Loose JSON parsing for model responses."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from json_repair import repair_json


class JsonParseError(ValueError):
    """Raised when model response is not valid JSON even after local repair."""


@dataclass(frozen=True)
class JsonParseResult:
    """Parsed model JSON result and whether it underwent syntax repair."""

    value: Any
    repaired: bool


def parse_json_result(text: str) -> JsonParseResult:
    """Parse model JSON and accurately indicate whether syntax repair was used."""
    raw = (text or "").strip()
    try:
        return JsonParseResult(json.loads(raw), repaired=False)
    except (json.JSONDecodeError, TypeError):
        pass

    try:
        value = repair_json(
            raw,
            return_objects=True,
            skip_json_loads=True,
        )
    except Exception as error:
        raise JsonParseError(f"Could not parse JSON: {raw[:200]!r}") from error
    if value == "":
        raise JsonParseError(f"Could not parse JSON: {raw[:200]!r}")
    return JsonParseResult(value, repaired=True)


def parse_json_loose(text: str) -> Any:
    """Return parsed model JSON value, with fault-tolerant parsing via json-repair."""
    return parse_json_result(text).value
