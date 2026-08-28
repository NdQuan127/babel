"""Review Agent (cheap tier) and back-translation sampling check.

Reviewer: Compares source/target segments to detect omissions, additions, mistranslations, terminology violations, and pronoun errors.
BackTranslator: Back-translates target text to source language to check for major semantic drift.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..llm.json_parser import parse_json_result
from . import langprofile, prompts
from .base import Agent


class ReviewOutputError(ValueError):
    """Structured review output protocol error."""

    def __init__(self, reason: str):
        super().__init__(f"Review output protocol error: {reason}")
        self.reason = reason


@dataclass(frozen=True)
class ReviewResult:
    """Structured result of a review call and local JSON repair status."""

    issues: list[dict[str, Any]]
    repaired: bool = False


def _backtrans_compare_system(src: str) -> str:
    """Generate system prompt for back-translation semantic comparison."""
    lbl = langprofile.label(src)
    return (
        f"You are a translation fidelity inspector. Given the original source ({lbl}) and "
        f"the back-translation into {lbl}, determine if their semantics are consistent. "
        "Report ONLY substantial deviations (missing information, changed meaning), ignoring phrasing differences. "
        'Output ONLY JSON: {"issues":[{"index":integer,"detail":"deviation description"}]}, or {"issues":[]} if none.'
    )


class Reviewer(Agent):
    def review(
        self, sources: list[str], targets: list[str], glossary_terms=None
    ) -> list[dict[str, Any]]:
        """Return list of issues: [{index,type,detail,suggestion}]."""
        return self.review_result(sources, targets, glossary_terms).issues

    def review_result(
        self,
        sources: list[str],
        targets: list[str],
        glossary_terms=None,
        *,
        trace: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> ReviewResult:
        """Return structured review result with recovery metadata."""
        if not sources:
            return ReviewResult([])
        system = prompts.render("reviewer_system", src=self.src, tgt=self.tgt)
        user = prompts.render(
            "reviewer_user",
            src=self.src,
            tgt=self.tgt,
            glossary=prompts.render_glossary(glossary_terms or []),
            n=len(sources),
            pairs=prompts.numbered_pairs(sources, targets),
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        if trace:
            trace("request", {"messages": [dict(message) for message in messages]})
        try:
            text = self.client.complete(
                messages,
                tier="cheap",
                json_mode=True,
                stage=type(self).__name__,
            )
        except Exception as error:
            if trace:
                trace(
                    "error",
                    {
                        "error_type": type(error).__name__,
                        "error": str(error),
                    },
                )
            raise
        if trace:
            trace("response", {"raw_response": text})
        try:
            parsed = parse_json_result(text)
        except ValueError:
            raise ReviewOutputError("malformed_json") from None
        data = parsed.value
        repaired = parsed.repaired
        if trace:
            trace(
                "parsed",
                {
                    "value": data,
                    "json_repaired": repaired,
                },
            )

        if not isinstance(data, dict):
            raise ReviewOutputError("response_not_object")
        if list(data)[-2:] != ["reviewed_segments", "complete"]:
            raise ReviewOutputError("completion_footer_not_last")
        reviewed_segments = data.get("reviewed_segments")
        if (
            isinstance(reviewed_segments, bool)
            or not isinstance(reviewed_segments, int)
            or reviewed_segments != len(sources)
        ):
            raise ReviewOutputError("reviewed_segments_mismatch")
        if data.get("complete") is not True:
            raise ReviewOutputError("completion_marker_missing")

        issues = data.get("issues")
        if not isinstance(issues, list):
            raise ReviewOutputError("issues_not_list")
        if any(not isinstance(item, dict) for item in issues):
            raise ReviewOutputError("issue_not_object")
        validated = self._validate_issues(issues, len(sources))
        return ReviewResult(validated, repaired=repaired)

    @staticmethod
    def _validate_issues(
        issues: list[dict[str, Any]],
        segment_count: int,
    ) -> list[dict[str, Any]]:
        """Validate and normalize candidate issues."""
        allowed_types = {
            "missing",
            "added",
            "mistranslation",
            "terminology",
            "pronoun",
        }
        for item in issues:
            index = item.get("index")
            if isinstance(index, str):
                try:
                    index = int(index.strip())
                except ValueError:
                    index = None
            if (
                isinstance(index, bool)
                or not isinstance(index, int)
                or not 0 <= index < segment_count
            ):
                raise ReviewOutputError("invalid_issue_index")
            if item.get("type") not in allowed_types:
                raise ReviewOutputError("invalid_issue_type")
            for field in ("detail", "suggestion"):
                value = item.get(field)
                if not isinstance(value, str) or not value.strip():
                    raise ReviewOutputError(f"invalid_issue_{field}")
        return [
            {
                "index": int(str(item["index"]).strip()),
                "type": item["type"],
                "detail": item["detail"].strip(),
                "suggestion": item["suggestion"].strip(),
            }
            for item in issues
        ]


class BackTranslator(Agent):
    """Back-translation inspector (fast tier)."""

    def backtranslate(self, targets: list[str]) -> list[str]:
        """Back-translate target language segments to source language."""
        if not targets:
            return []
        system = prompts.render("backtranslate_system", src=self.src, tgt=self.tgt)
        user = prompts.render(
            "backtranslate_user",
            src=self.src,
            tgt=self.tgt,
            n=len(targets),
            numbered_target=prompts.numbered(targets),
        )
        items = self._ask_json(
            system,
            user,
            tier="fast",
            key="backtranslations",
            default=[],
        )
        return [str(x) for x in items] if isinstance(items, list) else []

    def check(self, sources: list[str], targets: list[str]) -> list[dict[str, Any]]:
        """Back-translate and check sampled segments against sources, returning drift issues."""
        back = self.backtranslate(targets)
        if len(back) != len(sources):
            return []
        pairs = "\n".join(
            f"[{i}] Source: {s}\n    Back-translation: {b}" for i, (s, b) in enumerate(zip(sources, back))
        )
        return self.dict_items(
            self._ask_json(
                _backtrans_compare_system(self.src),
                pairs,
                tier="cheap",
                key="issues",
                default=[],
            )
        )
