"""Global analysis Agent (strong tier).

Reads sample chapters to produce style guide, character bible, and initial glossary candidates,
seeding character/terminology entries into the glossary store as a baseline for full-book translation.
"""

from __future__ import annotations

from typing import Any

from ..glossary.store import TYPE_PERSON, TYPE_TERM, GlossaryStore, GlossaryTerm
from . import prompts
from .base import Agent


def _text(value: Any, default: str = "") -> str:
    """Normalize model field to string; non-scalar values fall back to default."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    return default


class Analyzer(Agent):
    def analyze(self, sample_text: str) -> dict[str, Any]:
        """Analyze sample text and return sanitized style, character, and term info."""
        system = prompts.render("analyzer_system", src=self.src, tgt=self.tgt)
        user = prompts.render("analyzer_user", src=self.src, tgt=self.tgt, sample=sample_text)
        data = self._ask_json(system, user, tier="strong")
        if not isinstance(data, dict):
            data = {}
        for key in (
            "genre",
            "tone",
            "style_guide",
            "narration",
            "pacing",
            "register",
            "dialogue_style",
            "rhetoric",
        ):
            data[key] = _text(data.get(key))
        data["characters"] = self.dict_items(data.get("characters"))
        data["terms"] = self.dict_items(data.get("terms"))
        return data

    def seed_glossary(self, store: GlossaryStore, analysis: dict[str, Any]) -> int:
        """Seed analyzed characters and terms into glossary store, returning inserted count."""
        count = 0
        for ch in self.dict_items(analysis.get("characters")):
            source = _text(ch.get("source"))
            target = _text(ch.get("target"))
            if not source or not target:
                continue
            store.upsert_term(
                GlossaryTerm(
                    source=source,
                    target=target,
                    reading=_text(ch.get("reading")),
                    type=TYPE_PERSON,
                    gender=_text(ch.get("gender")),
                    note=_text(ch.get("note")),
                    first_chapter=0,
                ),
                chapter=0,
            )
            count += 1
        for tm in self.dict_items(analysis.get("terms")):
            source = _text(tm.get("source"))
            target = _text(tm.get("target"))
            if not source or not target:
                continue
            store.upsert_term(
                GlossaryTerm(
                    source=source,
                    target=target,
                    reading=_text(tm.get("reading")),
                    type=_text(tm.get("type"), TYPE_TERM),
                    note=_text(tm.get("note")),
                    first_chapter=0,
                ),
                chapter=0,
            )
            count += 1
        return count

    def style_brief(self, analysis: dict[str, Any]) -> str:
        """Condense analysis results into style and character brief for translator."""
        lines = []
        if analysis.get("genre"):
            lines.append(f"Genre: {analysis['genre']}")
        if analysis.get("tone"):
            lines.append(f"Tone: {analysis['tone']}")
        if analysis.get("style_guide"):
            lines.append(f"Style Guide: {analysis['style_guide']}")
        for key, tag in (
            ("narration", "Narration"),
            ("pacing", "Pacing"),
            ("register", "Register"),
            ("dialogue_style", "Dialogue Style"),
            ("rhetoric", "Rhetoric"),
        ):
            if analysis.get(key):
                lines.append(f"{tag}: {analysis[key]}")
        chars = self.dict_items(analysis.get("characters"))
        if chars:
            lines.append("Characters:")
            for c in chars:
                g = f", {c.get('gender')}" if c.get("gender") else ""
                note = f", {c.get('note')}" if c.get("note") else ""
                lines.append(
                    f"  - {c.get('target', c.get('source', ''))} ({c.get('source', '')}{g}{note})"
                )
        return "\n".join(lines)
