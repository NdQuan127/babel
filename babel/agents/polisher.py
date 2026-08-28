"""Polishing Agent (strong tier).

Applies literary polishing to translated text while strictly preserving information and segment count.
Falls back safely to original translation on alignment or JSON errors.
"""

from __future__ import annotations

from ..glossary.store import GlossaryTerm
from . import prompts
from .base import Agent


class Polisher(Agent):
    def polish(
        self,
        targets: list[str],
        *,
        glossary_terms: list[GlossaryTerm] | None = None,
        style: str = "",
    ) -> list[str]:
        """Polish equal-length target segments; returns input on failure or length mismatch."""
        if not targets:
            return []
        n = len(targets)
        system = prompts.render("polisher_system", src=self.src, tgt=self.tgt, n=n)
        user = prompts.render(
            "polisher_user",
            src=self.src,
            tgt=self.tgt,
            glossary=prompts.render_glossary(glossary_terms or []),
            style=style or "(None)",
            n=n,
            numbered_target=prompts.numbered(targets),
        )
        items = self._ask_json(system, user, tier="strong", key="polished", default=None)
        if isinstance(items, list) and len(items) == n:
            return [str(x) for x in items]
        return list(targets)
