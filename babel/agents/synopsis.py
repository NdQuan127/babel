"""Book synopsis and chapter digest agent (fast tier).

Processes source text before translation to generate:
- Chapter digests stored in chapter.meta["source_digest"];
- Book synopsis: global summary synthesizing chapter digests and initial analysis.
"""

from __future__ import annotations

from . import prompts
from .base import Agent

# Character budget for combining digests in a single reduce step
_REDUCE_BUDGET = 12000


class Synopsizer(Agent):
    def digest_chapter(self, source_text: str) -> str:
        """Summarize single chapter source into concise digest; returns empty string on failure."""
        if not source_text.strip():
            return ""
        system = prompts.render("chapter_digest_system", src=self.src, tgt=self.tgt)
        user = prompts.render(
            "chapter_digest_user", src=self.src, tgt=self.tgt, source=source_text[:8000]
        )
        return self._ask_text(system, user, tier="fast", max_tokens=600)

    def book_synopsis(self, digests: list[str], analysis_brief: str) -> str:
        """Synthesize chapter digests and analysis brief into full-book synopsis via map-reduce."""
        items = [d.strip() for d in digests if d and d.strip()]
        if not items:
            return ""
        while True:
            groups = self._group(items, _REDUCE_BUDGET)
            if len(groups) == 1:
                return self._synth(groups[0], analysis_brief)
            items = [self._synth(g, analysis_brief) for g in groups]
            items = [s for s in items if s.strip()]
            if not items:
                return ""

    @staticmethod
    def _group(items: list[str], budget: int) -> list[list[str]]:
        """Greedily partition items into groups fitting character budget."""
        groups: list[list[str]] = []
        cur: list[str] = []
        size = 0
        for it in items:
            if cur and size + len(it) > budget:
                groups.append(cur)
                cur, size = [], 0
            cur.append(it)
            size += len(it) + 1
        if cur:
            groups.append(cur)
        return groups

    def _synth(self, digests: list[str], analysis_brief: str) -> str:
        """Synthesize a group of chapter digests and style analysis into higher-level synopsis."""
        numbered = "\n".join(f"[{i}] {d}" for i, d in enumerate(digests))
        system = prompts.render("book_synopsis_system", src=self.src, tgt=self.tgt)
        user = prompts.render(
            "book_synopsis_user",
            src=self.src,
            tgt=self.tgt,
            analysis=analysis_brief or "(None)",
            digests=numbered,
        )
        return self._ask_text(system, user, tier="fast", max_tokens=1200)
