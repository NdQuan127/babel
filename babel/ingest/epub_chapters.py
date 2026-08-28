"""EPUB logical chapter segmentation strategy."""

from __future__ import annotations

from typing import Any, Protocol


class ChapterSplitStrategy(Protocol):
    """Protocol for logical chapter boundary selection."""

    name: str

    def select(self, toc_entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Select chapter boundary entries from located TOC nodes."""
        ...


class TopLevelTocStrategy:
    """Strategy selecting depth == 0 TOC nodes as chapter boundaries."""

    name = "top-level-toc"

    def select(self, toc_entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Select top-level, internal, segment-anchored nodes, deduplicating boundaries."""
        by_position: dict[int, dict[str, Any]] = {}
        for entry in toc_entries:
            position = entry.get("boundary_position")
            if (
                entry.get("depth") != 0
                or entry.get("external")
                or not isinstance(position, int)
                or position < 0
            ):
                continue
            previous = by_position.get(position)
            if previous is None:
                by_position[position] = entry
                continue
            previous_is_anchored = bool(previous.get("segment_anchor"))
            current_is_anchored = bool(entry.get("segment_anchor"))
            if current_is_anchored and not previous_is_anchored:
                by_position[position] = entry
            elif not current_is_anchored and not previous_is_anchored:
                by_position[position] = entry
        return list(by_position.values())


_STRATEGIES: dict[str, ChapterSplitStrategy] = {
    TopLevelTocStrategy.name: TopLevelTocStrategy(),
}


def get_chapter_split_strategy(
    name: str = TopLevelTocStrategy.name,
) -> ChapterSplitStrategy:
    """Retrieve chapter split strategy by name."""
    try:
        return _STRATEGIES[name]
    except KeyError as error:
        raise ValueError(f"Unknown EPUB chapter split strategy: {name}") from error
