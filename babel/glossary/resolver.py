"""Manual term conflict resolution helpers (used by CLI)."""

from __future__ import annotations

from .store import GlossaryStore


def resolve(store: GlossaryStore, source: str, target: str) -> bool:
    """Resolve final translation for source term and clear open conflicts."""
    if not store.resolve_term(source, target):
        return False
    store.mark_conflicts_resolved(source)
    return True
