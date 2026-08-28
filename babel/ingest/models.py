"""Core data structures: Document → Chapter → Segment.

Segment is the atomic alignable/backfillable translation unit (typically a paragraph or heading).
During translation, multiple Segments form a batch sent to the model, which must return an equal-length
array of targets to verify alignment and guard against omissions.

Uses pydantic v2 BaseModel for validation and serialization; retains to_dict()/from_dict() helpers.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

# Segment types
KIND_TEXT = "text"
KIND_HEADING = "heading"


class Segment(BaseModel):
    """An atomic translatable unit."""

    index: int  # Chapter-relative index (0-based)
    source: str  # Source text
    kind: str = KIND_TEXT  # text | heading
    target: str | None = None  # Translated text
    anchor: str | None = None  # Backfill anchor id
    resource_href: str | None = None  # EPUB: physical XHTML path containing the segment
    cont: bool = False  # Continuation segment from split long paragraph (merged on backfill)
    meta: dict[str, Any] = Field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize segment to dict."""
        return self.model_dump()

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Segment:
        """Validate dict and construct Segment."""
        return cls.model_validate(d)


class Chapter(BaseModel):
    """A chapter: ordered list of Segments + structural info needed for backfilling."""

    index: int  # Book-wide chapter index (0-based)
    title: str = ""
    segments: list[Segment] = Field(default_factory=list)
    href: str | None = None  # EPUB: logical chapter starting resource path
    template: str | None = None  # HTML / legacy EPUB: backfill template with placeholders
    meta: dict[str, Any] = Field(default_factory=dict)

    @property
    def text_segments(self) -> list[Segment]:
        """Non-empty segments to be sent for translation."""
        return [s for s in self.segments if s.source.strip()]

    def to_dict(self) -> dict[str, Any]:
        """Serialize chapter and its segments to dict."""
        return self.model_dump()

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Chapter:
        """Validate dict and construct Chapter."""
        return cls.model_validate(d)


class Document(BaseModel):
    """A complete book document."""

    title: str = ""
    source_lang: str
    target_lang: str
    fmt: str  # epub | text
    source_path: str = ""
    chapters: list[Chapter] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize document and chapters to dict."""
        return self.model_dump()

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Document:
        """Validate dict and construct Document."""
        return cls.model_validate(d)
