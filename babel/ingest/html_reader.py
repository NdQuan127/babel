"""HTML document reader.

Reads single-file HTML, segments by heading hierarchy into Chapters,
and partitions block-level elements into Segments annotated with data-tn-id placeholders
for backfilling after translation.
"""

from __future__ import annotations

import os

from bs4 import BeautifulSoup, Tag
from bs4.element import Comment

from .epub_reader import annotate_epub_resource
from .models import Chapter, Document, Segment

# Block-level and heading tags
_BLOCK_TAGS = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote"}
_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}

_DEFAULT_CHAPTER_TAGS: frozenset[str] = frozenset(_HEADING_TAGS)


# ── Internal Helpers ─────────────────────────────────────


def _extract_chapter(
    html: str,
    chapter_index: int,
    *,
    chapter_title: str = "",
) -> tuple[str, list[Segment], str]:
    """Parse chapter HTML fragment, returning (title, segments, annotated_template_html)."""
    detected_title, segments, template = annotate_epub_resource(
        html,
        chapter_index,
        f"html-chapter-{chapter_index}.xhtml",
    )
    # ``resource_href`` only has meaning for EPUB's physical-resource rebuild.
    for segment in segments:
        segment.resource_href = None

    title = chapter_title.strip()
    if not title:
        title = detected_title

    return title, segments, template


# ── Public API ───────────────────────────────────────────


def read_html(
    path: str,
    source_lang: str,
    target_lang: str,
    *,
    chapter_tags: frozenset[str] | None = _DEFAULT_CHAPTER_TAGS,
    encoding: str = "utf-8",
) -> Document:
    """Parse single HTML file and return Document.

    Chapter segmentation rules:
    1. Each heading in body (default h1-h6) starts a chapter, contiguous headings merge into one;
    2. Content prior to first heading forms a preface chapter if it contains body blocks;
    3. If chapter_tags is None, the entire file is parsed as one chapter;
    4. Block elements (p / h1-h6 / li / blockquote) are parsed into Segments.
    """
    with open(path, "r", encoding=encoding, errors="replace") as f:
        soup = BeautifulSoup(f, "html.parser")

    book_title = os.path.splitext(os.path.basename(path))[0]
    head_html = soup.head.decode_contents() if soup.head else ""
    body = soup.body if soup.body else soup
    children: list = list(body.children)

    boundaries: list[int] = []
    if chapter_tags:
        for i, child in enumerate(children):
            if isinstance(child, Tag) and child.name in chapter_tags:
                prev_is_heading = False
                for j in range(i - 1, -1, -1):
                    prev = children[j]
                    if isinstance(prev, Tag):
                        prev_is_heading = prev.name in chapter_tags
                        break
                    if hasattr(prev, "strip") and prev.strip():
                        break
                if not prev_is_heading:
                    boundaries.append(i)

    if not boundaries:
        intervals: list[tuple[int, int]] = [(0, len(children))]
    else:
        intervals = []
        if boundaries[0] > 0:
            intervals.append((0, boundaries[0]))
        for bi, start in enumerate(boundaries):
            end = boundaries[bi + 1] if bi + 1 < len(boundaries) else len(children)
            intervals.append((start, end))

    chapters: list[Chapter] = []
    ci = 0
    for start, end in intervals:
        ch_children = children[start:end]
        fragment_html = "".join(
            f"<!--{c}-->" if isinstance(c, Comment) else str(c) for c in ch_children
        )

        chapter_title = ""
        first = ch_children[0] if ch_children else None
        if isinstance(first, Tag) and first.name in _HEADING_TAGS:
            titles = []
            for c in ch_children:
                if isinstance(c, Tag) and c.name in _HEADING_TAGS:
                    t = " ".join(c.get_text().split())
                    titles.append(t)
                elif isinstance(c, Tag):
                    break
                elif hasattr(c, "strip") and c.strip():
                    break
            chapter_title = " / ".join(titles)

        title, segments, template = _extract_chapter(
            fragment_html,
            ci,
            chapter_title=chapter_title,
        )

        template_soup = BeautifulSoup(template, "html.parser")
        has_visible_media = template_soup.find(
            ["img", "picture", "svg", "object", "video", "audio", "canvas", "iframe"]
        )
        if not any(s.source.strip() for s in segments) and has_visible_media is None:
            continue

        chapters.append(
            Chapter(
                index=ci,
                title=title,
                segments=segments,
                href=None,
                template=template,
            )
        )
        ci += 1

    return Document(
        title=book_title,
        source_lang=source_lang,
        target_lang=target_lang,
        fmt="html",
        source_path=os.path.abspath(path),
        chapters=chapters,
        meta={
            "chapter_tags": list(chapter_tags) if chapter_tags else None,
            "head_html": head_html,
        },
    )
