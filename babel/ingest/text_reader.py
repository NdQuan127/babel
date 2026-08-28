"""Plain text and Markdown document reader.

Chapter detection priority:
1. Markdown ATX heading lines (# / ##);
2. CJK / Japanese chapter markers (第〇章 / 第〇話 / 序章 / 終章 / プロローグ …);
3. Entire document as single chapter fallback.
"""

from __future__ import annotations

import os
import re

from .models import KIND_HEADING, KIND_TEXT, Chapter, Document, Segment

# Markdown headings
_MD_HEADING = re.compile(r"^(#{1,3})\s+(.*\S)\s*$")
# Japanese/CJK chapter marker regex
_JA_CHAPTER = re.compile(
    r"^\s*(?:"
    r"第[0-9０-９一二三四五六七八九十百千]+[章話节節回部巻]"
    r"|序章|終章|序幕|終幕|プロローグ|エピローグ|あとがき|まえがき"
    r")"
)
# English/Western chapter marker regex
_EN_CHAPTER = re.compile(
    r"^\s*(?:"
    r"(?:chapter|book|part|volume|vol\.)\s+(?:\d+|[ivxlcdm]+|[a-zA-Z]+)"
    r"|prologue|epilogue|interlude|afterword"
    r")\b",
    re.IGNORECASE,
)


def _is_chapter_heading(line: str) -> tuple[str, int] | None:
    """Return heading text and level; chapter markers treated as level 1."""
    m = _MD_HEADING.match(line)
    if m:
        return m.group(2).strip(), len(m.group(1))
    if _JA_CHAPTER.match(line) or _EN_CHAPTER.match(line):
        return line.strip(), 1
    return None


def _split_paragraphs(block: str) -> list[str]:
    """Split block by blank lines."""
    parts = re.split(r"\n\s*\n", block)
    return [p.strip("\n") for p in parts if p.strip()]


def read_text(path: str, source_lang: str, target_lang: str) -> Document:
    """Read UTF-8 text or Markdown file, recognizing chapter headings to build Document."""
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    lines = content.splitlines()
    book_title = os.path.splitext(os.path.basename(path))[0]

    chapters_raw: list[tuple[str | None, int, list[str]]] = []
    current_title: str | None = None
    current_level = 1
    current_body: list[str] = []
    for line in lines:
        heading_info = _is_chapter_heading(line)
        if heading_info is not None:
            if current_title is not None or current_body:
                chapters_raw.append((current_title, current_level, current_body))
            current_title, current_level = heading_info
            current_body = []
        else:
            current_body.append(line)
    if current_title is not None or current_body:
        chapters_raw.append((current_title, current_level, current_body))

    chapters: list[Chapter] = []
    for ci, (explicit_title, level, body_lines) in enumerate(chapters_raw):
        title = explicit_title or book_title
        segments: list[Segment] = []
        idx = 0
        # Title as heading segment
        if explicit_title:
            segments.append(Segment(index=idx, source=explicit_title, kind=KIND_HEADING))
            idx += 1
        body = "\n".join(body_lines)
        for para in _split_paragraphs(body):
            segments.append(Segment(index=idx, source=para, kind=KIND_TEXT))
            idx += 1
        chapters.append(
            Chapter(
                index=ci,
                title=title,
                segments=segments,
                meta={"heading_level": level},
            )
        )

    return Document(
        title=book_title,
        source_lang=source_lang,
        target_lang=target_lang,
        fmt="text",
        source_path=os.path.abspath(path),
        chapters=chapters,
    )
