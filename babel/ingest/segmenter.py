"""Document loading dispatch and translation batch segmentation.

- load_document: Dispatch by extension to EPUB / FB2 / TXT / Markdown / HTML / PDF readers;
  optionally split long segments by sentence.
- batch_segments: Pack chapter segments into batches according to character budget (approx. tokens).
- split_long_segments: Split individual segments exceeding max_chars into multiple segments (cont=True).
"""

from __future__ import annotations

import os
import re
from copy import deepcopy

from .epub_reader import read_epub
from .fb2_reader import read_fb2
from .html_reader import read_html
from .models import KIND_TEXT, Chapter, Document, Segment
from .pdf_reader import read_pdf
from .text_reader import read_text

# Common end-of-sentence punctuation for splitting long segments
_SENT_SPLIT = re.compile(r"(?<=[。．.!！？!?…\n])")


def _split_oversized_sentence(text: str, max_chars: int) -> list[str]:
    """Fallback splitting for oversized sentences without breaking words when possible."""
    chunks: list[str] = []
    rest = text
    while len(rest) > max_chars:
        cut = rest.rfind(" ", 0, max_chars + 1)
        if cut <= 0:
            cut = rest.rfind("\t", 0, max_chars + 1)
        if cut <= 0:
            cut = rest.rfind("\n", 0, max_chars + 1)
        if cut <= 0:
            cut = max_chars
        chunks.append(rest[:cut])
        rest = rest[cut:]
    if rest:
        chunks.append(rest)
    return chunks


def _split_text(text: str, max_chars: int) -> list[str]:
    """Greedily pack text by sentence punctuation; fallback split if single sentence exceeds limit."""
    chunks: list[str] = []
    cur = ""
    for p in _SENT_SPLIT.split(text):
        if not p:
            continue
        if len(p) > max_chars:
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.extend(_split_oversized_sentence(p, max_chars))
            continue
        if cur and len(cur) + len(p) > max_chars:
            chunks.append(cur)
            cur = ""
        cur += p
    if cur:
        chunks.append(cur)
    return chunks or [text]


def split_long_segments(chapters: list[Chapter], max_chars: int) -> None:
    """In-place split segments exceeding max_chars; continuation segments set cont=True and anchor=None."""
    if not max_chars or max_chars <= 0:
        return
    for ch in chapters:
        new_segs: list[Segment] = []
        idx = 0
        for s in ch.segments:
            if len(s.source) <= max_chars:
                s.index = idx
                new_segs.append(s)
                idx += 1
                continue
            for k, piece in enumerate(_split_text(s.source, max_chars)):
                if k == 0:
                    new_segs.append(
                        Segment(
                            index=idx,
                            source=piece,
                            kind=s.kind,
                            anchor=s.anchor,
                            resource_href=s.resource_href,
                            cont=False,
                            meta=deepcopy(s.meta),
                        )
                    )
                else:  # Continuation segment
                    new_segs.append(
                        Segment(
                            index=idx,
                            source=piece,
                            kind=KIND_TEXT,
                            anchor=None,
                            resource_href=s.resource_href,
                            cont=True,
                        )
                    )
                idx += 1
        ch.segments = new_segs


def load_document(
    path: str,
    source_lang: str,
    target_lang: str,
    split_segments: int = 0,
    *,
    cache_dir: str | None = None,
    source_hash: str | None = None,
) -> Document:
    """Load document by file extension, splitting segments exceeding limit."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".epub":
        doc = read_epub(path, source_lang, target_lang)
    elif ext in (".md", ".markdown", ".txt", ".text"):
        doc = read_text(path, source_lang, target_lang)
    elif ext == ".fb2":
        doc = read_fb2(path, source_lang, target_lang)
    elif ext in (".html", ".htm", ".xhtml"):
        doc = read_html(path, source_lang, target_lang)
    elif ext == ".pdf":
        if cache_dir is None:
            raise ValueError("PDF reading requires cache directory")
        doc = read_pdf(
            path,
            source_lang,
            target_lang,
            cache_dir=cache_dir,
            source_hash=source_hash,
        )
    else:
        raise ValueError(
            f"Unsupported format: {ext} (supported: .epub, .txt, .md, .fb2, .html, .xhtml, .pdf)"
        )

    if split_segments and split_segments > 0:
        split_long_segments(doc.chapters, split_segments)
    return doc


def batch_segments(segments: list[Segment], max_chars: int) -> list[list[Segment]]:
    """Partition segment list into batches according to character budget."""
    batches: list[list[Segment]] = []
    cur: list[Segment] = []
    cur_len = 0
    for s in segments:
        slen = len(s.source)
        if cur and cur_len + slen > max_chars:
            batches.append(cur)
            cur, cur_len = [], 0
        cur.append(s)
        cur_len += slen
    if cur:
        batches.append(cur)
    return batches


def chapter_batches(chapter: Chapter, max_chars: int) -> list[list[Segment]]:
    """Partition chapter's translatable segments into batches."""
    return batch_segments(chapter.text_segments, max_chars)
