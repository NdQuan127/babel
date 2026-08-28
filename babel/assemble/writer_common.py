"""Common helpers for paths, titles, language codes, and segment merging across formats."""

from __future__ import annotations

import os
import re

from ..ingest.models import Chapter

_ILLEGAL_FN = re.compile(r'[\\/:*?"<>|\r\n\t]+')

_OUT_EXT = {
    "epub": ".epub",
    "txt": ".txt",
    "html": ".html",
    "markdown": ".md",
    "pdf": ".pdf",
}


def _sanitize_filename(name: str, fallback: str = "translated") -> str:
    """Remove cross-platform illegal filename characters and limit length."""
    name = _ILLEGAL_FN.sub(" ", name or "").strip().strip(".")
    name = re.sub(r"\s+", " ", name)
    return name[:120] or fallback


def _ensure_parent_dir(path: str) -> None:
    """Create the output directory while allowing a bare filename."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)


def _default_out(
    source_path: str,
    out_format: str,
    title: str | None = None,
    *,
    target_lang: str = "zh",
    bilingual: bool = False,
) -> str:
    """Return the default export path under the input file's ``output`` folder."""
    ext = _OUT_EXT.get(out_format, ".epub")
    output_dir = os.path.join(os.path.dirname(os.path.abspath(source_path)), "output")
    os.makedirs(output_dir, exist_ok=True)
    if title and title.strip():
        return os.path.join(output_dir, _sanitize_filename(title) + ext)
    base, _ = os.path.splitext(source_path)
    lang_tag = (target_lang or "zh").strip().replace("_", "-").lower()
    suffix = f".{lang_tag}-bi" if bilingual else f".{lang_tag}"
    return os.path.join(
        output_dir,
        f"{os.path.basename(base)}{suffix}{ext}",
    )


def bilingual_out_path(out_path: str) -> str:
    """Derive bilingual path by appending -bi to filename stem."""
    base, ext = os.path.splitext(out_path)
    return f"{base}-bi{ext}"


def _ch_title(c: dict) -> str:
    """Chapter display title: prefers translated title, falls back to original."""
    return (c.get("title_translated") or c.get("title") or "").strip()


def _export_book_title(
    title: str | None,
    target_lang: str | None,
    *,
    bilingual: bool,
) -> str:
    """Construct export book title appending Wenyi, target lang, and optional bilingual suffix."""
    base = (title or "").strip() or "translated"
    lang = (target_lang or "").strip().replace("_", "-").lower() or "zh"
    suffix = f"-wenyi-{lang}{'-bi' if bilingual else ''}"
    if base.endswith(suffix):
        return base
    return f"{base}{suffix}"


def _seg_text(seg) -> str:
    """Return non-empty translated text; falls back to source to prevent content loss."""
    return seg.target if (seg.target and seg.target.strip()) else seg.source


def _epub_lang(lang: str | None) -> str:
    """Return EPUB metadata language code."""
    normalized = (lang or "").strip().replace("_", "-").lower()
    if normalized in {"", "zh", "zh-cn", "zh-hans", "cn"}:
        return "zh-Hans"
    if normalized in {"vi", "vi-vn", "vie"}:
        return "vi"
    return lang or "zh-Hans"


def _merged_paragraphs(chapter: Chapter) -> list[tuple[str, str, str]]:
    """Merge intra-chapter segments into paragraphs, merging cont segments into previous."""
    paras: list[list[str]] = []
    srcs: list[list[str]] = []
    kinds: list[str] = []
    for s in chapter.segments:
        if not s.source.strip():
            continue
        if s.cont and paras:
            paras[-1].append(_seg_text(s))
            srcs[-1].append(s.source)
        else:
            paras.append([_seg_text(s)])
            srcs.append([s.source])
            kinds.append(s.kind)
    return [(k, "".join(p), "".join(sr)) for k, p, sr in zip(kinds, paras, srcs)]


def _bilingual_source(source: str, target: str) -> str:
    """Deduplicate bilingual source text."""
    from ..ingest.epub_reader import strip_ruby_markers

    source = strip_ruby_markers(source)
    return source if (source.strip() and source != target) else ""


def _ordered_pair(source: str, target: str, order: str) -> tuple[str, str]:
    """Order source/target pair according to layout preference."""
    return (source, target) if order == "source_first" else (target, source)


def _manifest_target_lang(manifest: dict) -> str:
    """Extract target language code from manifest, defaulting to zh."""
    raw = manifest.get("target_lang", "zh")
    return raw if isinstance(raw, str) else "zh"
