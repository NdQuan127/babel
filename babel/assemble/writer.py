"""Assembly entry point: exports translated document into target formats."""

from __future__ import annotations

from ..pipeline.runstore import RunStore
from .about import append_about_page
from .epub_writer import (
    _assemble_epub,
    _build_epub_from_chapters,
    _build_epub_from_html_templates,
    _inject_bilingual_style,
    _rewrite_html_document,
    _rewrite_toc,
)
from .html_renderer import _render_chapter_html, _render_segments_html
from .html_writer import _assemble_html
from .pdf_writer import _assemble_pdf, _normalize_html_for_fpdf
from .text_writer import _assemble_markdown, _assemble_text
from .writer_common import (
    _OUT_EXT,
    _default_out,
    _ensure_parent_dir,
    _epub_lang,
    bilingual_out_path,
)

__all__ = [
    "assemble",
    "bilingual_out_path",
    "_default_out",
    "_inject_bilingual_style",
    "_normalize_html_for_fpdf",
    "_render_chapter_html",
    "_render_segments_html",
    "_rewrite_html_document",
    "_rewrite_toc",
]


def assemble(
    store: RunStore,
    source_path: str,
    out_path: str | None = None,
    out_format: str = "epub",
    *,
    bilingual: bool = False,
    order: str = "target_first",
    preserve_source_style: bool = False,
    about_page: bool = True,
    pdf_engine: str = "weasyprint",
) -> str:
    """Generate output translation file in specified format."""
    if out_format not in _OUT_EXT:
        supported = " / ".join(_OUT_EXT)
        raise ValueError(f"Unsupported output format: {out_format} (supported: {supported})")

    m = store.load_manifest()
    tgt = m.get("target_lang") or "zh"
    if out_format == "txt":
        out_path = out_path or _default_out(source_path, "txt", "", target_lang=tgt, bilingual=bilingual)
        _ensure_parent_dir(out_path)
        return _assemble_text(store, out_path, bilingual=bilingual, order=order)
    if out_format == "html":
        out_path = out_path or _default_out(source_path, "html", "", target_lang=tgt, bilingual=bilingual)
        _ensure_parent_dir(out_path)
        return _assemble_html(
            store,
            source_path,
            out_path,
            bilingual=bilingual,
            order=order,
            preserve_source_style=preserve_source_style,
        )
    if out_format == "markdown":
        out_path = out_path or _default_out(
            source_path, "markdown", "", target_lang=tgt, bilingual=bilingual
        )
        _ensure_parent_dir(out_path)
        return _assemble_markdown(store, out_path, bilingual=bilingual, order=order)
    if out_format == "pdf":
        out_path = out_path or _default_out(source_path, "pdf", "", target_lang=tgt, bilingual=bilingual)
        _ensure_parent_dir(out_path)
        return _assemble_pdf(
            store,
            source_path,
            out_path,
            engine=pdf_engine,
            bilingual=bilingual,
            order=order,
            preserve_source_style=preserve_source_style,
        )
    out_path = out_path or _default_out(source_path, "epub", "", target_lang=tgt, bilingual=bilingual)
    _ensure_parent_dir(out_path)
    if m["fmt"] == "epub":
        result = _assemble_epub(
            store,
            source_path,
            out_path,
            bilingual=bilingual,
            order=order,
            preserve_source_style=preserve_source_style,
        )
    elif m["fmt"] in {"html", "pdf"}:
        result = _build_epub_from_html_templates(
            store,
            source_path,
            out_path,
            bilingual=bilingual,
            order=order,
            preserve_source_style=preserve_source_style,
        )
    else:
        result = _build_epub_from_chapters(
            store,
            source_path,
            out_path,
            bilingual=bilingual,
            order=order,
            preserve_source_style=preserve_source_style,
        )
    if about_page:
        append_about_page(result, _epub_lang(m.get("target_lang", "zh")))
    return result
