"""PDF document reader: PDF → MinerU API → HTML → read_html → Document."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
from pathlib import Path

from .errors import MinerUError
from .html_reader import read_html
from .models import Document


def _source_sha256(path: str) -> str:
    """Stream-compute PDF SHA-256 digest for cache binding."""
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def pdf_cache_html_path(cache_dir: str, source_hash: str) -> str:
    """Return MinerU HTML cache path partitioned by source file hash."""
    if not re.fullmatch(r"[0-9a-f]{64}", source_hash):
        raise ValueError("Invalid source SHA-256 format")
    return os.path.join(cache_dir, source_hash, "converted.html")


def _check_deps() -> None:
    """Check optional dependencies required for PDF conversion."""
    missing = []
    for mod, pkg in [("httpx", "httpx"), ("pypdf", "pypdf")]:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        raise ImportError(
            f"PDF conversion requires extra dependencies, please run:\n"
            f"  uv pip install {' '.join(missing)}\n"
        )


def read_pdf(
    path: str,
    source_lang: str,
    target_lang: str,
    *,
    cache_dir: str,
    source_hash: str | None = None,
    api_token: str | None = None,
) -> Document:
    """Convert PDF to HTML and parse into Document."""
    digest = source_hash or _source_sha256(path)
    html_path = pdf_cache_html_path(cache_dir, digest)
    os.makedirs(os.path.dirname(html_path), exist_ok=True)

    converted = False
    if not os.path.isfile(html_path):
        _check_deps()
        from .pdf_to_html import convert_pdf_to_html

        temporary_html_path = f"{html_path}.tmp"
        try:
            os.remove(temporary_html_path)
        except FileNotFoundError:
            pass
        try:
            convert_pdf_to_html(path, temporary_html_path, api_token=api_token)
            os.replace(temporary_html_path, html_path)
            converted = True
        except MinerUError:
            shutil.rmtree(os.path.dirname(html_path), ignore_errors=True)
            raise
        except Exception as error:
            shutil.rmtree(os.path.dirname(html_path), ignore_errors=True)
            raise MinerUError(f"PDF conversion failed: {error}") from error

    doc = read_html(html_path, source_lang, target_lang)
    if _source_sha256(path) != digest:
        if converted:
            shutil.rmtree(os.path.dirname(html_path), ignore_errors=True)
        raise ValueError("PDF changed during conversion or parsing; cache discarded, please retry.")

    doc.title = Path(path).stem
    doc.fmt = "pdf"
    doc.source_path = os.path.abspath(path)

    return doc
