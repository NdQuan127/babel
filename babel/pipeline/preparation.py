"""Preparation Service: state location, input parsing, language detection, initialization transactions,
style analysis, and whole-book understanding prescan.

Responsible for:
  * State directory location, input parsing, PDF conversion caching, source file hash verification, language detection;
  * Initialization transactions (begin_initialization → chapters/analysis/glossary/context →
    finally atomic write of initialized manifest → finish_initialization);
  * Style analysis, initial terminology, RollingContext, and whole-book understanding prescan (chapter digests + synopsis).
Sample selection belongs to preparation; language normalization is provided by peer language.py for reuse by
this service and Runtime.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import TYPE_CHECKING, Any

from ..glossary.store import GlossaryStore
from ..ingest.epub_reader import peek_epub_title
from ..ingest.segmenter import load_document
from .context import RollingContext
from .language import normalize_lang
from .runstore import RunStore, slugify

if TYPE_CHECKING:
    from .runtime import PipelineRuntime

ProgressFn = Callable[[int, int, str], None]


class PreparationService:
    """Domain service for the preparation stage: locate / parse / initialize / whole-book understanding."""

    def __init__(self, runtime: PipelineRuntime):
        self._runtime = runtime

    # ── Location and Resumption ───────────────────────────────────────────
    def locate_existing(
        self,
        input_path: str,
        *,
        progress: ProgressFn | None = None,
    ) -> RunStore:
        """Locate existing state corresponding to input file without initializing new translation tasks.

        PDF state directory is derived directly from filename, allowing check before calling MinerU;
        EPUB only reads OPF for book title without full ingest (full parse annotates every resource, which is
        unnecessary just for directory location and is re-annotated during export). Other formats parse book title
        locally to obtain the identical state directory.
        """
        ext = os.path.splitext(input_path)[1].lower()
        if ext == ".pdf":
            title = os.path.splitext(os.path.basename(input_path))[0]
        elif ext == ".epub":
            if progress:
                progress(0, 0, "Locating translation progress...")
            title = peek_epub_title(input_path)
        else:
            if progress:
                progress(0, 0, "Locating translation progress...")
            doc = load_document(
                input_path,
                self._runtime.config.source_lang,
                self._runtime.config.target_lang,
                split_segments=self._runtime.config.segment.max_chars_per_segment,
            )
            title = doc.title

        store = RunStore(
            os.path.join(self._runtime.config.state_dir, slugify(title)),
            create=False,
        )
        if not store.exists():
            raise ValueError("No translation progress found. Please run `translate` first.")
        self._runtime.ensure_store_source(store, input_path)
        self._runtime.bind_llm_events(store)
        self._runtime.attach_metrics_store(store)
        return store

    def prepare(
        self,
        input_path: str,
        *,
        progress: ProgressFn | None = None,
    ) -> RunStore:
        """Parse input and locate state directory; complete initialization within book lock on first run.

        PDF state directory is determined directly by filename, allowing resumption check on manifest
        to avoid redundant external conversion; HTML produced by first conversion is cached in the state directory.
        """
        if os.path.splitext(input_path)[1].lower() == ".pdf":
            # PDF title is fixed to file basename, determining state directory before initial parsing.
            pdf_title = os.path.splitext(os.path.basename(input_path))[0]
            run_dir = os.path.join(self._runtime.config.state_dir, slugify(pdf_title))
            store = RunStore(run_dir)
            self._runtime.bind_llm_events(store)
            self._runtime.attach_metrics_store(store)
            with store.lock():
                if store.exists():
                    self._runtime.ensure_store_source(store, input_path)
                    store.log_event(
                        "run_resumed",
                        input_path=input_path,
                        run_dir=store.run_dir,
                    )
                    return store
                if progress:
                    progress(0, 0, "Parsing document...")
                source_hash = self._runtime.initial_source_sha256(input_path)
                # Retain initialization mark on failure to preserve failed run accounting across retries.
                store.begin_initialization(source_hash)
                doc = load_document(
                    input_path,
                    self._runtime.config.source_lang,
                    self._runtime.config.target_lang,
                    split_segments=self._runtime.config.segment.max_chars_per_segment,
                    cache_dir=store.source_dir,
                    source_hash=source_hash,
                )
                if self._runtime.source_sha256(input_path) != source_hash:
                    raise ValueError("PDF changed during parsing; please ensure file is stable and retry.")
                return self._prepare_locked(
                    doc,
                    store,
                    input_path,
                    progress,
                    source_hash=source_hash,
                )

        if progress:
            progress(0, 0, "Parsing document...")
        source_hash = self._runtime.initial_source_sha256(input_path)
        # Split oversized paragraphs by sentence (max_chars_per_segment), marking continuations with cont
        doc = load_document(
            input_path,
            self._runtime.config.source_lang,
            self._runtime.config.target_lang,
            split_segments=self._runtime.config.segment.max_chars_per_segment,
        )
        if self._runtime.source_sha256(input_path) != source_hash:
            raise ValueError("Source file changed during parsing; please ensure file is stable and retry.")
        run_dir = os.path.join(self._runtime.config.state_dir, slugify(doc.title))
        store = RunStore(run_dir)
        self._runtime.bind_llm_events(store)
        self._runtime.attach_metrics_store(store)
        with store.lock():
            return self._prepare_locked(
                doc,
                store,
                input_path,
                progress,
                source_hash=source_hash,
            )

    def _prepare_locked(
        self,
        doc,
        store: RunStore,
        input_path: str,
        progress: ProgressFn | None,
        *,
        source_hash: str | None = None,
    ) -> RunStore:
        """Restore existing state; write new run in phases and atomically commit with manifest initialized flag."""
        if store.exists():
            self._runtime.ensure_store_source(store, input_path)
            store.log_event("run_resumed", input_path=input_path, run_dir=store.run_dir)
            return store  # Existing progress → resume directly, do not reset (language applied from manifest in run())

        initialization_hash = source_hash or self._runtime.source_sha256(input_path)
        store.begin_initialization(initialization_hash)

        # New run: on auto, use model to detect primary language; fail if explicitly unspecified.
        if self._runtime.config.source_lang in ("auto", "", None):
            if progress:
                progress(0, 0, "Detecting language...")
            detected = self.detect_language_ai(doc)
            if not detected:
                store.log_event("language_detection_failed", source_lang=doc.source_lang)
                raise RuntimeError(
                    "Failed to auto-detect source language: check model configuration, or specify an "
                    "ISO 639-1 code (e.g. ja/zh/en/ko/ru/fr/de/es) under language.source in config.yaml."
                )
            doc.source_lang = detected
            store.log_event("language_detected", source_lang=doc.source_lang)
        self._runtime.apply_language(doc.source_lang)

        manifest = store.stage_document(
            doc,
            source_hash=initialization_hash,
        )
        glossary = GlossaryStore(store.glossary_path)
        try:
            if progress:
                progress(0, 0, "Analyzing style and characters...")
            sample = self.sample_text(doc)
            analysis = self._runtime.analyzer.analyze(sample) if sample else {}
            if analysis:
                self._runtime.analyzer.seed_glossary(glossary, analysis)
            store.save_analysis(analysis)
            store.log_event("analysis_saved", has_analysis=bool(analysis))
            store.save_context(
                RollingContext(
                    max_recent_keep=max(
                        40,
                        self._runtime.config.pipeline.rolling_context_segments,
                    )
                ).to_dict()
            )

            # manifest is the initialization completion indicator; must be atomically committed last.
            manifest["initialized"] = True
            store.save_manifest(manifest)
            store.finish_initialization()
            store.log_event(
                "run_initialized",
                input_path=input_path,
                run_dir=store.run_dir,
                title=doc.title,
                fmt=doc.fmt,
                source_lang=doc.source_lang,
                target_lang=doc.target_lang,
                chapters=len(doc.chapters),
                config={
                    "review": self._runtime.config.pipeline.review,
                    "polish": self._runtime.config.pipeline.polish,
                    "backtranslate_sample": (self._runtime.config.pipeline.backtranslate_sample),
                    "book_understanding": self._runtime.config.pipeline.book_understanding,
                    "review_concurrency": self._runtime.config.pipeline.review_concurrency,
                    "review_output_retries": (self._runtime.config.pipeline.review_output_retries),
                },
            )
        finally:
            glossary.close()
        return store

    def activate(self, store: RunStore) -> dict[str, Any]:
        """Restore manifest language and synchronize to all agents; return manifest."""
        manifest = store.load_manifest()
        self._runtime.apply_manifest_languages(manifest)
        return manifest

    def detect_language_ai(self, doc) -> str:
        """Detect primary text language using LLM, returning ISO code (e.g. ja/en/ru). Returns empty on failure."""
        # labeled=False: pure source sample to prevent sampling labels from polluting language detection
        sample = self.sample_text(doc, labeled=False)[:1500]
        if not sample.strip():
            return ""
        system = (
            "You are a language identifier (语言识别器). Determine the primary natural language of the given text, "
            'and output ONLY JSON: {"language": "<ISO 639-1 two-letter code, e.g. ja/zh/en/ko/ru/fr/de/es>"}. '
            "If unable to determine, set language to an empty string."
        )
        try:
            data = self._runtime.client.complete_json(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": sample},
                ],
                tier="cheap",
                stage="language_detect",
            )
            code = (data.get("language") if isinstance(data, dict) else "") or ""
            return normalize_lang(str(code))
        except Exception:  # noqa: BLE001 - provider errors mean detection failed
            return ""

    @staticmethod
    def sample_text(doc, *, labeled: bool = True) -> str:
        """Sample text for style analysis. labeled=True samples beginning/middle/ending with section headers.
        labeled=False returns a single raw source chunk for language detection."""
        texts = ["\n".join(s.source for s in ch.text_segments) for ch in doc.chapters]
        texts = [t for t in texts if len(t) > 200]
        if not texts:  # Fallback: short chapters throughout book
            joined = "\n".join(s.source for ch in doc.chapters[:2] for s in ch.text_segments)
            return joined[:6000]
        if not labeled:
            return texts[0][:6000]
        picks = [
            (0, "Beginning Sample"),
            (len(texts) // 2, "Middle Sample"),
            (len(texts) - 1, "Ending Sample"),
        ]
        parts: list[str] = []
        seen: set[int] = set()
        for idx, tag in picks:
            if idx in seen:  # Deduplicate for short books (1-2 chapters)
                continue
            seen.add(idx)
            t = texts[idx]
            chunk = t[-2800:] if tag == "Ending Sample" else t[:2800]
            parts.append(f"【{tag}】\n{chunk}")
        return "\n\n".join(parts)

    # ── Whole-Book Understanding Prescan (Chapter Digests + Book Synopsis) ──
    def ensure_understanding(
        self,
        store: RunStore,
        progress: ProgressFn | None = None,
    ) -> str:
        """Prescan source before translation: save digests in chapter.meta, compile synopsis in analysis.

        Idempotent and resumable: skips existing digests/synopsis. Returns book synopsis.
        Returns empty string if book_understanding is disabled.
        """
        if not self._runtime.config.pipeline.book_understanding:
            store.log_event("book_understanding_skipped", reason="disabled")
            return ""
        manifest = store.load_manifest()
        chapters = manifest.get("chapters", [])

        # Chapter digests are mutually independent → execute concurrently (LLM in thread pool,
        # disk writes in main thread to avoid write races and retain incremental progress).
        loaded = {
            c.get("index", i): store.load_chapter(c.get("index", i)) for i, c in enumerate(chapters)
        }
        todo = [
            (ci, "\n".join(s.source for s in ch.text_segments))
            for ci, ch in loaded.items()
            if not ch.meta.get("source_digest")
        ]
        if todo:
            store.log_event(
                "book_understanding_chapter_digest_started",
                chapters=[ci for ci, _ in todo],
                workers=max(1, self._runtime.config.pipeline.prescan_concurrency),
            )
            workers = max(1, self._runtime.config.pipeline.prescan_concurrency)
            if progress:
                progress(0, len(todo), "Pre-scanning chapter digests")
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {
                    ex.submit(self._runtime.synopsizer.digest_chapter, src): ci for ci, src in todo
                }
                for n_done, fut in enumerate(as_completed(futs), 1):
                    ci = futs[fut]
                    loaded[ci].meta["source_digest"] = fut.result()
                    store.save_chapter(loaded[ci])
                    store.log_event(
                        "book_understanding_chapter_digest_saved",
                        chapter=ci,
                        digest=loaded[ci].meta["source_digest"],
                    )
                    if progress:
                        progress(n_done, len(todo), "Pre-scanning chapter digests")

        # Assemble in manifest order
        digests = [
            loaded[c.get("index", i)].meta.get("source_digest", "") or ""
            for i, c in enumerate(chapters)
        ]

        analysis = store.load_analysis() or {}
        synopsis = analysis.get("book_synopsis", "")
        if not synopsis and any(d.strip() for d in digests):
            if progress:
                progress(0, 0, "Generating book synopsis...")
            synopsis = self._runtime.synopsizer.book_synopsis(
                digests,
                self._runtime.analyzer.style_brief(analysis),
            )
            analysis["book_synopsis"] = synopsis
            store.save_analysis(analysis)
            store.log_event("book_synopsis_saved", synopsis=synopsis)
        return synopsis
