"""Translation Service: batch resumption, chapter/batch translation, polishing, rolling context,
terminology snapshots and extraction, backtranslation sampling, and title translation.

The service receives the generated whole-book synopsis and executes body translation while caller holds the book lock.
Maintains serial execution within and across chapters without adding parallelization. Exact per-batch sequence:

    Translate → Persist batch translation → Schedule annotation alignment → Update context → Log batch event
    → Extract terminology / checkpoint → Next batch waits previous alignment then applies placements

At chapter end, remaining punctuation normalization, chapter-level fallback terminology extraction, and backtranslation
checks are performed, using save_chapter_with_status to atomically publish body and done status. When translations exist
but glossary checkpoints are missing, only supplement terminology extraction without retranslating.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..glossary.extractor import TranslatedSegmentEvidence
from ..glossary.store import GlossaryStore
from ..ingest.epub_reader import strip_ruby_markers
from ..ingest.models import Segment
from ..ingest.segmenter import batch_segments
from ..postprocess.punct import normalize_segments
from .context import RollingContext
from .runstore import STATUS_DONE, RunStore

if TYPE_CHECKING:
    from .annotations import AnnotationService
    from .runtime import PipelineRuntime

ProgressFn = Callable[[int, int, str], None]


def _resume_batches(segments, max_chars: int) -> list[list]:
    """Split segments by character budget, then partition along done/pending boundaries.

    When user adjusts batch budget, new batches may mix translated and untranslated segments.
    Partitioning by completion status ensures only missing segments are retranslated.
    """
    batches: list[list] = []
    for raw_batch in batch_segments(segments, max_chars):
        current: list = []
        current_done: bool | None = None
        for segment in raw_batch:
            done = bool(segment.target and segment.target.strip())
            if current and done != current_done:
                batches.append(current)
                current = []
            current.append(segment)
            current_done = done
        if current:
            batches.append(current)
    return batches


@dataclass
class _BatchResult:
    targets: list[str]
    bt_samples: list[tuple[str, str]] = field(default_factory=list)


class TranslationService:
    """Domain service for body translation, terminology extraction, and title/TOC translation."""

    def __init__(self, runtime: PipelineRuntime, annotations: AnnotationService):
        self._runtime = runtime
        self._annotations = annotations

    def run(
        self,
        store: RunStore,
        *,
        book_synopsis: str,
        only_chapter: int | None = None,
        progress: ProgressFn | None = None,
    ) -> RunStore:
        """Restore language and context, translate chapters sequentially, and persist usage/progress.

        Language restoration, only_chapter validation, and synopsis generation are handled by Orchestrator;
        this method only executes body and title translation within the book lock.
        """
        manifest = store.load_manifest()
        glossary = GlossaryStore(store.glossary_path)
        context = RollingContext.from_dict(
            store.load_context() or {},
            min_recent_keep=max(40, self._runtime.config.pipeline.rolling_context_segments),
        )
        style = self._runtime.analyzer.style_brief(store.load_analysis() or {})

        if only_chapter is not None:
            targets = [only_chapter]
            progress_chapters = targets
        else:
            targets = store.pending_chapters()
            progress_chapters = [chapter["index"] for chapter in manifest.get("chapters", [])]

        total, done = self.progress_counts(store, progress_chapters)
        translation_history, source_corpus = self.load_translation_inputs(store)
        annotation_context_registry = store.load_annotation_contexts()
        store.log_event(
            "translate_run_started",
            only_chapter=only_chapter,
            chapters=targets,
            total_segments=total,
        )
        try:
            with self._runtime.metric_stage("translate"):
                for ci in targets:
                    done = self.translate_chapter(
                        ci,
                        store,
                        glossary,
                        context,
                        style,
                        book_synopsis,
                        translation_history=translation_history,
                        source_corpus=source_corpus,
                        annotation_context_registry=annotation_context_registry,
                        progress=progress,
                        done=done,
                        total=total,
                    )
                    store.save_context(context.to_dict())
                    self._runtime.flush_usage(store, scope="chapter")
                # Translate chapter titles and TOC entries after whole book finishes (book title stays source)
                if not store.pending_chapters():
                    self.translate_titles(store, glossary, progress=progress)
        finally:
            glossary.close()
            self._runtime.flush_usage(store, scope="translate")
        if progress and total:
            progress(total, total, "Translation complete")
        store.log_event("translate_run_finished", total_segments=total)
        return store

    @staticmethod
    def load_translation_inputs(
        store: RunStore,
    ) -> tuple[dict[tuple[int, int], TranslatedSegmentEvidence], str]:
        """Read chapters once, reconstruct historical translation index, and concatenate full source corpus."""
        history: dict[tuple[int, int], TranslatedSegmentEvidence] = {}
        source_parts: list[str] = []
        manifest = store.load_manifest()
        chapter_indices = sorted(
            chapter["index"]
            for chapter in manifest.get("chapters", [])
            if isinstance(chapter.get("index"), int)
        )
        for chapter_index in chapter_indices:
            chapter = store.load_chapter(chapter_index)
            for segment_index, segment in enumerate(chapter.text_segments):
                source_parts.append(segment.source)
                target = (segment.target or "").strip()
                if not target:
                    continue
                history[(chapter_index, segment_index)] = TranslatedSegmentEvidence(
                    chapter=chapter_index,
                    segment=segment_index,
                    source=segment.source,
                    target=target,
                )
        return history, "\n".join(source_parts)

    @staticmethod
    def update_translation_history(
        history: dict[tuple[int, int], TranslatedSegmentEvidence],
        chapter: int,
        start_index: int,
        segments,
    ) -> None:
        """Write a batch of latest translations into the in-memory positional index."""
        for offset, segment in enumerate(segments):
            target = (segment.target or "").strip()
            if not target:
                continue
            segment_index = start_index + offset
            history[(chapter, segment_index)] = TranslatedSegmentEvidence(
                chapter=chapter,
                segment=segment_index,
                source=segment.source,
                target=target,
            )

    def progress_counts(self, store: RunStore, chapter_indices: list[int]) -> tuple[int, int]:
        """Calculate progress by batch checkpoints across book; resumption starts from existing counts.

        Counted as done only when full batch translations are present.
        """
        total = 0
        done = 0
        for ci in chapter_indices:
            segments = store.load_chapter(ci).text_segments
            total += len(segments)
            for batch in _resume_batches(
                segments, self._runtime.config.segment.max_chars_per_batch
            ):
                if all(segment.target and segment.target.strip() for segment in batch):
                    done += len(batch)
        return total, done

    def _await_alignment(
        self,
        pending: tuple[list, Future] | None,
        ci: int,
        chapter,
        store: RunStore,
    ) -> None:
        """Apply one background alignment on the main thread, then persist placements."""
        if pending is None:
            return
        jobs, future = pending
        try:
            results = future.result()
        except Exception as error:  # noqa: BLE001
            store.log_event(
                "annotation_alignment_failed",
                chapter=ci,
                count=len(jobs),
                error=type(error).__name__,
                detail=str(error),
            )
            return
        self._annotations.commit_alignment_results(ci, jobs, results, store)
        store.save_chapter(chapter)

    def translate_chapter(
        self,
        ci: int,
        store: RunStore,
        glossary: GlossaryStore,
        context: RollingContext,
        style: str,
        book_synopsis: str = "",
        *,
        translation_history: dict[tuple[int, int], TranslatedSegmentEvidence],
        source_corpus: str,
        annotation_context_registry: dict[str, Any] | None,
        progress: ProgressFn | None = None,
        done: int = 0,
        total: int = 0,
    ) -> int:
        """Translate, polish, and extract terminology for a single chapter and persist."""
        chapter = store.load_chapter(ci)
        text_segs = chapter.text_segments
        if not text_segs:
            store.set_chapter_status(ci, STATUS_DONE)
            store.log_event("chapter_skipped", chapter=ci, reason="empty")
            return done
        chapter_digest = chapter.meta.get("source_digest", "")
        annotation_contexts = self._annotations.annotation_contexts_for_segments(
            text_segs,
            annotation_context_registry,
        )

        batches = _resume_batches(text_segs, self._runtime.config.segment.max_chars_per_batch)
        label = self.chapter_progress_label(chapter.title, ci)
        if progress:
            progress(done, total, label)
        glossary_checkpoints = store.completed_batch_glossary_keys(ci)
        # Read term snapshot at chapter start for prompt injection.
        # Lazily refreshed only when glossary changes and next batch needs translation.
        term_snapshot = self.chapter_term_snapshot(glossary, text_segs)
        term_snapshot_stale = False

        # Sequential translate/glossary; one outstanding alignment overlaps the next batch.
        bt_samples: list[tuple[str, str]] = []
        seg_base = 0
        pending_align: tuple[list, Future] | None = None
        with ThreadPoolExecutor(max_workers=1) as align_pool:
            try:
                for b in batches:
                    batch_start = seg_base
                    glossary_key = store.batch_glossary_key(batch_start, len(b))
                    already = all(s.target and s.target.strip() for s in b)
                    if not already:
                        if term_snapshot_stale:
                            term_snapshot = self.chapter_term_snapshot(glossary, text_segs)
                            term_snapshot_stale = False
                        ctx_text = context.render(
                            self._runtime.config.pipeline.rolling_context_segments
                        )
                        res = self.process_batch(
                            b,
                            term_snapshot,
                            ctx_text,
                            style,
                            book_synopsis,
                            chapter_digest,
                            annotation_contexts=annotation_contexts[
                                batch_start : batch_start + len(b)
                            ],
                        )
                        for s, t in zip(b, res.targets):
                            s.target = t
                        bt_samples.extend(res.bt_samples)
                        store.save_chapter(chapter)

                    self._await_alignment(pending_align, ci, chapter, store)
                    pending_align = None
                    dirty, jobs = self._annotations.collect_alignment_jobs(
                        ci, chapter, batch_start, len(b), store
                    )
                    if dirty:
                        store.save_chapter(chapter)
                    if jobs:
                        pending_align = (
                            jobs,
                            align_pool.submit(
                                self._runtime.annotation_aligner.align_units,
                                [unit for _segment, _metadata, unit in jobs],
                            ),
                        )

                    context.add_targets([s.target or "" for s in b])
                    self.sync_context_chapter_prefix(
                        context,
                        text_segs,
                        batch_start + len(b),
                    )
                    if already:
                        if glossary_key in glossary_checkpoints:
                            summary = {
                                "inserted": 0,
                                "conflict": 0,
                                "unchanged": 0,
                                "updated": 0,
                                "skipped": 1,
                            }
                        else:
                            summary = self.extract_batch_glossary(
                                glossary,
                                store,
                                ci,
                                batch_start,
                                b,
                                translation_history,
                                source_corpus,
                            )
                            glossary_checkpoints.add(glossary_key)
                            term_snapshot_stale = True
                        store.log_event(
                            "batch_skipped",
                            chapter=ci,
                            start_index=batch_start,
                            count=len(b),
                            reason="already_translated",
                            glossary_extraction=summary,
                            segments=[
                                {
                                    "index": seg_base + i,
                                    "source": s.source,
                                    "target": s.target,
                                }
                                for i, s in enumerate(b)
                            ],
                        )
                    else:
                        store.log_event(
                            "batch_translated",
                            chapter=ci,
                            start_index=batch_start,
                            count=len(b),
                            polished=self._runtime.config.pipeline.polish,
                            punctuation_normalized=self._runtime.punctuation_enabled(),
                            backtranslate_sample_count=len(res.bt_samples),
                            segments=[
                                {
                                    "index": batch_start + i,
                                    "source": s.source,
                                    "target": s.target,
                                }
                                for i, s in enumerate(b)
                            ],
                        )
                        done += len(b)
                        self.extract_batch_glossary(
                            glossary,
                            store,
                            ci,
                            batch_start,
                            b,
                            translation_history,
                            source_corpus,
                        )
                        self.update_translation_history(
                            translation_history, ci, batch_start, b
                        )
                        glossary_checkpoints.add(glossary_key)
                        term_snapshot_stale = True
                    seg_base += len(b)
                    if progress:
                        progress(done, total, label)
            finally:
                self._await_alignment(pending_align, ci, chapter, store)

        # Unannotated paragraphs are normalized at chapter end.
        if self._runtime.punctuation_enabled():
            translated = [segment.target or "" for segment in text_segs]
            normalized_targets = normalize_segments(
                translated,
                target_lang=self._runtime.config.target_lang,
                continuations=[segment.cont for segment in text_segs],
            )
            for segment, normalized in zip(text_segs, normalized_targets):
                segment.target = normalized
            # Sync normalized targets to rolling context tail for next chapter.
            retained = min(len(normalized_targets), len(context.recent_targets))
            if retained:
                context.recent_targets[-retained:] = normalized_targets[-retained:]
            self.update_translation_history(translation_history, ci, 0, text_segs)

        # Chapter-wide extract only if a batch never wrote its glossary checkpoint.
        start = 0
        missing_batch_glossary = False
        for batch in batches:
            if store.batch_glossary_key(start, len(batch)) not in glossary_checkpoints:
                missing_batch_glossary = True
                break
            start += len(batch)
        if missing_batch_glossary:
            src_text = "\n".join(s.source for s in text_segs)
            tgt_text = "\n".join(s.target or "" for s in text_segs)
            chapter_glossary_summary = self._runtime.extractor.extract_and_store(
                glossary,
                src_text,
                tgt_text,
                ci,
                history=translation_history.values(),
                before=(ci, len(text_segs)),
                source_corpus=source_corpus,
            )
        else:
            chapter_glossary_summary = {"skipped": 1}
        store.log_event(
            "chapter_glossary_extracted",
            chapter=ci,
            summary=chapter_glossary_summary,
        )

        # Backtranslation sampling check
        bt_issues: list[dict] = []
        if bt_samples:
            srcs = [a for a, _ in bt_samples]
            tgts = [b for _, b in bt_samples]
            for it in self._runtime.backtrans.check(srcs, tgts):
                it["chapter"] = ci
                bt_issues.append(it)
            store.log_event(
                "chapter_backtranslation_checked",
                chapter=ci,
                sample_count=len(bt_samples),
                issue_count=len(bt_issues),
                issues=bt_issues,
            )

        chapter.meta["backtranslation_issues"] = bt_issues
        store.save_chapter_with_status(chapter, STATUS_DONE)
        store.log_event(
            "chapter_done",
            chapter=ci,
            title=chapter.title,
            segment_count=len(text_segs),
            backtranslation_issue_count=len(bt_issues),
        )
        return done

    def chapter_term_snapshot(self, glossary: GlossaryStore, text_segs) -> list:
        """Return terminology snapshot for current chapter."""
        terms = glossary.all_terms()
        if self._runtime.config.pipeline.glossary_scope != "chapter":
            return terms
        src_text = "\n".join(s.source for s in text_segs)
        hit = {t.source for t in GlossaryStore.terms_in(terms, src_text)}
        return [t for t in terms if t.source in hit]

    @staticmethod
    def chapter_progress_label(title: str, index: int) -> str:
        """Progress label for chapter: prioritize book title over index."""
        title = (title or "").strip()
        return title or f"Chapter {index + 1}"

    def extract_batch_glossary(
        self,
        glossary: GlossaryStore,
        store: RunStore,
        chapter: int,
        start_index: int,
        batch,
        translation_history: dict[tuple[int, int], TranslatedSegmentEvidence],
        source_corpus: str,
    ) -> dict[str, int]:
        """Extract terminology immediately after batch completes."""
        src_text = "\n".join(s.source for s in batch)
        tgt_text = "\n".join(s.target or "" for s in batch)
        summary = self._runtime.extractor.extract_and_store(
            glossary,
            src_text,
            tgt_text,
            chapter,
            history=translation_history.values(),
            before=(chapter, start_index),
            source_corpus=source_corpus,
        )
        store.log_event(
            "batch_glossary_extracted",
            chapter=chapter,
            start_index=start_index,
            count=len(batch),
            summary=summary,
        )
        return summary

    @staticmethod
    def sync_context_chapter_prefix(
        context: RollingContext,
        segments: list[Segment],
        end: int,
    ) -> None:
        """Refresh trailing rolling context with completed chapter prefix."""
        prefix = segments[: max(0, min(end, len(segments)))]
        if not prefix or any(not (segment.target and segment.target.strip()) for segment in prefix):
            return
        targets = [segment.target or "" for segment in prefix]
        retained = min(len(targets), len(context.recent_targets))
        if retained:
            context.recent_targets[-retained:] = targets[-retained:]

    def translate_titles(
        self,
        store: RunStore,
        glossary: GlossaryStore,
        progress: ProgressFn | None = None,
    ) -> None:
        """Translate all logical chapter titles and NCX/NAV TOC entries and write back to manifest.

        TOC entries mapped to heading segments directly reuse the translated heading to keep TOC and body
        strictly consistent; other titles are translated in batches using the title translator.
        Book title remains in source language.
        """
        from ..agents import prompts

        m = store.load_manifest()
        chapters = m.get("chapters", [])

        # Flatten title into a single line to prevent embedded newlines from breaking numbered alignment
        def _flat(s: object) -> str:
            """Flatten title into single-line text without newlines or consecutive whitespace."""
            return " ".join(str(s or "").split())

        raw_meta = m.get("meta")
        meta = raw_meta if isinstance(raw_meta, dict) else {}
        raw_toc_entries = meta.get("toc_entries", [])
        toc_entry_items = raw_toc_entries if isinstance(raw_toc_entries, list) else []
        toc_entries = [
            entry
            for entry in toc_entry_items
            if isinstance(entry, dict) and _flat(entry.get("title", ""))
        ]

        # Long headings may have been split into head + cont; re-merge by anchor.
        anchor_targets: dict[str, tuple[str, str, str]] = {}
        loaded_chapters = {
            chapter.get("index"): store.load_chapter(chapter["index"])
            for chapter in chapters
            if isinstance(chapter.get("index"), int)
        }

        def flush_anchor(
            active_anchor: str | None,
            active_kind: str,
            complete: bool,
            source_parts: list[str],
            parts: list[str],
        ) -> None:
            """Merge an anchor's continuation translations into index."""
            if active_anchor and active_kind == "heading" and complete and parts:
                anchor_targets[active_anchor] = (
                    active_kind,
                    "".join(source_parts),
                    "".join(parts),
                )

        for chapter in loaded_chapters.values():
            active_anchor: str | None = None
            active_kind = ""
            parts: list[str] = []
            source_parts: list[str] = []
            complete = True

            for segment in chapter.text_segments:
                if segment.anchor:
                    flush_anchor(
                        active_anchor,
                        active_kind,
                        complete,
                        source_parts,
                        parts,
                    )
                    active_anchor = segment.anchor
                    active_kind = segment.kind
                    parts = [segment.target] if segment.target else []
                    source_parts = [segment.source]
                    complete = bool(segment.target and segment.target.strip())
                elif segment.cont and active_anchor:
                    source_parts.append(segment.source)
                    if segment.target and segment.target.strip():
                        parts.append(segment.target)
                    else:
                        complete = False
                else:
                    flush_anchor(
                        active_anchor,
                        active_kind,
                        complete,
                        source_parts,
                        parts,
                    )
                    active_anchor = None
                    active_kind = ""
                    parts = []
                    source_parts = []
                    complete = True
            flush_anchor(
                active_anchor,
                active_kind,
                complete,
                source_parts,
                parts,
            )

        changed = False
        for entry in toc_entries:
            if entry.get("title_translated"):
                continue
            anchor = entry.get("segment_anchor")
            linked = anchor_targets.get(anchor) if isinstance(anchor, str) else None
            can_reuse = bool(linked and _flat(linked[1]) == _flat(entry.get("title")))
            target = linked[2] if linked and can_reuse else ""
            if target.strip():
                entry["title_translated"] = target.strip()
                changed = True

        entry_by_id = {
            entry.get("entry_id"): entry
            for entry in toc_entries
            if isinstance(entry.get("entry_id"), str)
        }

        def sync_chapter_titles() -> None:
            """Synchronize logical Chapter to reuse title from its starting TOC entry."""
            nonlocal changed
            for manifest_chapter in chapters:
                if manifest_chapter.get("title_translated"):
                    continue
                entry = entry_by_id.get(manifest_chapter.get("toc_entry_id"))
                translated = entry.get("title_translated") if isinstance(entry, dict) else None
                if isinstance(translated, str) and translated.strip():
                    manifest_chapter["title_translated"] = translated.strip()
                    changed = True

        sync_chapter_titles()

        # Fallback chapters without toc_entry_id: if title matches first heading, reuse target.
        for manifest_chapter in chapters:
            if manifest_chapter.get("title_translated"):
                continue
            chapter = loaded_chapters.get(manifest_chapter.get("index"))
            if chapter is None:
                continue
            first_heading = next(
                (segment for segment in chapter.text_segments if segment.kind == "heading"),
                None,
            )
            if (
                first_heading is not None
                and first_heading.anchor
                and _flat(first_heading.source) == _flat(manifest_chapter.get("title"))
            ):
                target = anchor_targets.get(first_heading.anchor, ("", "", ""))[2]
                if target.strip():
                    manifest_chapter["title_translated"] = target.strip()
                    changed = True

        pending: list[dict[str, object]] = []
        for entry in toc_entries:
            if not entry.get("title_translated"):
                pending.append({"record": entry, "source": _flat(entry.get("title"))})
        for chapter in chapters:
            if (
                _flat(chapter.get("title"))
                and not chapter.get("title_translated")
                and not chapter.get("toc_entry_id")
            ):
                pending.append({"record": chapter, "source": _flat(chapter.get("title"))})

        if changed:
            store.save_manifest(m)
        if not pending:
            store.log_event("titles_skipped", reason="already_translated_or_reused")
            return
        if progress:
            progress(0, len(pending), "Translating chapter titles...")

        # Batch titles with count and character limits to prevent JSON truncation
        batches: list[list[dict[str, object]]] = []
        current: list[dict[str, object]] = []
        current_chars = 0
        for item in pending:
            source = str(item["source"])
            if current and (len(current) >= 40 or current_chars + len(source) > 4000):
                batches.append(current)
                current = []
                current_chars = 0
            current.append(item)
            current_chars += len(source)
        if current:
            batches.append(current)

        completed = 0
        glossary_text = prompts.render_glossary(glossary.all_terms())
        for batch_index, batch in enumerate(batches):
            titles = [str(item["source"]) for item in batch]
            system = prompts.render(
                "title_translator_system",
                src=self._runtime.config.source_lang,
                tgt=self._runtime.config.target_lang,
                n=len(titles),
            )
            user = prompts.render(
                "title_translator_user",
                src=self._runtime.config.source_lang,
                tgt=self._runtime.config.target_lang,
                glossary=glossary_text,
                n=len(titles),
                numbered_titles=prompts.numbered(titles),
            )
            try:
                data = self._runtime.client.complete_json(
                    [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    tier="strong",
                    stage="title_translate",
                )
            except Exception as error:
                store.log_event(
                    "titles_translation_failed",
                    batch=batch_index,
                    count=len(titles),
                    error=repr(error),
                )
                raise
            out = data.get("titles") if isinstance(data, dict) else data
            if not isinstance(out, list) or len(out) != len(titles):
                store.log_event(
                    "titles_translation_rejected",
                    batch=batch_index,
                    reason="count_mismatch",
                    expected=len(titles),
                    actual=len(out) if isinstance(out, list) else None,
                )
                raise RuntimeError(
                    "Chapter/TOC title translation returned an invalid number of items: "
                    f"expected {len(titles)}, got "
                    f"{len(out) if isinstance(out, list) else 'non-list'}"
                )
            translated = [str(title).strip() for title in out]
            for item, target in zip(batch, translated):
                record = item["record"]
                if isinstance(record, dict):
                    record["title_translated"] = target or item["source"]
            sync_chapter_titles()
            store.save_manifest(m)
            store.log_event(
                "titles_translated",
                batch=batch_index,
                titles=[
                    {"source": source, "target": target}
                    for source, target in zip(titles, translated)
                ],
            )
            completed += len(batch)
            if progress:
                progress(completed, len(pending), "Translating chapter titles")

    def process_batch(
        self,
        batch,
        terms,
        ctx_text: str,
        style: str,
        book_synopsis: str = "",
        chapter_digest: str = "",
        annotation_contexts: list[list[dict[str, str]]] | None = None,
    ) -> _BatchResult:
        """Process single batch: whole-batch translation → optional polishing.

        Each segment is translated in its local context without cross-position reuse.
        Synopsis and digest are injected as stable prefixes.
        Punctuation normalization runs at chapter end to maintain cross-segment quote state.
        LLM review is run in the independent Review stage after whole-book translation.
        """
        sources = [s.source for s in batch]
        targets = self._runtime.translator.translate_batch(
            sources,
            glossary_terms=terms,
            style=style,
            context=ctx_text,
            book_synopsis=book_synopsis,
            chapter_digest=chapter_digest,
            annotation_contexts=annotation_contexts,
        )
        # Strip ruby markers if model copied them into translation
        targets = [strip_ruby_markers(target) for target in targets]

        if self._runtime.config.pipeline.polish:
            polished = self._runtime.polisher.polish(targets, glossary_terms=terms, style=style)
            if len(polished) == len(targets):
                targets = polished

        bt_samples: list[tuple[str, str]] = []
        rate = self._runtime.config.pipeline.backtranslate_sample
        if rate > 0:
            for s, t in zip(sources, targets):
                if random.random() < rate:
                    bt_samples.append((s, t or ""))

        return _BatchResult(targets=targets, bt_samples=bt_samples)
