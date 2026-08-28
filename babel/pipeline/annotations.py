"""Annotation Service: EPUB annotation context mapping, continuation reassembly, batched alignment, and fallback degradation.

Responsible for:
  * Mapping annotation contexts to slices (offset allocation for point/range after splitting oversized paragraphs);
  * Logical paragraph reassembly: merge full source/target only after the last continuation (cont) slice is translated;
  * Annotation alignment, placement caching (target_digest idempotency), punctuation finalization, and fallback degradation.
A translation batch is aligned in one align_units() call; errors are logged without raising.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..agents.annotation_aligner import AnnotationUnit, target_digest
from ..ingest.models import Chapter, Segment
from ..postprocess.punct import normalize_segments
from .runstore import RunStore

if TYPE_CHECKING:
    from .runtime import PipelineRuntime


class AnnotationService:
    """Domain service for annotation alignment and continuation reassembly."""

    def __init__(self, runtime: PipelineRuntime):
        self._runtime = runtime

    @staticmethod
    def completed_logical_starts_in_range(
        segments: list[Segment],
        start: int,
        count: int,
    ) -> list[int]:
        """Return logical start indices of paragraphs whose final slice falls within current range.

        Oversized original paragraphs may be split into a head slice and multiple cont slices,
        and batch boundaries may start midway. Tracing back to the head slice allows merging full
        source/target once the final slice is translated.
        """
        if count <= 0 or not segments:
            return []
        lower = max(0, start)
        upper = min(len(segments), lower + count)
        starts: list[int] = []
        position = lower
        while position < upper:
            logical_start = position
            while logical_start > 0 and segments[logical_start].cont:
                logical_start -= 1
            logical_end = logical_start
            while logical_end + 1 < len(segments) and segments[logical_end + 1].cont:
                logical_end += 1
            if lower <= logical_end < upper:
                starts.append(logical_start)
            position = max(position + 1, logical_end + 1)
        return starts

    @staticmethod
    def annotation_contexts_for_segments(
        segments: list[Segment],
        registry: dict[str, Any] | None,
    ) -> list[list[dict[str, str]]]:
        """Distribute book-level annotation contexts to corresponding translation slices by source offset."""
        assigned: list[list[dict[str, str]]] = [[] for _ in segments]
        if not isinstance(registry, dict):
            return assigned
        raw_contexts = registry.get("contexts")
        if not isinstance(raw_contexts, dict):
            return assigned

        position = 0
        while position < len(segments):
            logical_start = position
            logical_end = logical_start + 1
            while logical_end < len(segments) and segments[logical_end].cont:
                logical_end += 1
            logical_segments = segments[logical_start:logical_end]

            boundaries: list[tuple[int, int]] = []
            cursor = 0
            for segment in logical_segments:
                end = cursor + len(segment.source)
                boundaries.append((cursor, end))
                cursor = end

            metadata = logical_segments[0].meta.get("epub_annotations")
            raw_items = metadata.get("items") if isinstance(metadata, dict) else None
            items = raw_items if isinstance(raw_items, list) else []
            source_length = metadata.get("source_length") if isinstance(metadata, dict) else None
            if items and (
                not isinstance(source_length, int)
                or isinstance(source_length, bool)
                or source_length != cursor
            ):
                position = logical_end
                continue
            seen_by_piece: list[set[str]] = [set() for _ in logical_segments]

            for raw_item in items:
                if not isinstance(raw_item, dict) or raw_item.get("relation") != "noteref":
                    continue
                target_key = raw_item.get("target_key")
                if not isinstance(target_key, str) or not target_key:
                    continue
                record = raw_contexts.get(target_key)
                if not isinstance(record, dict):
                    continue
                raw_blocks = record.get("source_blocks")
                blocks = (
                    [block for block in raw_blocks if isinstance(block, str) and block.strip()]
                    if isinstance(raw_blocks, list)
                    else []
                )
                if not blocks:
                    continue
                note = {
                    "target_key": target_key,
                    "source": "\n\n".join(blocks),
                }

                start = raw_item.get("source_start")
                end = raw_item.get("source_end")
                if (
                    not isinstance(start, int)
                    or isinstance(start, bool)
                    or not isinstance(end, int)
                    or isinstance(end, bool)
                    or not 0 <= start <= end <= cursor
                ):
                    continue

                piece_indices: list[int]
                if raw_item.get("mode") == "range" and start < end:
                    piece_indices = [
                        index
                        for index, (piece_start, piece_end) in enumerate(boundaries)
                        if start < piece_end and end > piece_start
                    ]
                else:
                    # Boundary point goes to preceding piece; position 0 to head slice.
                    piece_index = 0
                    if start > 0:
                        piece_index = next(
                            (
                                index
                                for index, (_piece_start, piece_end) in enumerate(boundaries)
                                if start <= piece_end
                            ),
                            len(boundaries) - 1,
                        )
                    piece_indices = [piece_index]

                for piece_index in piece_indices:
                    if target_key in seen_by_piece[piece_index]:
                        continue
                    seen_by_piece[piece_index].add(target_key)
                    assigned[logical_start + piece_index].append(note)

            position = logical_end
        return assigned

    def _alignment_job(
        self,
        ci: int,
        chapter: Chapter,
        start_position: int,
        store: RunStore,
    ) -> tuple[bool, tuple[Segment, dict[str, Any], AnnotationUnit] | None]:
        """Build one aligner job, or skip. First flag is True when targets were mutated."""
        segments = chapter.text_segments
        if not 0 <= start_position < len(segments):
            return False, None
        while start_position > 0 and segments[start_position].cont:
            start_position -= 1
        segment = segments[start_position]
        metadata = segment.meta.get("epub_annotations")
        if not isinstance(metadata, dict):
            return False, None
        raw_items = metadata.get("items")
        if not isinstance(raw_items, list) or not raw_items:
            return False, None

        logical_segments = [segment]
        cursor = start_position + 1
        while cursor < len(segments) and segments[cursor].cont:
            logical_segments.append(segments[cursor])
            cursor += 1
        if any(not (item.target and item.target.strip()) for item in logical_segments):
            return False, None

        target_changed = False
        if self._runtime.punctuation_enabled():
            targets = [item.target or "" for item in logical_segments]
            normalized = normalize_segments(
                targets,
                target_lang=self._runtime.config.target_lang,
                continuations=[item.cont for item in logical_segments],
            )
            target_changed = normalized != targets
            for item, value in zip(logical_segments, normalized):
                item.target = value

        source = "".join(item.source for item in logical_segments)
        target = "".join(item.target or "" for item in logical_segments)
        expected_ids = {
            str(item.get("id")) for item in raw_items if isinstance(item, dict) and item.get("id")
        }
        placements = metadata.get("placements")
        placement_ids = {
            str(item.get("id"))
            for item in placements or []
            if isinstance(item, dict) and item.get("id")
        }
        if (
            metadata.get("target_digest") == target_digest(target)
            and expected_ids
            and placement_ids == expected_ids
        ):
            return target_changed, None

        items = tuple(dict(item) for item in raw_items if isinstance(item, dict))
        if not items:
            return target_changed, None
        anchor = segment.anchor or f"segment-{segment.index}"
        unit = AnnotationUnit(
            unit_id=f"ch{ci}:{anchor}",
            source=source,
            target=target,
            items=items,
        )
        if not self._runtime.config.pipeline.annotation_alignment:
            store.log_event(
                "annotation_alignment_skipped",
                chapter=ci,
                segment=segment.index,
                anchor=segment.anchor,
                unit_id=unit.unit_id,
                reason="disabled",
            )
            return target_changed, None
        return target_changed, (segment, metadata, unit)

    def collect_alignment_jobs(
        self,
        ci: int,
        chapter: Chapter,
        start: int,
        count: int,
        store: RunStore,
    ) -> tuple[bool, list[tuple[Segment, dict[str, Any], AnnotationUnit]]]:
        """Punctuate completed paragraphs and collect units. Does not call the model."""
        dirty = False
        jobs: list[tuple[Segment, dict[str, Any], AnnotationUnit]] = []
        for logical_start in self.completed_logical_starts_in_range(
            chapter.text_segments,
            start,
            count,
        ):
            changed, job = self._alignment_job(ci, chapter, logical_start, store)
            dirty = dirty or changed
            if job is not None:
                jobs.append(job)
        return dirty, jobs

    def commit_alignment_results(
        self,
        ci: int,
        jobs: list[tuple[Segment, dict[str, Any], AnnotationUnit]],
        results: list[Any],
        store: RunStore,
    ) -> None:
        """Write placements onto the live metadata dicts. Caller persists the chapter."""
        for (segment, metadata, unit), result in zip(jobs, results, strict=True):
            metadata["target_digest"] = result.target_digest
            metadata["placements"] = [dict(item) for item in result.placements]
            store.log_event(
                "annotation_alignment_completed",
                chapter=ci,
                segment=segment.index,
                anchor=segment.anchor,
                unit_id=unit.unit_id,
                annotations=len(unit.items),
                used_fallback=result.used_fallback,
            )

    def align_annotations_after_batch(
        self,
        ci: int,
        chapter: Chapter,
        start: int,
        count: int,
        store: RunStore,
    ) -> None:
        """Align every completed annotated paragraph in this batch via one align_units() call."""
        dirty, jobs = self.collect_alignment_jobs(ci, chapter, start, count, store)
        if jobs:
            try:
                results = self._runtime.annotation_aligner.align_units(
                    [unit for _segment, _metadata, unit in jobs]
                )
            except Exception as error:  # noqa: BLE001
                if dirty:
                    store.save_chapter(chapter)
                store.log_event(
                    "annotation_alignment_failed",
                    chapter=ci,
                    count=len(jobs),
                    error=type(error).__name__,
                    detail=str(error),
                )
                return
            self.commit_alignment_results(ci, jobs, results, store)
            dirty = True
        if dirty:
            store.save_chapter(chapter)
