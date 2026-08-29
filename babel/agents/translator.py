"""Translation Agent (strong tier).

Core invariant: Segment alignment — input N segments, output must be N segments, strictly 1:1.
Strategy:
1. Batch translate with equal-length JSON array requirement;
2. Retry if segment count mismatches (up to align_retry_limit);
3. Fallback to individual per-segment translation on persistent alignment mismatch.
"""

from __future__ import annotations

from ..glossary.store import GlossaryTerm
from ..llm.json_parser import JsonParseError
from . import langprofile, prompts
from .base import Agent


class AlignmentError(Exception):
    pass


class Translator(Agent):
    @staticmethod
    def _needs_translation(source: str) -> bool:
        """Check if segment contains alphabetic language text requiring translation."""
        stripped = source.strip()
        return bool(stripped) and any(character.isalpha() for character in stripped)

    @staticmethod
    def _validate_annotation_contexts(
        sources: list[str],
        annotation_contexts: list[list[dict[str, str]]] | None,
    ) -> list[list[dict[str, str]]]:
        """Validate per-segment annotation contexts and normalize fields."""
        if annotation_contexts is None:
            return [[] for _ in sources]
        if not isinstance(annotation_contexts, list) or len(annotation_contexts) != len(sources):
            actual = (
                len(annotation_contexts) if isinstance(annotation_contexts, list) else "non-list"
            )
            raise ValueError(
                f"Annotation contexts count mismatch: expected {len(sources)}, got {actual}"
            )

        normalized: list[list[dict[str, str]]] = []
        for segment_index, items in enumerate(annotation_contexts):
            if not isinstance(items, list):
                raise ValueError(f"Annotation contexts for segment {segment_index} must be a list")
            segment_items: list[dict[str, str]] = []
            for item_index, item in enumerate(items):
                if not isinstance(item, dict):
                    raise ValueError(
                        f"Annotation context item {item_index} for segment {segment_index} must be an object"
                    )
                target_key = item.get("target_key")
                source = item.get("source")
                if not isinstance(target_key, str) or not target_key.strip():
                    raise ValueError(
                        f"Annotation context item {item_index} for segment {segment_index} missing valid target_key"
                    )
                if not isinstance(source, str):
                    raise ValueError(
                        f"Annotation context item {item_index} for segment {segment_index} missing string source"
                    )
                segment_items.append({"target_key": target_key, "source": source})
            normalized.append(segment_items)
        return normalized

    def _call_batch(
        self,
        sources: list[str],
        glossary_terms: list[GlossaryTerm],
        style: str,
        context: str,
        book_synopsis: str = "",
        chapter_digest: str = "",
        annotation_contexts: list[list[dict[str, str]]] | None = None,
    ) -> list[str]:
        """Call batch translation and validate output array length and non-emptiness."""
        n = len(sources)
        system = prompts.render(
            "translator_system",
            src=self.src,
            tgt=self.tgt,
            lang_guidance=langprofile.translate_guidance(
                self.src,
                tgt=self.tgt,
                honorific_strategy=self.config.honorific_strategy,
            ),
        )
        user = prompts.render(
            "translator_user",
            src=self.src,
            tgt=self.tgt,
            style=style or "(None)",
            book_synopsis=book_synopsis or "(None)",
            glossary=prompts.render_glossary(glossary_terms),
            annotation_contexts=prompts.render_annotation_contexts(
                annotation_contexts or [[] for _ in sources]
            ),
            chapter_digest=chapter_digest or "(None)",
            context=context or "(None)",
            n=n,
            n_minus_1=n - 1,
            numbered_source=prompts.numbered(sources),
        )
        try:
            items = self._ask_json(system, user, tier="strong", key="translations")
        except JsonParseError as error:
            raise AlignmentError("Model translation JSON could not be parsed") from error
        if not isinstance(items, list):
            raise AlignmentError("Model did not return a translation array")
        if len(items) != n:
            raise AlignmentError(f"Translation count mismatch: expected {n}, got {len(items)}")
        if any(not isinstance(item, str) or not item.strip() for item in items):
            raise AlignmentError("Model returned empty or non-string translation items")
        return items

    def _translate_one(
        self,
        source,
        glossary_terms,
        style,
        context,
        book_synopsis,
        chapter_digest,
        annotation_context,
    ) -> str:
        """Translate single segment using batch protocol as fallback."""
        out = self._call_batch(
            [source],
            glossary_terms,
            style,
            context,
            book_synopsis,
            chapter_digest,
            [annotation_context],
        )
        return out[0]

    def translate_batch(
        self,
        sources: list[str],
        *,
        glossary_terms: list[GlossaryTerm] | None = None,
        style: str = "",
        context: str = "",
        book_synopsis: str = "",
        chapter_digest: str = "",
        annotation_contexts: list[list[dict[str, str]]] | None = None,
    ) -> list[str]:
        """Translate a batch of source segments, returning equal-length targets."""
        glossary_terms = glossary_terms or []
        n = len(sources)
        annotation_contexts = self._validate_annotation_contexts(sources, annotation_contexts)
        if n == 0:
            return []

        translated_indices = [
            index for index, source in enumerate(sources) if self._needs_translation(source)
        ]
        if not translated_indices:
            return list(sources)
        translated_sources = [sources[index] for index in translated_indices]
        translated_annotation_contexts = [
            annotation_contexts[index] for index in translated_indices
        ]

        attempts = self.config.pipeline.align_retry_limit + 1
        for _ in range(attempts):
            try:
                translated = self._call_batch(
                    translated_sources,
                    glossary_terms,
                    style,
                    context,
                    book_synopsis,
                    chapter_digest,
                    translated_annotation_contexts,
                )
                targets = list(sources)
                for index, target in zip(translated_indices, translated):
                    targets[index] = target
                return targets
            except AlignmentError:
                continue

        # Per-segment fallback translation
        targets = list(sources)
        for index, source, annotation_context in zip(
            translated_indices,
            translated_sources,
            translated_annotation_contexts,
        ):
            try:
                targets[index] = self._translate_one(
                    source,
                    glossary_terms,
                    style,
                    context,
                    book_synopsis,
                    chapter_digest,
                    annotation_context,
                )
            except Exception as error:
                raise AlignmentError(f"Fallback translation failed at segment {index}") from error
        return targets
