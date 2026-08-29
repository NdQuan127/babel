"""Orchestrator: Pure process control layer and the only public orchestration façade.

Orchestrator is responsible only for:
  * Assembling the shared runtime and domain services (preparation/translation/annotation/finalization);
  * Steps routing, stage ordering, lock scope selection, and progress forwarding;
  * Error short-circuiting, error propagation, and unified return structures.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..config import Config
from .annotations import AnnotationService
from .finalization import AssemblyService
from .preparation import PreparationService
from .runstore import RunStore
from .runtime import LLMClient, PipelineRuntime
from .translation import TranslationService

ProgressFn = Callable[[int, int, str], None]


class Orchestrator:
    """Orchestration façade: Assembles runtime and services, retaining only step routing and lock scope control."""

    ALL_STEPS = ("translate", "assemble")

    def __init__(self, config: Config, client: LLMClient | None = None):
        """Assemble shared runtime and domain services without performing domain I/O."""
        self.config = config
        self._runtime = PipelineRuntime(config, client=client)
        self.client = self._runtime.client
        self._preparation = PreparationService(self._runtime)
        self._annotations = AnnotationService(self._runtime)
        self._translation = TranslationService(self._runtime, self._annotations)
        self._assembly = AssemblyService(self._runtime)

    # ── Public Entry Points ───────────────────────────────────────────────
    def prepare(self, input_path: str, *, progress: ProgressFn | None = None) -> RunStore:
        """Parse input and locate state directory; complete initialization within book lock on first run."""
        return self._preparation.prepare(input_path, progress=progress)

    def prepare_for_translation(
        self,
        input_path: str,
        *,
        progress: ProgressFn | None = None,
    ) -> RunStore:
        """Complete all pre-translation preparation and stop without translating body text.

        Includes document parsing, language detection, style/initial glossary analysis,
        and chapter-by-chapter prescan and whole-book synopsis when enabled. All stages
        are resumable and will reuse persisted results.
        """
        store = self._preparation.prepare(input_path, progress=progress)
        with store.lock():
            self._preparation.activate(store)
            try:
                self._preparation.ensure_understanding(store, progress=progress)
                self._runtime.log_event(
                    store,
                    "translation_prepared",
                    input_path=input_path,
                    book_understanding=self.config.pipeline.book_understanding,
                )
            finally:
                self._runtime.flush_usage(store, scope="prepare")
        return store

    def run(
        self,
        input_path: str,
        *,
        only_chapter: int | None = None,
        progress: ProgressFn | None = None,
    ) -> RunStore:
        """Prepare runtime state and translate pending chapters within the book-level lock."""
        store = self._preparation.prepare(input_path, progress=progress)
        with store.lock():
            return self._run_locked(
                store,
                only_chapter=only_chapter,
                progress=progress,
            )

    def _run_locked(
        self,
        store: RunStore,
        *,
        only_chapter: int | None,
        progress: ProgressFn | None,
    ) -> RunStore:
        """Restore languages, validate chapter index, generate synopsis, and delegate to translation."""
        manifest = self._preparation.activate(store)
        chapter_indices = {chapter.get("index") for chapter in manifest.get("chapters", [])}
        if only_chapter is not None and only_chapter not in chapter_indices:
            available = sorted(index for index in chapter_indices if isinstance(index, int))
            valid_range = f"0–{available[-1]}" if available else "no translatable chapters"
            raise ValueError(
                f"Chapter index {only_chapter} does not exist; valid range: {valid_range}"
            )
        book_synopsis = self._preparation.ensure_understanding(
            store,
            progress=progress,
        )
        return self._translation.run(
            store,
            book_synopsis=book_synopsis,
            only_chapter=only_chapter,
            progress=progress,
        )

    def run_assemble(
        self,
        input_path: str,
        *,
        out_format: str = "epub",
        out_path: str | None = None,
        progress: ProgressFn | None = None,
    ) -> dict[str, Any]:
        """Export finished product from existing state snapshot without waiting for ongoing translation."""
        store = self._preparation.locate_existing(input_path, progress=progress)
        self._runtime.log_event(
            store,
            "run_steps_started",
            steps=["assemble"],
            input_path=input_path,
        )
        outputs = self._assembly.assemble_snapshot(
            store,
            input_path=input_path,
            progress=progress,
            out_format=out_format,
            out_path=out_path,
        )
        self._runtime.log_event(store, "run_steps_finished", steps=["assemble"], outputs=outputs)
        return {
            "store": store,
            "output": outputs[0] if outputs else None,
            "outputs": outputs,
        }

    def run_steps(
        self,
        input_path: str,
        steps,
        *,
        progress: ProgressFn | None = None,
        out_format: str = "epub",
        out_path: str | None = None,
    ) -> dict[str, Any]:
        """Execute a subset of steps on demand (single or all). steps ⊆ ALL_STEPS."""
        steps = set(steps)
        run_steps_input = sorted(steps)
        if steps == {"assemble"}:
            return self.run_assemble(
                input_path,
                out_format=out_format,
                out_path=out_path,
                progress=progress,
            )

        if "translate" in steps:
            store = self.run(input_path, progress=progress)
        else:
            store = self._preparation.prepare(input_path, progress=progress)
            self._preparation.activate(store)

        outputs: list[str] = []
        with store.lock():
            self._runtime.log_event(
                store,
                "run_steps_started",
                steps=run_steps_input,
                input_path=input_path,
            )
            if "assemble" in steps:
                outputs = self._assembly.assemble_live(
                    store,
                    input_path=input_path,
                    progress=progress,
                    out_format=out_format,
                    out_path=out_path,
                )
            self._runtime.log_event(
                store,
                "run_steps_finished",
                steps=run_steps_input,
                outputs=outputs,
            )

        return {
            "store": store,
            "output": outputs[0] if outputs else None,
            "outputs": outputs,
        }

    def run_all(
        self,
        input_path: str,
        *,
        progress: ProgressFn | None = None,
        out_format: str = "epub",
        out_path: str | None = None,
    ) -> dict[str, Any]:
        """Translate → Assemble, returning result summary."""
        return self.run_steps(
            input_path,
            {"translate", "assemble"},
            progress=progress,
            out_format=out_format,
            out_path=out_path,
        )
