"""Orchestrator: Pure process control layer and the only public orchestration façade.

Orchestrator is responsible only for:
  * Assembling the shared runtime and domain services (preparation/translation/annotation/review/finalization);
  * Steps routing, stage ordering, lock scope selection, metrics session wrapping, and progress forwarding;
  * Error short-circuiting, error propagation, and unified return structures.

Document parsing, LLM/Agent calls, state I/O, thread pools, terminology processing, annotation alignment,
Review state machine, report generation, export, usage tracking, and metrics are located in their respective domain
services. The Orchestrator does not directly depend on agents / ingest / glossary / assemble / ThreadPoolExecutor,
nor does it directly read/write state files. Dependency direction is fixed as:

    CLI → Orchestrator → Runtime / Preparation / Translation / Annotation /
                          Review / Finalization → agents / ingest / glossary /
                          assemble / RunStore

No lower-level module may import this module.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..config import Config
from .annotations import AnnotationService
from .finalization import AssemblyService, ReportService
from .preparation import PreparationService
from .review_workflow import ReviewService
from .runstore import RunStore
from .runtime import LLMClient, PipelineRuntime, _record_pipeline_metrics, _record_run_metrics
from .translation import TranslationService

ProgressFn = Callable[[int, int, str], None]


class Orchestrator:
    """Orchestration façade: Assembles runtime and services, retaining only step routing and lock scope control."""

    # Optional steps / full continuous workflow
    ALL_STEPS = ("translate", "review", "report", "assemble")

    def __init__(self, config: Config, client: LLMClient | None = None):
        """Assemble shared runtime and domain services without performing domain I/O."""
        self.config = config
        self._runtime = PipelineRuntime(config, client=client)
        self.client = self._runtime.client
        self._preparation = PreparationService(self._runtime)
        self._annotations = AnnotationService(self._runtime)
        self._translation = TranslationService(self._runtime, self._annotations)
        self._review = ReviewService(self._runtime)
        self._report = ReportService(self._runtime)
        self._assembly = AssemblyService(self._runtime)

    # ── Public Entry Points ───────────────────────────────────────────────
    def prepare(self, input_path: str, *, progress: ProgressFn | None = None) -> RunStore:
        """Parse input and locate state directory; complete initialization within book lock on first run."""
        return self._preparation.prepare(input_path, progress=progress)

    @_record_run_metrics("prepare", ["prepare", "understanding"])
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
        store = self._runtime.measure_stage_call(
            "prepare",
            self._preparation.prepare,
            input_path,
            progress=progress,
        )
        with store.lock():
            self._preparation.activate(store)
            try:
                self._runtime.measure_stage_call(
                    "understanding",
                    self._preparation.ensure_understanding,
                    store,
                    progress=progress,
                )
                self._runtime.log_event(
                    store,
                    "translation_prepared",
                    input_path=input_path,
                    book_understanding=self.config.pipeline.book_understanding,
                )
            finally:
                self._runtime.flush_usage(store, scope="prepare")
            self._runtime.capture_metrics_state(store)
        return store

    @_record_run_metrics(
        "translate",
        ["translate"],
        invocation_fields=("only_chapter",),
    )
    def run(
        self,
        input_path: str,
        *,
        only_chapter: int | None = None,
        progress: ProgressFn | None = None,
    ) -> RunStore:
        """Prepare runtime state and translate pending chapters within the book-level lock."""
        store = self._runtime.measure_stage_call(
            "prepare",
            self._preparation.prepare,
            input_path,
            progress=progress,
        )
        with store.lock():
            result = self._run_locked(
                store,
                only_chapter=only_chapter,
                progress=progress,
            )
            self._runtime.capture_metrics_state(store)
            return result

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
            raise ValueError(f"Chapter index {only_chapter} does not exist; valid range: {valid_range}")
        book_synopsis = self._runtime.measure_stage_call(
            "understanding",
            self._preparation.ensure_understanding,
            store,
            progress=progress,
        )
        return self._translation.run(
            store,
            book_synopsis=book_synopsis,
            only_chapter=only_chapter,
            progress=progress,
        )

    @_record_run_metrics("review", ["review"])
    def run_review(
        self,
        input_path: str,
        *,
        progress: ProgressFn | None = None,
    ) -> dict[str, Any]:
        """Execute full read-only Review and save formal results, events, and usage."""
        store = self._runtime.measure_stage_call(
            "prepare",
            self._preparation.locate_existing,
            input_path,
            progress=progress,
        )
        with store.lock():
            self._preparation.activate(store)
            terms = self._review.session_terms(store)
            outcome = self._runtime.measure_stage_call(
                "review",
                self._review.run_session,
                store,
                terms,
                progress=progress,
            )
            self._runtime.capture_metrics_state(store)
        return {
            "store": store,
            "review_issues": outcome.issues,
            "review_changes": outcome.changes,
            "review_result": outcome.result,
            "review_dir": outcome.run_dir,
        }

    def _run_existing_steps(
        self,
        input_path: str,
        steps: set[str],
        *,
        progress: ProgressFn | None,
        out_format: str = "epub",
        out_path: str | None = None,
        pdf_engine: str = "weasyprint",
    ) -> dict[str, Any]:
        """Execute local finalization steps from existing state without creating new translation tasks."""
        store = self._runtime.measure_stage_call(
            "prepare",
            self._preparation.locate_existing,
            input_path,
            progress=progress,
        )
        with store.lock():
            self._preparation.activate(store)
            result = self._finish_steps_locked(
                store,
                input_path=input_path,
                steps=steps,
                run_steps_input=sorted(steps),
                progress=progress,
                out_format=out_format,
                out_path=out_path,
                pdf_engine=pdf_engine,
            )
            self._runtime.capture_metrics_state(store)
            return result

    @_record_run_metrics("report", ["report"])
    def run_report(
        self,
        input_path: str,
        *,
        progress: ProgressFn | None = None,
    ) -> dict[str, Any]:
        """Regenerate report from existing state and record standalone run metrics."""
        return self._run_existing_steps(
            input_path,
            {"report"},
            progress=progress,
        )

    @_record_run_metrics(
        "assemble",
        ["assemble"],
        invocation_fields=("out_format", "pdf_engine"),
    )
    def run_assemble(
        self,
        input_path: str,
        *,
        out_format: str = "epub",
        out_path: str | None = None,
        pdf_engine: str = "weasyprint",
        progress: ProgressFn | None = None,
    ) -> dict[str, Any]:
        """Export finished product from existing state snapshot without waiting for ongoing translation."""
        store = self._runtime.measure_stage_call(
            "prepare",
            self._preparation.locate_existing,
            input_path,
            progress=progress,
        )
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
            pdf_engine=pdf_engine,
        )
        self._runtime.log_event(store, "run_steps_finished", steps=["assemble"], outputs=outputs)
        return {
            "store": store,
            "output": outputs[0] if outputs else None,
            "outputs": outputs,
            "report": None,
            "review_issues": [],
            "review_changes": [],
            "review_result": None,
            "review_dir": None,
        }

    @_record_pipeline_metrics
    def run_steps(
        self,
        input_path: str,
        steps,
        *,
        progress: ProgressFn | None = None,
        out_format: str = "epub",
        out_path: str | None = None,
        pdf_engine: str = "weasyprint",
    ) -> dict[str, Any]:
        """Execute a subset of steps on demand (single or all). steps ⊆ ALL_STEPS."""
        steps = set(steps)
        run_steps_input = sorted(steps)
        if steps == {"review"}:
            reviewed = self.run_review(input_path, progress=progress)
            return {
                "store": reviewed["store"],
                "output": None,
                "outputs": [],
                "report": None,
                "review_issues": reviewed["review_issues"],
                "review_changes": reviewed["review_changes"],
                "review_result": reviewed["review_result"],
                "review_dir": reviewed["review_dir"],
            }
        if steps == {"assemble"}:
            return self.run_assemble(
                input_path,
                out_format=out_format,
                out_path=out_path,
                pdf_engine=pdf_engine,
                progress=progress,
            )

        if "translate" in steps:
            store = self.run(input_path, progress=progress)
        else:
            store = self._runtime.measure_stage_call(
                "prepare",
                self._preparation.prepare,
                input_path,
                progress=progress,
            )
            self._preparation.activate(store)
        with store.lock():
            result = self._finish_steps_locked(
                store,
                input_path=input_path,
                steps=steps,
                run_steps_input=run_steps_input,
                progress=progress,
                out_format=out_format,
                out_path=out_path,
                pdf_engine=pdf_engine,
            )
            self._runtime.capture_metrics_state(store)
            return result

    def _finish_steps_locked(
        self,
        store: RunStore,
        *,
        input_path: str,
        steps: set[str],
        run_steps_input: list[str],
        progress: ProgressFn | None,
        out_format: str,
        out_path: str | None,
        pdf_engine: str,
    ) -> dict[str, Any]:
        """Delegate review, report, and export steps sequentially within the book lock and summarize results."""
        self._runtime.log_event(
            store,
            "run_steps_started",
            steps=run_steps_input,
            input_path=input_path,
        )

        review_issues: list[dict] = []
        review_changes: list[dict] = []
        review_result: dict[str, Any] | None = None
        review_dir: str | None = None
        report: dict[str, Any] | None = None
        with self._report.glossary_scope(store, "report" in steps) as glossary:
            try:
                if "review" in steps:
                    # Flush earlier usage increments so session usage.json only contains Review calls.
                    self._runtime.flush_usage(store, scope="pipeline")
                    terms = self._review.session_terms(store, glossary)
                    outcome = self._runtime.measure_stage_call(
                        "review",
                        self._review.run_session,
                        store,
                        terms,
                        progress=progress,
                    )
                    review_issues = outcome.issues
                    review_changes = outcome.changes
                    review_result = outcome.result
                    review_dir = outcome.run_dir

                self._runtime.flush_usage(store, scope="pipeline")
                if "report" in steps:
                    if glossary is None:  # pragma: no cover
                        raise RuntimeError("Report generation requires glossary")
                    report = self._report.build_and_save(
                        store,
                        glossary,
                        progress=progress,
                    )
            finally:
                self._runtime.flush_usage(store, scope="pipeline")

        outputs: list[str] = []
        if "assemble" in steps:
            outputs = self._assembly.assemble_live(
                store,
                input_path=input_path,
                progress=progress,
                out_format=out_format,
                out_path=out_path,
                pdf_engine=pdf_engine,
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
            "report": report,
            "review_issues": review_issues,
            "review_changes": review_changes,
            "review_result": review_result,
            "review_dir": review_dir,
        }

    def run_all(
        self,
        input_path: str,
        *,
        progress: ProgressFn | None = None,
        out_format: str = "epub",
        out_path: str | None = None,
        pdf_engine: str = "weasyprint",
    ) -> dict[str, Any]:
        """Translate → Final Review → Report → Assemble, returning result summary."""
        steps = {"translate", "report", "assemble"}
        if self.config.pipeline.review:
            steps.add("review")
        return self.run_steps(
            input_path,
            steps,
            progress=progress,
            out_format=out_format,
            out_path=out_path,
            pdf_engine=pdf_engine,
        )
