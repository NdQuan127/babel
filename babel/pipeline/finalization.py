"""Finalization Service: ReportService (glossary lifecycle, report generation) and AssemblyService (product export).

ReportService manages glossary lifecycle, build_report, report.json, and associated events.
AssemblyService provides live state export and read-only snapshot export internal entry points,
handling mono/bilingual outputs and format parameter forwarding.

Standalone assemble creates an immutable export snapshot under assemble lock without long run lock:
releases short state lock before rendering, verifying source file hash before and after rendering.
Full pipeline assemble uses live state within current run lock while acquiring assemble lock to avoid concurrent write clashes.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from ..glossary.store import GlossaryStore

if TYPE_CHECKING:
    from .runstore import RunStore
    from .runtime import PipelineRuntime

ProgressFn = Callable[[int, int, str], None]


class ReportService:
    """Domain service for glossary lifecycle and report generation."""

    def __init__(self, runtime: PipelineRuntime):
        self._runtime = runtime

    @contextmanager
    def glossary_scope(self, store: RunStore, needed: bool) -> Iterator[GlossaryStore | None]:
        """Open glossary for finalization steps, ensuring closure in finally block."""
        glossary = GlossaryStore(store.glossary_path) if needed else None
        try:
            yield glossary
        finally:
            if glossary is not None:
                glossary.close()

    def build_and_save(
        self,
        store: RunStore,
        glossary: GlossaryStore,
        *,
        progress: ProgressFn | None = None,
    ) -> dict[str, Any]:
        """Generate report, persist report.json, and log event."""
        from ..assemble.report import build_report

        if progress:
            progress(0, 0, "Generating report...")
        report = self._runtime.measure_stage_call(
            "report",
            build_report,
            store,
            glossary,
        )
        assert report is not None
        store.save_report(report)
        store.log_event("report_saved", path=store.report_path)
        return report


class AssemblyService:
    """Domain service for live state export and read-only snapshot export."""

    def __init__(self, runtime: PipelineRuntime):
        self._runtime = runtime

    def assemble_outputs(
        self,
        store: RunStore,
        *,
        input_path: str,
        progress: ProgressFn | None,
        out_format: str,
        out_path: str | None,
        pdf_engine: str,
    ) -> list[str]:
        """Generate all configured output artifacts from live state or snapshot."""
        from ..assemble.writer import assemble, bilingual_out_path

        if progress:
            progress(0, 0, "Assembling outputs...")
        out_cfg = self._runtime.config.output
        do_mono, do_bilingual = out_cfg.mono, out_cfg.bilingual
        if not do_mono and not do_bilingual:
            do_mono = True

        outputs: list[str] = []
        if do_mono:
            outputs.append(
                self._runtime.measure_stage_call(
                    "assemble",
                    assemble,
                    store,
                    input_path,
                    out_path=out_path,
                    out_format=out_format,
                    bilingual=False,
                    about_page=out_cfg.about_page,
                    pdf_engine=pdf_engine,
                )
            )
        if do_bilingual:
            bi_out_path = bilingual_out_path(out_path) if out_path else None
            outputs.append(
                self._runtime.measure_stage_call(
                    "assemble",
                    assemble,
                    store,
                    input_path,
                    out_path=bi_out_path,
                    out_format=out_format,
                    bilingual=True,
                    order=out_cfg.bilingual_order,
                    preserve_source_style=out_cfg.bilingual_preserve_source_style,
                    about_page=out_cfg.about_page,
                    pdf_engine=pdf_engine,
                )
            )
        return outputs

    def assemble_live(
        self,
        store: RunStore,
        *,
        input_path: str,
        progress: ProgressFn | None,
        out_format: str,
        out_path: str | None,
        pdf_engine: str,
    ) -> list[str]:
        """Export from live state within book lock, acquiring assemble lock to serialize writers."""
        with store.assemble_lock():
            # Export rereads template; verify hash before and after.
            self._runtime.ensure_store_source(store, input_path)
            outputs = self.assemble_outputs(
                store,
                input_path=input_path,
                progress=progress,
                out_format=out_format,
                out_path=out_path,
                pdf_engine=pdf_engine,
            )
            self._runtime.ensure_store_source(store, input_path)
        self._runtime.log_event(store, "assembled", outputs=outputs, out_format=out_format)
        return outputs

    def assemble_snapshot(
        self,
        store: RunStore,
        *,
        input_path: str,
        progress: ProgressFn | None,
        out_format: str,
        out_path: str | None,
        pdf_engine: str,
    ) -> list[str]:
        """Export from snapshot without waiting for translation lock; verify hash before and after."""
        with store.assemble_lock():
            snapshot = self._runtime.measure_stage_call(
                "prepare",
                store.create_export_snapshot,
                actual_sha256=self._runtime.source_sha256(input_path),
            )
            self._runtime.apply_manifest_languages(snapshot.load_manifest())
            self._runtime.capture_metrics_state(snapshot)
            self._runtime.ensure_store_source(store, input_path)
            outputs = self.assemble_outputs(
                snapshot,
                input_path=input_path,
                progress=progress,
                out_format=out_format,
                out_path=out_path,
                pdf_engine=pdf_engine,
            )
            self._runtime.ensure_store_source(store, input_path)
        self._runtime.log_event(store, "assembled", outputs=outputs, out_format=out_format)
        return outputs
