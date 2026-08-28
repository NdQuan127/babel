"""Pipeline Shared Runtime: uniquely instantiates and holds Config, LLMClient, and all Agents.

Runtime is private to a single Orchestrator instance; it does not introduce global singletons or cross-book
concurrency reuse guarantees.
Responsibilities:
  * Uniquely construct and hold the shared Config, LLMClient, and all Agents, avoiding duplicate client creation,
    double-counted usage, or lost language state after refactoring.
  * Uniformly handle manifest language restoration and synchronize updates to config and all Agent src/tgt attributes.
  * Act as LLM event sink, manage usage checkpoint/flush, run metrics sessions, stage timing, state snapshots,
    and source file hash validation.
  * Gracefully degrade on metrics, usage, or event logging failures; metrics failures only warn and never alter
    main pipeline outcomes.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import wraps
from inspect import signature
from typing import Any

from ..agents.analyzer import Analyzer
from ..agents.annotation_aligner import AnnotationAligner
from ..agents.polisher import Polisher
from ..agents.reviewer import BackTranslator, Reviewer
from ..agents.synopsis import Synopsizer
from ..agents.translator import Translator
from ..config import Config
from ..glossary.extractor import GlossaryExtractor
from ..llm.base import LLMClient
from ..llm.factory import build_client
from ..llm.usage import merge_usage_summaries, usage_delta
from .language import normalize_lang
from .metrics import RunMetricsRecorder
from .runstore import RunStore, source_sha256

ProgressFn = Callable[[int, int, str], None]

# Per-run metrics ledger (run_metrics/) is disabled by default; set to True when needed.
_RUN_METRICS_ENABLED = False


def _record_run_metrics(
    operation: str,
    requested_steps: list[str],
    *,
    invocation_fields: tuple[str, ...] = (),
) -> Callable:
    """Add per-run metrics tracking to fixed entry points while permitting safe nesting between entry points."""

    def decorator(func: Callable) -> Callable:
        call_signature = signature(func)

        @wraps(func)
        def wrapped(
            self,
            input_path: str,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            bound = call_signature.bind(self, input_path, *args, **kwargs)
            bound.apply_defaults()
            invocation = {name: bound.arguments.get(name) for name in invocation_fields}
            # Decorator attached to Orchestrator methods; ledger is held by Runtime to avoid reverse dependency.
            with self._runtime.run_metrics_session(
                input_path,
                operation=operation,
                requested_steps=requested_steps,
                invocation=invocation,
            ):
                return func(self, input_path, *args, **kwargs)

        return wrapped

    return decorator


def _record_pipeline_metrics(func: Callable) -> Callable:
    """Create a single top-level pipeline ledger for dynamic step sets."""

    call_signature = signature(func)

    @wraps(func)
    def wrapped(
        self,
        input_path: str,
        steps,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        normalized_steps = set(steps)
        bound = call_signature.bind(
            self,
            input_path,
            normalized_steps,
            *args,
            **kwargs,
        )
        bound.apply_defaults()
        with self._runtime.run_metrics_session(
            input_path,
            operation="pipeline",
            requested_steps=sorted(normalized_steps),
            invocation={
                "out_format": bound.arguments["out_format"],
                "pdf_engine": bound.arguments["pdf_engine"],
            },
        ):
            return func(
                self,
                input_path,
                normalized_steps,
                *args,
                **kwargs,
            )

    return wrapped


class PipelineRuntime:
    """Pipeline shared runtime: Client, Agents, usage, metrics, language, and source identity."""

    def __init__(self, config: Config, client: LLMClient | None = None):
        """Initialize shared LLM client, usage checkpoints, and pipeline agents."""
        self.config = config
        self.client = client or build_client(config)
        # Client stats accumulate in-process; checkpoint extracts only new increments per save.
        self._usage_checkpoint = self.client.usage_summary()
        self.analyzer = Analyzer(self.client, config)
        self.synopsizer = Synopsizer(self.client, config)
        self.translator = Translator(self.client, config)
        self.reviewer = Reviewer(self.client, config)
        self.backtrans = BackTranslator(self.client, config)
        self.polisher = Polisher(self.client, config)
        self.extractor = GlossaryExtractor(self.client, config)
        self.annotation_aligner = AnnotationAligner(self.client, config)
        self._active_run_metrics: RunMetricsRecorder | None = None
        self._run_metrics_suppressed = False

    # ── Events and Usage ──────────────────────────────────────────────────
    def log_event(self, store: RunStore, event: str, **payload: Any) -> None:
        """Append a run-level event to the book's event log."""
        store.log_event(event, **payload)

    def bind_llm_events(self, store: RunStore) -> None:
        """Bind provider retry events directly to the book's event log."""
        self.client.set_event_sink(store.log_event)

    def punctuation_enabled(self) -> bool:
        """Determine if punctuation normalization should be enabled for current target."""
        target = (self.config.target_lang or "").lower().replace("_", "-")
        return self.config.punctuation_normalize and (
            target in ("zh", "vi")
            or target.startswith("zh-")
            or target.startswith("vi-")
        )

    def flush_usage(self, store: RunStore, *, scope: str) -> dict[str, Any]:
        """Merge unpersisted client usage delta into book's usage.json."""
        current = self.client.usage_summary()
        increment = usage_delta(current, self._usage_checkpoint)
        self._usage_checkpoint = current
        accumulated = store.load_usage() or {
            "totals": {},
            "by_tier": {},
            "by_stage": {},
        }
        if not increment["totals"]["calls"]:
            return merge_usage_summaries(accumulated, increment)
        cumulative = merge_usage_summaries(accumulated, increment)
        store.save_usage(cumulative)
        store.log_event(
            "usage_summary",
            scope=scope,
            increment=increment,
            cumulative=cumulative,
        )
        return cumulative

    # ── Run Metrics ───────────────────────────────────────────────────────
    @contextmanager
    def run_metrics_session(
        self,
        input_path: str,
        *,
        operation: str,
        requested_steps: list[str],
        invocation: dict[str, Any] | None = None,
    ) -> Iterator[RunMetricsRecorder | None]:
        """Create a metrics session for a top-level operation; nested entry points reuse existing."""
        active = self._active_run_metrics
        if active is not None:
            yield active
            return
        if self._run_metrics_suppressed or not _RUN_METRICS_ENABLED:
            yield None
            return

        try:
            recorder = RunMetricsRecorder.start(
                operation=operation,
                requested_steps=requested_steps,
                input_path=input_path,
                config=self.config,
                client=self.client,
                invocation=invocation,
            )
        except Exception as metrics_error:
            warnings.warn(
                f"Failed to start run metrics: {type(metrics_error).__name__}",
                RuntimeWarning,
                stacklevel=2,
            )
            self._run_metrics_suppressed = True
            try:
                yield None
            finally:
                self._run_metrics_suppressed = False
            return

        self._active_run_metrics = recorder
        status = "failed"
        error: BaseException | None = None
        try:
            yield recorder
            status = "completed"
        except BaseException as exc:
            error = exc
            raise
        finally:
            try:
                recorder.finish(self.client, status=status, error=error)
            except Exception as metrics_error:
                warnings.warn(
                    f"Failed to save run metrics: {type(metrics_error).__name__}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            self._active_run_metrics = None

    @contextmanager
    def metric_stage(self, name: str) -> Iterator[None]:
        """Record stage execution time in active run ledger; no-op if no active ledger."""
        if self._active_run_metrics is None:
            yield
            return
        with self._active_run_metrics.stage(name):
            yield

    def measure_stage_call(
        self,
        name: str,
        func: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Measure stage timing for a function call and return result or propagate exception."""
        with self.metric_stage(name):
            return func(*args, **kwargs)

    def attach_metrics_store(self, store: RunStore) -> None:
        """Attach top-level run ledger to persist with book state."""
        if self._active_run_metrics is not None:
            try:
                self._active_run_metrics.attach_store(store)
            except Exception as metrics_error:
                warnings.warn(
                    f"Failed to bind run metrics store: {type(metrics_error).__name__}",
                    RuntimeWarning,
                    stacklevel=2,
                )

    def capture_metrics_state(self, store: RunStore) -> None:
        """Freeze end state from live state or export snapshot to prevent progress pollution."""
        if self._active_run_metrics is None:
            return
        try:
            self._active_run_metrics.capture_state(store)
        except Exception as metrics_error:
            warnings.warn(
                f"Failed to capture run end state: {type(metrics_error).__name__}",
                RuntimeWarning,
                stacklevel=2,
            )

    # ── Source File Identity ──────────────────────────────────────────────
    def source_sha256(self, input_path: str) -> str:
        """Recalculate source file hash at state consumption boundary."""
        if self._active_run_metrics is not None:
            verified = self._active_run_metrics.verify_input_sha256(input_path)
            if verified is not None:
                return verified
        digest = source_sha256(input_path)
        if self._active_run_metrics is not None:
            self._active_run_metrics.input["sha256"] = digest
        return digest

    def initial_source_sha256(self, input_path: str) -> str:
        """Get pre-parsing content snapshot; reuse metrics snapshot if available."""
        if self._active_run_metrics is not None:
            initial = self._active_run_metrics.input.get("sha256")
            if isinstance(initial, str):
                return initial
        return source_sha256(input_path)

    def ensure_store_source(self, store: RunStore, input_path: str) -> str:
        """Verify that candidate state belongs to current input file."""
        return store.ensure_source_identity(
            input_path,
            actual_sha256=self.source_sha256(input_path),
        )

    # ── Language Resolution ───────────────────────────────────────────────
    def apply_language(self, lang: str) -> None:
        """Apply resolved source language to config and all agents (called after auto detection)."""
        resolved = lang or self.config.source_lang
        source = normalize_lang(resolved)
        target = normalize_lang(self.config.target_lang)
        if source and target and source == target:
            raise ValueError(
                f"Source and target languages are identical ({source}), translation not needed; "
                "please adjust language.source or language.target in config.yaml."
            )
        self.config.source_lang = resolved
        for ag in (
            self.analyzer,
            self.synopsizer,
            self.translator,
            self.reviewer,
            self.backtrans,
            self.polisher,
            self.extractor,
            self.annotation_aligner,
        ):
            ag.src = resolved
            ag.tgt = self.config.target_lang

    def apply_manifest_languages(self, manifest: dict[str, Any]) -> None:
        """Restore source and target languages from existing state and sync to all agents."""
        target = manifest.get("target_lang")
        if isinstance(target, str) and target:
            self.config.target_lang = target
        source = manifest.get("source_lang")
        self.apply_language(
            source if isinstance(source, str) and source else self.config.source_lang
        )
