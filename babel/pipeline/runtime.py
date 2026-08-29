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
from ..agents.synopsis import Synopsizer
from ..agents.translator import Translator
from ..config import Config
from ..glossary.extractor import GlossaryExtractor
from ..llm.base import LLMClient
from ..llm.factory import build_client
from ..llm.usage import merge_usage_summaries, usage_delta
from .language import normalize_lang
from .runstore import RunStore, source_sha256

ProgressFn = Callable[[int, int, str], None]


class PipelineRuntime:
    """Pipeline shared runtime: Client, Agents, usage, language, and source identity."""

    def __init__(self, config: Config, client: LLMClient | None = None):
        """Initialize shared LLM client, usage checkpoints, and pipeline agents."""
        self.config = config
        self.client = client or build_client(config)
        self._usage_checkpoint = self.client.usage_summary()
        self.analyzer = Analyzer(self.client, config)
        self.synopsizer = Synopsizer(self.client, config)
        self.translator = Translator(self.client, config)
        self.extractor = GlossaryExtractor(self.client, config)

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

    # ── Source File Identity ──────────────────────────────────────────────
    def source_sha256(self, input_path: str) -> str:
        """Calculate source file hash."""
        return source_sha256(input_path)

    def initial_source_sha256(self, input_path: str) -> str:
        """Get pre-parsing content snapshot."""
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
            self.extractor,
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
