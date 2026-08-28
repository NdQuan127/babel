"""Configuration loader using Pydantic v2 to load config.yaml with defaults."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

_DEFAULT_CONFIG_YAML = """\
# Babel Configuration (Multi-source Book → Translation)
# Model providers, pipeline switches, and output formats.

language:
  source: auto # auto detects source language; or specify ja / en / zh / ko / ru / de / fr / es
  target: vi # target language code (vi = Vietnamese)

# ── LLM ──────────────────────────────────────────────────────────────────
llm:
  # deepseek | openai | openrouter | openai-compatible | ollama | vllm | gemini | meta | fake
  provider: deepseek
  base_url: https://api.deepseek.com
  api_key_env: DEEPSEEK_API_KEY
  timeout: 600
  max_retries: 4
  tiers:
    strong:
      model: deepseek-v4-pro
      options:
        thinking: true
        reasoning_effort: high
    cheap:
      model: deepseek-v4-flash
      options:
        thinking: true
        reasoning_effort: high
    fast:
      model: deepseek-v4-flash
      options:
        thinking: true

# ── Segmentation ─────────────────────────────────────────────────────────
segment:
  # Target size for a batch (group of sentences), roughly estimating tokens by characters.
  max_chars_per_batch: 1800
  # Splits paragraphs into segments if they exceed this length (re-joined during back-filling).
  max_chars_per_segment: 1200

# ── Pipeline Switches ────────────────────────────────────────────────────
pipeline:
  review: false # Review performed automatically after full book translation
  align_retry_limit: 2
  polish: true # Use strong model to re-translate the entire book for polish
  backtranslate_sample: 0 # Backtranslation sampling ratio (0 = off)
  rolling_context_segments: 6 # Number of preceding translated segments to inject
  book_understanding: true # Pre-scan source to inject book summary and chapter synopses
  prescan_concurrency: 4 # Concurrency for chapter summary generation
  annotation_alignment: true # Align EPUB annotation links; otherwise just marks at segment end
  annotation_alignment_concurrency: 4 # Concurrency for annotating segments with >1 annotation
  review_concurrency: 4 # Concurrency for final review chunks
  review_output_retries: 2 # Retries for malformed review outputs
  review_agent_loop: true # Use strong agent for evidence-based review
  review_agent_tier: strong # Model tier for evidence gathering and conflict arbitration
  review_agent_max_evidence_rounds: 2 # Max rounds of evidence gathering
  review_conflict_arbitration: true # Arbitrate conflicting suggestions after review
  review_fix_loop: true # Temporary fix and blind-review in memory
  review_fix_max_rounds: 2 # Max rounds for temporary replacement
  review_clean_confirmations: 2 # Number of consecutive clean checks to pass
  glossary_scope: chapter # chapter=only chapter-specific terms; full=entire glossary

# ── Honorific Strategy ───────────────────────────────────────────────────
honorific:
  # keep_style: maintain tone; normalize: standard rules; drop: omit
  strategy: keep_style

# ── Punctuation Normalization ────────────────────────────────────────────
punctuation:
  normalize: true

# ── Paths ────────────────────────────────────────────────────────────────
paths:
  state_dir: state # Directory for runtime state, intermediates, and glossary

# ── Output ───────────────────────────────────────────────────────────────
output:
  mono: true # Output single-language Vietnamese version (.vi.epub)
  bilingual: false # Output side-by-side bilingual version (.vi-bi.epub)
  bilingual_order: target_first # target_first=translated first; source_first=original first
  bilingual_preserve_source_style: false # true=keep original style; false=gray out
  about_page: true # Append "About this translation" page at the end
"""


class TierConfig(BaseModel):
    """Tier overrides across providers; options parsed by provider."""

    model_config = ConfigDict(extra="forbid")

    model: str | None = None
    options: dict[str, Any] = Field(default_factory=dict)


ReasoningStyle = Literal["none", "deepseek", "openai", "openrouter"]


class LLMConfig(BaseModel):
    provider: str = "deepseek"
    base_url: str | None = None
    api_key_env: str | None = None
    reasoning_style: ReasoningStyle = "none"
    timeout: int = 600
    max_retries: int = 4
    tiers: dict[str, TierConfig] = Field(default_factory=dict)


class SegmentConfig(BaseModel):
    max_chars_per_batch: int = 1800
    max_chars_per_segment: int = 1200


class PipelineConfig(BaseModel):
    review: bool = False
    align_retry_limit: int = 2
    polish: bool = True
    backtranslate_sample: float = 0.0
    rolling_context_segments: int = 6
    book_understanding: bool = True
    prescan_concurrency: int = 4
    annotation_alignment: bool = True
    annotation_alignment_concurrency: int = 4
    review_concurrency: int = 4
    review_output_retries: int = Field(
        default=2,
        ge=0,
        le=5,
    )
    review_agent_loop: bool = True
    review_agent_tier: Literal["strong", "cheap", "fast"] = "strong"
    review_agent_max_evidence_rounds: int = Field(
        default=2,
        ge=0,
        le=2,
    )
    review_conflict_arbitration: bool = True
    review_fix_loop: bool = True
    review_fix_max_rounds: int = Field(default=2, ge=0, le=4)
    review_clean_confirmations: int = Field(default=2, ge=1, le=2)
    glossary_scope: str = "chapter"


class OutputConfig(BaseModel):
    mono: bool = True
    bilingual: bool = False
    bilingual_order: str = "target_first"
    bilingual_preserve_source_style: bool = False
    about_page: bool = True


class Config(BaseModel):
    source_lang: str = "auto"
    target_lang: str = "vi"
    llm: LLMConfig = Field(default_factory=LLMConfig)
    segment: SegmentConfig = Field(default_factory=SegmentConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    honorific_strategy: str = "keep_style"
    punctuation_normalize: bool = True
    state_dir: str = "state"

    @staticmethod
    def create_default_file(path: str) -> bool:
        """Atomically create default config at path if not exists; return whether created."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with target.open("x", encoding="utf-8") as f:
                f.write(_DEFAULT_CONFIG_YAML)
            return True
        except FileExistsError:
            return False

    @classmethod
    def load(cls, path: str = "config.yaml") -> Config:
        """Load configuration from YAML file, applying typed defaults."""
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Config:
        """Convert nested YAML dict into Config model."""
        lang = raw.get("language", {})
        llm_raw = raw.get("llm", {})
        tiers = {
            name: TierConfig.model_validate(t)
            for name, t in (llm_raw.get("tiers", {}) or {}).items()
        }
        llm = LLMConfig(
            provider=llm_raw.get("provider", "deepseek"),
            base_url=llm_raw.get("base_url"),
            api_key_env=llm_raw.get("api_key_env"),
            reasoning_style=llm_raw.get("reasoning_style", "none"),
            timeout=llm_raw.get("timeout", 600),
            max_retries=llm_raw.get("max_retries", 4),
            tiers=tiers,
        )
        segment = SegmentConfig.model_validate(raw.get("segment", {}) or {})
        pipeline = PipelineConfig.model_validate(raw.get("pipeline", {}) or {})
        output = OutputConfig.model_validate(raw.get("output", {}) or {})
        punct = raw.get("punctuation", {}) or {}
        return cls(
            source_lang=lang.get("source", "auto"),
            target_lang=lang.get("target", "vi"),
            llm=llm,
            segment=segment,
            pipeline=pipeline,
            output=output,
            honorific_strategy=raw.get("honorific", {}).get("strategy", "keep_style"),
            punctuation_normalize=bool(punct.get("normalize", True)),
            state_dir=raw.get("paths", {}).get("state_dir", "state"),
        )
