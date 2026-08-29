"""Google Gemini API Provider implementation (using google-genai official SDK)."""

from __future__ import annotations

import os
import threading
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ...config import LLMConfig
from ..base import LLMClient, Messages
from ..json_parser import parse_json_loose
from ..retrying import RetryReporter, provider_retry
from ..tiers import resolve_tier
from ..usage import UsageSample, make_usage_sample, read_usage_int
from ._openai_compatible import ResolvedTier, resolve_provider_tiers

DEFAULT_API_KEY_ENV = "GEMINI_API_KEY"
FALLBACK_API_KEY_ENV = "GOOGLE_API_KEY"


class GeminiTierOptions(BaseModel):
    """Gemini tier request options."""

    model_config = ConfigDict(extra="forbid")

    thinking_level: str | None = None
    thinking_budget: int | None = None
    temperature: float | None = None
    max_output_tokens: int | None = None
    extra_body: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_thinking_options(self) -> GeminiTierOptions:
        """Validate that thinking_level and thinking_budget are mutually exclusive."""
        if self.thinking_level is not None and self.thinking_budget is not None:
            raise ValueError(
                "thinking_level and thinking_budget are mutually exclusive and cannot be set together"
            )
        return self


def _default_tiers() -> dict[str, ResolvedTier[GeminiTierOptions]]:
    """Return default strong, cheap, and fast tier configurations for Gemini."""
    return {
        "strong": ResolvedTier(
            model="gemini-3.6-flash",
            options=GeminiTierOptions(),
        ),
        "cheap": ResolvedTier(
            model="gemini-3.6-flash",
            options=GeminiTierOptions(),
        ),
        "fast": ResolvedTier(
            model="gemini-3.6-flash",
            options=GeminiTierOptions(),
        ),
    }


def convert_messages_to_gemini(
    messages: Messages,
) -> tuple[str | None, list[dict[str, Any]]]:
    """Convert OpenAI-style messages to Gemini system_instruction and contents list."""
    system_parts: list[str] = []
    contents: list[dict[str, Any]] = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "") or ""

        if role == "system":
            if content.strip():
                system_parts.append(content)
        elif role == "assistant":
            contents.append(
                {
                    "role": "model",
                    "parts": [{"text": content}],
                }
            )
        else:
            contents.append(
                {
                    "role": "user",
                    "parts": [{"text": content}],
                }
            )

    system_instruction = "\n\n".join(system_parts) if system_parts else None
    return system_instruction, contents


def extract_gemini_usage(usage_metadata: Any) -> UsageSample | None:
    """Extract and standardize Gemini API UsageMetadata."""
    if usage_metadata is None:
        return None

    prompt_tokens = read_usage_int(usage_metadata, "prompt_token_count")
    completion_tokens = read_usage_int(usage_metadata, "candidates_token_count") + read_usage_int(
        usage_metadata, "thoughts_token_count"
    )
    total_tokens = read_usage_int(usage_metadata, "total_token_count") or (
        prompt_tokens + completion_tokens
    )

    cache_hit_tokens = read_usage_int(usage_metadata, "cached_content_token_count")
    cache_miss_tokens = max(0, prompt_tokens - cache_hit_tokens)

    return make_usage_sample(
        {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        },
        cache_hit_tokens=cache_hit_tokens,
        cache_miss_tokens=cache_miss_tokens,
    )


def get_api_key_from_env(custom_env: str | None = None) -> tuple[str | None, str]:
    """Get Gemini API Key in priority order: custom_env -> GEMINI_API_KEY -> GOOGLE_API_KEY."""
    if custom_env:
        val = os.environ.get(custom_env, "").strip()
        if val:
            return val, custom_env

    val_gemini = os.environ.get(DEFAULT_API_KEY_ENV, "").strip()
    if val_gemini:
        return val_gemini, DEFAULT_API_KEY_ENV

    val_google = os.environ.get(FALLBACK_API_KEY_ENV, "").strip()
    if val_google:
        return val_google, FALLBACK_API_KEY_ENV

    target_env = custom_env or DEFAULT_API_KEY_ENV
    return None, target_env


class GeminiClient(LLMClient):
    """Google Gemini official SDK client wrapper."""

    def __init__(self, cfg: LLMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tiers = resolve_provider_tiers(
            cfg.tiers,
            options_type=GeminiTierOptions,
            defaults=_default_tiers(),
        )
        self._client: Any = None
        self._client_lock = threading.Lock()

    def validate_credentials(self) -> None:
        """Validate Gemini API key configuration."""
        api_key, target_env = get_api_key_from_env(self.cfg.api_key_env)
        if not api_key:
            raise RuntimeError(
                f"Environment variable {target_env} (or {FALLBACK_API_KEY_ENV}) is not set"
            )

    def _ensure_client(self) -> Any:
        """Lazily create and validate google.genai.Client instance."""
        with self._client_lock:
            if self._client is None:
                try:
                    from google import genai
                except ImportError as error:
                    raise RuntimeError(
                        "google-genai SDK is required: pip install google-genai (or run uv add google-genai)"
                    ) from error

                self.validate_credentials()
                api_key, _ = get_api_key_from_env(self.cfg.api_key_env)

                kwargs: dict[str, Any] = {
                    "api_key": api_key,
                    "http_options": {"timeout": self.cfg.timeout * 1000},
                }
                if self.cfg.base_url:
                    kwargs["http_options"].update(
                        {"api_option": "REST", "base_url": self.cfg.base_url}
                    )

                self._client = genai.Client(**kwargs)
        return self._client

    def complete(
        self,
        messages: Messages,
        *,
        tier: str = "strong",
        json_mode: bool = False,
        max_tokens: int | None = None,
        stage: str | None = None,
    ) -> str:
        """Call Gemini model with retry support, JSON mode, and usage attribution."""
        tier_config: ResolvedTier[GeminiTierOptions] = resolve_tier(self.tiers, tier)
        client = self._ensure_client()

        system_instruction, contents = convert_messages_to_gemini(messages)

        config_kwargs: dict[str, Any] = {}
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction

        if json_mode:
            config_kwargs["response_mime_type"] = "application/json"

        effective_max_tokens = max_tokens or tier_config.options.max_output_tokens
        if effective_max_tokens is not None:
            config_kwargs["max_output_tokens"] = effective_max_tokens

        if tier_config.options.temperature is not None:
            config_kwargs["temperature"] = tier_config.options.temperature

        if (
            tier_config.options.thinking_level is not None
            or tier_config.options.thinking_budget is not None
        ):
            try:
                from google.genai import types

                thinking_kwargs: dict[str, Any] = {}
                if tier_config.options.thinking_level is not None:
                    thinking_kwargs["thinking_level"] = tier_config.options.thinking_level
                if tier_config.options.thinking_budget is not None:
                    thinking_kwargs["thinking_budget"] = tier_config.options.thinking_budget
                config_kwargs["thinking_config"] = types.ThinkingConfig(**thinking_kwargs)
            except (ImportError, AttributeError):  # pragma: no cover
                pass

        if tier_config.options.extra_body:
            config_kwargs.update(tier_config.options.extra_body)

        reporter = RetryReporter(
            provider="Gemini",
            tier=tier,
            stage=stage,
            max_attempts=max(1, self.cfg.max_retries + 1),
            emit=self._emit_event,
        )

        @provider_retry(self.cfg.max_retries, reporter)
        def _call() -> str:
            response = client.models.generate_content(
                model=tier_config.model,
                contents=contents,
                config=config_kwargs,
            )

            sample = extract_gemini_usage(getattr(response, "usage_metadata", None))
            self.usage.record(tier, sample, stage)

            candidates = getattr(response, "candidates", None)
            if not candidates:
                raise RuntimeError("Gemini API returned no candidate results (candidates is empty)")

            candidate = candidates[0]
            finish_reason = str(getattr(candidate, "finish_reason", ""))
            if "SAFETY" in finish_reason.upper() or "BLOCK" in finish_reason.upper():
                raise RuntimeError(
                    f"Gemini API response was blocked by safety filters (finish_reason={finish_reason})"
                )

            text = getattr(response, "text", None)
            if not isinstance(text, str):
                # 尝试从 parts 读取
                content = getattr(candidate, "content", None)
                parts = getattr(content, "parts", []) if content else []
                parts_text = [
                    str(getattr(p, "text", ""))
                    for p in parts
                    if getattr(p, "text", None) is not None
                ]
                text = "".join(parts_text) if parts_text else ""

            return text or ""

        return _call()

    def complete_json(
        self,
        messages: Messages,
        *,
        tier: str = "strong",
        max_tokens: int | None = None,
        stage: str | None = None,
    ) -> Any:
        """请求 Gemini 输出 JSON 并使用 parse_json_loose 容错解析。"""
        text = self.complete(
            messages,
            tier=tier,
            json_mode=True,
            max_tokens=max_tokens,
            stage=stage,
        )
        return parse_json_loose(text)
