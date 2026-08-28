"""Meta AI / Muse API provider implementation."""

from __future__ import annotations

import os
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field

from ...config import LLMConfig
from ..base import LLMClient, Messages
from ..retrying import RetryReporter, provider_retry
from ..tiers import resolve_tier
from ..usage import UsageSample, make_usage_sample
from ._openai_compatible import ResolvedTier, resolve_provider_tiers

DEFAULT_BASE_URL = "https://api.meta.ai/v1/responses"
DEFAULT_API_KEY_ENV = "MODEL_API_KEY"
FALLBACK_API_KEY_ENV = "META_API_KEY"


class MetaTierOptions(BaseModel):
    """Meta tier request options."""

    model_config = ConfigDict(extra="forbid")

    temperature: float | None = None
    extra_body: dict[str, Any] = Field(default_factory=dict)


def _default_tiers() -> dict[str, ResolvedTier[MetaTierOptions]]:
    """Return default strong, cheap, and fast tier configurations for Meta."""
    return {
        "strong": ResolvedTier(
            model="muse-spark-1.2",
            options=MetaTierOptions(),
        ),
        "cheap": ResolvedTier(
            model="muse-spark-1.2",
            options=MetaTierOptions(),
        ),
        "fast": ResolvedTier(
            model="muse-spark-1.2",
            options=MetaTierOptions(),
        ),
    }


def convert_messages_to_meta(messages: Messages) -> list[dict[str, Any]]:
    """Convert standard messages to Meta API input format.

    Meta API standard roles are 'user' and 'assistant'. System prompts are merged
    into the first user message to ensure model adheres to formatting and instructions.
    """
    system_parts: list[str] = []
    other_msgs: list[tuple[str, str]] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "") or ""
        if role == "system":
            system_parts.append(content)
        else:
            other_msgs.append((role, content))

    system_prefix = "\n\n".join(system_parts).strip()
    meta_input: list[dict[str, Any]] = []

    if not other_msgs:
        if system_prefix:
            meta_input.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": system_prefix,
                        }
                    ],
                }
            )
        return meta_input

    for i, (role, content) in enumerate(other_msgs):
        if i == 0 and system_prefix:
            combined = f"{system_prefix}\n\n{content}"
        else:
            combined = content
        api_role = "assistant" if role in ("assistant", "model") else "user"
        meta_input.append(
            {
                "role": api_role,
                "content": [
                    {
                        "type": "input_text",
                        "text": combined,
                    }
                ],
            }
        )
    return meta_input


def extract_meta_text(data: Any) -> str:
    """Extract assistant response text from Meta API response payload."""
    if isinstance(data, dict):
        output_val = data.get("output")
        if isinstance(output_val, list):
            # Responses API output can begin with a reasoning item. Only message
            # output text is the model's answer; stringifying the reasoning item
            # makes valid later output invisible to callers.
            for item in output_val:
                if not isinstance(item, dict) or item.get("type") == "reasoning":
                    continue
                content = item.get("content")
                if isinstance(content, list):
                    for part in content:
                        if (
                            isinstance(part, dict)
                            and part.get("type") == "output_text"
                            and isinstance(part.get("text"), str)
                        ):
                            return part["text"]
                if item.get("type") == "output_text" and isinstance(item.get("text"), str):
                    return item["text"]

            # Backward compatibility for Responses-like payloads without type tags.
            for item in output_val:
                if not isinstance(item, dict) or item.get("type") == "reasoning":
                    continue
                content = item.get("content")
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and isinstance(part.get("text"), str):
                            return part["text"]
                if isinstance(item.get("text"), str):
                    return item["text"]
        if isinstance(output_val, str):
            return output_val
        if "choices" in data and isinstance(data["choices"], list) and data["choices"]:
            first_choice = data["choices"][0]
            if isinstance(first_choice, dict):
                msg = first_choice.get("message")
                if isinstance(msg, dict) and "content" in msg:
                    return str(msg["content"])
        if "text" in data:
            return str(data["text"])
        if "response" in data:
            return str(data["response"])
    return str(data)


def extract_meta_usage(data: Any) -> UsageSample | None:
    """Extract token usage details from Meta API response payload."""
    if not isinstance(data, dict):
        return None
    usage_info = data.get("usage")
    if not usage_info:
        return None
    if isinstance(usage_info, dict):
        usage_copy = dict(usage_info)
        if "prompt_tokens" not in usage_copy and "input_tokens" in usage_copy:
            usage_copy["prompt_tokens"] = usage_copy["input_tokens"]
        if "completion_tokens" not in usage_copy and "output_tokens" in usage_copy:
            usage_copy["completion_tokens"] = usage_copy["output_tokens"]
        return make_usage_sample(usage_copy)
    return make_usage_sample(usage_info)


def get_api_key_from_env(custom_env: str | None = None) -> tuple[str | None, str]:
    """Retrieve API key by checking configured env and fallback env."""
    target_env = custom_env or DEFAULT_API_KEY_ENV
    val = os.environ.get(target_env, "").strip()
    if val:
        return val, target_env

    val_fallback = os.environ.get(FALLBACK_API_KEY_ENV, "").strip()
    if val_fallback:
        return val_fallback, FALLBACK_API_KEY_ENV

    return None, target_env


class MetaClient(LLMClient):
    """Meta AI / Muse API client wrapper."""

    def __init__(self, cfg: LLMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tiers = resolve_provider_tiers(
            cfg.tiers,
            options_type=MetaTierOptions,
            defaults=_default_tiers(),
        )
        self._http = httpx.Client(timeout=cfg.timeout)

    def close(self) -> None:
        """Release the shared HTTP client."""
        self._http.close()

    def validate_credentials(self) -> None:
        """Validate that the Meta API key is set in environment."""
        api_key, target_env = get_api_key_from_env(self.cfg.api_key_env)
        if not api_key:
            raise RuntimeError(
                f"Missing Meta API Key: set environment variable {target_env} "
                f"(or {FALLBACK_API_KEY_ENV})"
            )

    def complete(
        self,
        messages: Messages,
        *,
        tier: str = "strong",
        json_mode: bool = False,
        max_tokens: int | None = None,
        stage: str | None = None,
    ) -> str:
        """Call Meta API with retry mechanism and usage tracking."""
        tier_config: ResolvedTier[MetaTierOptions] = resolve_tier(self.tiers, tier)
        api_key, _ = get_api_key_from_env(self.cfg.api_key_env)
        if not api_key:
            self.validate_credentials()

        url = self.cfg.base_url or DEFAULT_BASE_URL
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        payload: dict[str, Any] = {
            "model": tier_config.model,
            "input": convert_messages_to_meta(messages),
            "stream": False,
        }
        if tier_config.options.temperature is not None:
            payload["temperature"] = tier_config.options.temperature
        if tier_config.options.extra_body:
            payload.update(tier_config.options.extra_body)

        reporter = RetryReporter(
            "meta",
            tier,
            stage,
            self.cfg.max_retries + 1,
            self._emit_event,
        )

        @provider_retry(self.cfg.max_retries, reporter)
        def _call_api() -> str:
            resp = self._http.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            text = extract_meta_text(data)
            sample = extract_meta_usage(data)
            self.usage.record(tier, sample, stage=stage)
            return text

        return _call_api()
