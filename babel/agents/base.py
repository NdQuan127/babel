"""Base Agent class: client/config/src/tgt initialization and LLM helper methods."""

from __future__ import annotations

from typing import Any

from ..config import Config
from ..llm.base import LLMClient

_RAISE = object()  # Sentinel: re-raise exceptions when default is not provided


class Agent:
    def __init__(self, client: LLMClient, config: Config):
        """Store client, config, and cache source/target language codes."""
        self.client = client
        self.config = config
        self.src = config.source_lang
        self.tgt = config.target_lang

    def _ask_json(
        self,
        system: str,
        user: str,
        *,
        tier: str,
        key: str | None = None,
        default: Any = _RAISE,
        max_tokens: int | None = None,
    ) -> Any:
        """Call complete_json with system and user prompts.

        Returns default on exception if provided; otherwise raises.
        If key is specified, extracts data[key] from dict result.
        """
        try:
            data = self.client.complete_json(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                tier=tier,
                max_tokens=max_tokens,
                stage=type(self).__name__,
            )
        except Exception:
            if default is _RAISE:
                raise
            return default
        if key is None:
            return data
        fb = None if default is _RAISE else default
        if isinstance(data, dict):
            return data.get(key, fb)
        return data if data else fb

    def _ask_text(
        self,
        system: str,
        user: str,
        *,
        tier: str,
        default: str = "",
        max_tokens: int | None = None,
    ) -> str:
        """Call complete for plain text and strip; returns default on exception."""
        try:
            return (
                self.client.complete(
                    [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    tier=tier,
                    max_tokens=max_tokens,
                    stage=type(self).__name__,
                )
                or ""
            ).strip()
        except Exception:
            return default

    @staticmethod
    def dict_items(items: Any) -> list[dict]:
        """Filter out list items that are dicts (common model output sanitization)."""
        return [i for i in items or [] if isinstance(i, dict)]
