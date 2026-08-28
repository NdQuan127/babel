"""Programmable mock provider for offline tests and simulations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..base import LLMClient, Messages


class FakeClient(LLMClient):
    """Programmable offline client for testing."""

    def __init__(
        self,
        handler: Callable[[Messages, str, bool], str] | None = None,
    ) -> None:
        """Initialize fake client with optional response handler and call log."""
        super().__init__()
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        messages: Messages,
        *,
        tier: str = "strong",
        json_mode: bool = False,
        max_tokens: int | None = None,
        stage: str | None = None,
    ) -> str:
        """Log call parameters and return handler result or minimal default."""
        self.calls.append(
            {
                "messages": [dict(message) for message in messages],
                "tier": tier,
                "json_mode": json_mode,
                "max_tokens": max_tokens,
                "stage": stage,
            }
        )
        if self.handler is not None:
            return self.handler(messages, tier, json_mode)
        return "[]" if json_mode else ""
