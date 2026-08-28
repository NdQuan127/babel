"""Factory to build built-in LLM providers from config."""

from __future__ import annotations

from ..config import Config
from .base import LLMClient


def build_client(config: Config) -> LLMClient:
    """Lazily import and construct the appropriate LLM provider client."""
    provider = config.llm.provider.strip().lower().replace("_", "-")
    if provider == "deepseek":
        from .providers.deepseek import DeepSeekClient

        return DeepSeekClient(config.llm)
    if provider == "openai":
        from .providers.openai import OpenAIClient

        return OpenAIClient(config.llm)
    if provider == "openrouter":
        from .providers.openrouter import OpenRouterClient

        return OpenRouterClient(config.llm)
    if provider == "openai-compatible":
        from .providers.openai_compatible import OpenAICompatibleClient

        return OpenAICompatibleClient(config.llm)
    if provider == "ollama":
        from .providers.ollama import OllamaClient

        return OllamaClient(config.llm)
    if provider == "vllm":
        from .providers.vllm import VLLMClient

        return VLLMClient(config.llm)
    if provider in ("gemini", "google"):
        from .providers.gemini import GeminiClient

        return GeminiClient(config.llm)
    if provider in ("meta", "meta-ai"):
        from .providers.meta import MetaClient

        return MetaClient(config.llm)
    if provider == "fake":
        from .providers.fake import FakeClient

        return FakeClient()
    raise ValueError(
        f"Unknown provider: {provider} "
        "(supported: deepseek / openai / openrouter / openai-compatible / "
        "ollama / vllm / gemini / meta / fake)"
    )
