"""vLLM local OpenAI-compatible API provider client."""

from ...config import LLMConfig
from .openai_compatible import OpenAICompatibleClient

DEFAULT_BASE_URL = "http://localhost:8000/v1"


class VLLMClient(OpenAICompatibleClient):
    def __init__(self, cfg: LLMConfig):
        """Initialize vLLM client with local default URL and keyless access."""
        super().__init__(
            cfg,
            provider_name="vLLM",
            default_base_url=DEFAULT_BASE_URL,
            requires_api_key=False,
        )
