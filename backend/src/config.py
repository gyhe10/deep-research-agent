"""Configuration models for the deep research assistant."""

from __future__ import annotations

import os
from enum import Enum
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()


class SearchAPI(Enum):
    """Supported web search backends."""

    PERPLEXITY = "perplexity"
    TAVILY = "tavily"
    DUCKDUCKGO = "duckduckgo"
    SEARXNG = "searxng"
    ADVANCED = "advanced"


class Configuration(BaseModel):
    """Configuration options for the deep research assistant."""

    max_web_research_loops: int = Field(
        default=3,
        title="Research Depth",
        description="Number of research iterations to perform",
    )
    local_llm: str = Field(
        default="llama3.2",
        title="Local Model Name",
        description="Default model name when no explicit model is configured",
    )
    llm_provider: str = Field(
        default="ollama",
        title="LLM Provider",
        description="Provider identifier (ollama, lmstudio, or custom)",
    )
    search_api: SearchAPI = Field(
        default=SearchAPI.DUCKDUCKGO,
        title="Search API",
        description="Web search API to use",
    )
    enable_notes: bool = Field(
        default=True,
        title="Enable Notes",
        description="Whether to persist task progress as notes on disk",
    )
    notes_workspace: str = Field(
        default="./notes",
        title="Notes Workspace",
        description="Directory for persisting task notes",
    )
    fetch_full_page: bool = Field(
        default=True,
        title="Fetch Full Page",
        description="Include the full page content in search results",
    )
    strip_thinking_tokens: bool = Field(
        default=True,
        title="Strip Thinking Tokens",
        description="Whether to strip <think> tokens from model responses",
    )
    use_tool_calling: bool = Field(
        default=False,
        title="Use Tool Calling",
        description="Use native tool calling instead of JSON mode for structured output",
    )
    llm_api_key: str | None = Field(
        default=None,
        title="LLM API Key",
        description="API key for the LLM provider",
    )
    llm_base_url: str | None = Field(
        default=None,
        title="LLM Base URL",
        description="Base URL for OpenAI-compatible API endpoint",
    )
    llm_model_id: str | None = Field(
        default=None,
        title="LLM Model ID",
        description="Explicit model identifier for the LLM provider",
    )

    @classmethod
    def from_env(cls, overrides: dict[str, Any] | None = None) -> Configuration:
        """Create a configuration object using environment variables and overrides."""
        raw_values: dict[str, Any] = {}

        env_aliases = {
            "local_llm": os.getenv("LOCAL_LLM"),
            "llm_provider": os.getenv("LLM_PROVIDER"),
            "llm_api_key": os.getenv("LLM_API_KEY"),
            "llm_model_id": os.getenv("LLM_MODEL_ID"),
            "llm_base_url": os.getenv("LLM_BASE_URL"),
            "max_web_research_loops": os.getenv("MAX_WEB_RESEARCH_LOOPS"),
            "fetch_full_page": os.getenv("FETCH_FULL_PAGE"),
            "strip_thinking_tokens": os.getenv("STRIP_THINKING_TOKENS"),
            "use_tool_calling": os.getenv("USE_TOOL_CALLING"),
            "search_api": os.getenv("SEARCH_API"),
            "enable_notes": os.getenv("ENABLE_NOTES"),
            "notes_workspace": os.getenv("NOTES_WORKSPACE"),
        }

        for key, value in env_aliases.items():
            if value is not None:
                raw_values.setdefault(key, value)

        if overrides:
            for key, value in overrides.items():
                if value is not None:
                    raw_values[key] = value

        return cls(**raw_values)

    def resolved_model(self) -> str | None:
        """Best-effort resolution of the model identifier to use."""
        return self.llm_model_id or self.local_llm

    def resolve_llm_base_url(self) -> str | None:
        """Resolve the base URL, appending /v1 for Ollama if needed."""
        if self.llm_base_url:
            return self.llm_base_url

        provider = (self.llm_provider or "").strip().lower()
        if provider == "ollama":
            return "http://localhost:11434/v1"
        if provider == "lmstudio":
            return "http://localhost:1234/v1"

        return None

    def resolve_llm_api_key(self) -> str:
        """Resolve the API key, falling back to 'ollama' for local providers."""
        if self.llm_api_key:
            return self.llm_api_key

        provider = (self.llm_provider or "").strip().lower()
        if provider in {"ollama", "lmstudio"}:
            return "ollama"

        return "no-key"
