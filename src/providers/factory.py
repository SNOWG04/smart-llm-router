"""Provider factory supporting Demo, Gemini, OpenAI, Groq, OpenRouter, and Ollama Hybrid."""

from __future__ import annotations

import logging
from typing import Optional

from src.config import RouterSettings, load_settings
from src.providers.base import BaseLLMProvider
from src.providers.demo_provider import DemoLLMProvider
from src.providers.gemini_provider import GeminiProvider
from src.providers.openai_compat import HybridOllamaProvider, OpenAICompatibleProvider

logger = logging.getLogger(__name__)


def build_provider(
    settings: Optional[RouterSettings] = None,
    provider_override: Optional[str] = None,
    api_key_override: Optional[str] = None,
    fast_model_override: Optional[str] = None,
    strong_model_override: Optional[str] = None,
) -> BaseLLMProvider:
    """Instantiate the configured multi-tier LLM provider with graceful fallback to Demo mode."""
    cfg = settings or load_settings()
    selected = (provider_override or cfg.resolve_provider()).lower().strip()

    try:
        if selected == "gemini":
            return GeminiProvider(
                api_key=api_key_override or cfg.gemini_api_key,
                fast_model=fast_model_override or cfg.gemini_fast_model,
                strong_model=strong_model_override or cfg.gemini_strong_model,
            )

        if selected == "openai":
            return OpenAICompatibleProvider(
                provider_name="openai",
                api_key=api_key_override or cfg.openai_api_key or "",
                fast_model=fast_model_override or cfg.openai_fast_model,
                strong_model=strong_model_override or cfg.openai_strong_model,
            )

        if selected == "groq":
            return OpenAICompatibleProvider(
                provider_name="groq",
                api_key=api_key_override or cfg.groq_api_key or "",
                fast_model=fast_model_override or cfg.groq_fast_model,
                strong_model=strong_model_override or cfg.groq_strong_model,
                base_url="https://api.groq.com/openai/v1",
            )

        if selected == "openrouter":
            return OpenAICompatibleProvider(
                provider_name="openrouter",
                api_key=api_key_override or cfg.openrouter_api_key or "",
                fast_model=fast_model_override or cfg.openrouter_fast_model,
                strong_model=strong_model_override or cfg.openrouter_strong_model,
                base_url="https://openrouter.ai/api/v1",
                extra_headers={"X-Title": "Smart LLM Router"},
            )

        if selected == "ollama":
            # Use Gemini/OpenAI if key available for strong tier, else Demo strong tier
            strong_prov: BaseLLMProvider
            if cfg.gemini_api_key:
                strong_prov = GeminiProvider(
                    api_key=cfg.gemini_api_key,
                    fast_model=cfg.gemini_fast_model,
                    strong_model=strong_model_override or cfg.gemini_strong_model,
                )
            elif cfg.openai_api_key:
                strong_prov = OpenAICompatibleProvider(
                    provider_name="openai",
                    api_key=cfg.openai_api_key,
                    fast_model=cfg.openai_fast_model,
                    strong_model=strong_model_override or cfg.openai_strong_model,
                )
            else:
                strong_prov = DemoLLMProvider()
            return HybridOllamaProvider(
                ollama_base_url=cfg.ollama_base_url,
                ollama_fast_model=fast_model_override or cfg.ollama_fast_model,
                strong_provider=strong_prov,
            )
    except Exception as exc:
        logger.warning("Could not initialize provider '%s' (%s); falling back to Demo mode.", selected, exc)

    return DemoLLMProvider()
