"""OpenAI-compatible provider supporting OpenAI, Groq, OpenRouter, and Local Ollama."""

from __future__ import annotations

import time
from typing import Optional

from src.config import ModelSpec, get_model_spec
from src.providers.base import BaseLLMProvider, LLMResponse, Tier


class OpenAICompatibleProvider(BaseLLMProvider):
    """Unified client for any OpenAI Chat Completions API endpoint."""

    def __init__(
        self,
        provider_name: str,
        api_key: str,
        fast_model: str,
        strong_model: str,
        base_url: Optional[str] = None,
        extra_headers: Optional[dict] = None,
    ) -> None:
        if not api_key:
            raise ValueError(f"{provider_name} provider requires an API key.")

        from openai import OpenAI

        self.provider_name = provider_name
        client_kwargs: dict = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        if extra_headers:
            client_kwargs["default_headers"] = extra_headers

        self.client = OpenAI(**client_kwargs)
        self.fast_spec = get_model_spec(fast_model, tier="fast", provider=provider_name)
        self.strong_spec = get_model_spec(strong_model, tier="strong", provider=provider_name)

    def get_tier_spec(self, tier: Tier) -> ModelSpec:
        return self.fast_spec if tier == "fast" else self.strong_spec

    def generate(
        self,
        prompt: str,
        tier: Tier,
        system_prompt: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 512,
        simulate_latency: bool = True,
    ) -> LLMResponse:
        spec = self.get_tier_spec(tier)
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        start = time.perf_counter()
        completion = self.client.chat.completions.create(
            model=spec.model_id,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        latency_ms = (time.perf_counter() - start) * 1000.0

        text = (completion.choices[0].message.content or "").strip() if completion.choices else ""
        usage = completion.usage
        input_tokens = int(getattr(usage, "prompt_tokens", None) or max(1, int(len(prompt.split()) * 1.35)))
        output_tokens = int(getattr(usage, "completion_tokens", None) or max(1, int(len(text.split()) * 1.35)))
        total_tokens = int(getattr(usage, "total_tokens", None) or (input_tokens + output_tokens))

        cost_usd = spec.estimate_cost(input_tokens, output_tokens)
        return LLMResponse(
            text=text,
            model_id=spec.model_id,
            display_name=spec.display_name,
            provider=self.provider_name,
            tier=tier,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            latency_ms=round(latency_ms, 2),
            cost_usd=round(cost_usd, 7),
            is_simulated=False,
        )


class HybridOllamaProvider(BaseLLMProvider):
    """Routes Fast queries to a local Ollama open model and Strong queries to a cloud provider."""

    provider_name = "ollama_hybrid"

    def __init__(
        self,
        ollama_base_url: str,
        ollama_fast_model: str,
        strong_provider: BaseLLMProvider,
    ) -> None:
        self.fast_provider = OpenAICompatibleProvider(
            provider_name="ollama",
            api_key="ollama",
            fast_model=ollama_fast_model,
            strong_model=ollama_fast_model,
            base_url=ollama_base_url,
        )
        self.strong_provider = strong_provider

    def get_tier_spec(self, tier: Tier) -> ModelSpec:
        if tier == "fast":
            return self.fast_provider.get_tier_spec("fast")
        return self.strong_provider.get_tier_spec("strong")

    def generate(
        self,
        prompt: str,
        tier: Tier,
        system_prompt: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 512,
        simulate_latency: bool = True,
    ) -> LLMResponse:
        if tier == "fast":
            return self.fast_provider.generate(
                prompt=prompt,
                tier="fast",
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                simulate_latency=simulate_latency,
            )
        return self.strong_provider.generate(
            prompt=prompt,
            tier="strong",
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            simulate_latency=simulate_latency,
        )
