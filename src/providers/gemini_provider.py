"""Google Gemini provider built on the official google-genai Interactions API."""

from __future__ import annotations

import os
import time
from typing import Optional

from src.config import ModelSpec, get_model_spec
from src.providers.base import BaseLLMProvider, LLMResponse, Tier


class GeminiProvider(BaseLLMProvider):
    """Calls Gemini models via `google.genai.Client().interactions.create`."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: Optional[str] = None,
        fast_model: str = "gemini-3.5-flash-lite",
        strong_model: str = "gemini-4-neon",
    ) -> None:
        resolved_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not resolved_key:
            raise ValueError("GeminiProvider requires GEMINI_API_KEY or GOOGLE_API_KEY.")

        from google import genai

        self.client = genai.Client(api_key=resolved_key)
        self.fast_spec = get_model_spec(fast_model, tier="fast", provider="gemini")
        self.strong_spec = get_model_spec(strong_model, tier="strong", provider="gemini")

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
        kwargs: dict = {
            "model": spec.model_id,
            "input": prompt,
            "generation_config": {
                "temperature": temperature,
                "max_output_tokens": max_tokens,
            },
            "store": False,
        }
        if system_prompt:
            kwargs["system_instruction"] = system_prompt

        start = time.perf_counter()
        interaction = self.client.interactions.create(**kwargs)
        latency_ms = (time.perf_counter() - start) * 1000.0

        text = interaction.output_text or ""
        usage = getattr(interaction, "usage", None)
        input_tokens = int(getattr(usage, "total_input_tokens", None) or max(1, int(len(prompt.split()) * 1.35)))
        output_tokens = int(getattr(usage, "total_output_tokens", None) or max(1, int(len(text.split()) * 1.35)))
        total_tokens = int(getattr(usage, "total_tokens", None) or (input_tokens + output_tokens))

        cost_usd = spec.estimate_cost(input_tokens, output_tokens)
        return LLMResponse(
            text=text.strip(),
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
