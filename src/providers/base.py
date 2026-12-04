"""Unified provider interface and LLM response schema."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Dict, Literal, Optional

from src.config import ModelSpec

Tier = Literal["fast", "strong"]


@dataclass
class LLMResponse:
    """Standardized response returned by every LLM backend provider."""

    text: str
    model_id: str
    display_name: str
    provider: str
    tier: Tier
    input_tokens: int
    output_tokens: int
    total_tokens: int
    latency_ms: float
    cost_usd: float
    is_simulated: bool = False
    quality_score_est: Optional[float] = None

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class BaseLLMProvider(ABC):
    """Abstract base class for two-tier (fast vs. strong) LLM providers."""

    provider_name: str = "base"

    @abstractmethod
    def get_tier_spec(self, tier: Tier) -> ModelSpec:
        """Return the ModelSpec configured for the given tier."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        tier: Tier,
        system_prompt: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 512,
        simulate_latency: bool = True,
    ) -> LLMResponse:
        """Execute a completion against the requested tier ('fast' or 'strong')."""
