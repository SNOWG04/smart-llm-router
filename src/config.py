"""Centralized configuration, model pricing catalog, and provider presets."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DEFAULT_MODEL_DIR = ARTIFACTS_DIR / "distilbert-router"


@dataclass(frozen=True)
class ModelSpec:
    """Metadata, pricing (USD per 1M tokens), and latency profile for an LLM."""

    model_id: str
    display_name: str
    tier: Literal["fast", "strong"]
    provider: str
    input_cost_per_1m: float
    output_cost_per_1m: float
    typical_ttft_ms: float
    typical_tokens_per_sec: float
    param_hint: str

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Compute USD cost for a single completion."""
        return (
            (input_tokens / 1_000_000.0) * self.input_cost_per_1m
            + (output_tokens / 1_000_000.0) * self.output_cost_per_1m
        )


# Realistic pricing & speed catalog across providers and tiers
MODEL_CATALOG: Dict[str, ModelSpec] = {
    # Demo / Simulated open-vs-frontier models (default when no API key is set)
    "qwen2.5-3b-fast": ModelSpec(
        model_id="qwen2.5-3b-fast",
        display_name="Qwen-2.5-3B / Gemma-4B (Fast Open Tier)",
        tier="fast",
        provider="demo",
        input_cost_per_1m=0.06,
        output_cost_per_1m=0.18,
        typical_ttft_ms=110.0,
        typical_tokens_per_sec=145.0,
        param_hint="3B–4B active",
    ),
    "frontier-reasoning-70b+": ModelSpec(
        model_id="frontier-reasoning-70b+",
        display_name="Frontier Reasoning LLM (Strong Tier)",
        tier="strong",
        provider="demo",
        input_cost_per_1m=2.50,
        output_cost_per_1m=10.00,
        typical_ttft_ms=620.0,
        typical_tokens_per_sec=48.0,
        param_hint="Frontier-class",
    ),
    # Gemini API (Current Google GenAI Interactions API models)
    "gemini-3.5-flash-lite": ModelSpec(
        model_id="gemini-3.5-flash-lite",
        display_name="Gemini 3.5 Flash-Lite",
        tier="fast",
        provider="gemini",
        input_cost_per_1m=0.075,
        output_cost_per_1m=0.30,
        typical_ttft_ms=140.0,
        typical_tokens_per_sec=160.0,
        param_hint="Lightweight",
    ),
    "gemma-4-26b-a4b-it": ModelSpec(
        model_id="gemma-4-26b-a4b-it",
        display_name="Gemma 4 26B-A4B (4B Active MoE)",
        tier="fast",
        provider="gemini",
        input_cost_per_1m=0.06,
        output_cost_per_1m=0.20,
        typical_ttft_ms=130.0,
        typical_tokens_per_sec=150.0,
        param_hint="4B active MoE",
    ),
    "gemini-4-hydrogen": ModelSpec(
        model_id="gemini-4-hydrogen",
        display_name="Gemini 4 Hydrogen",
        tier="strong",
        provider="gemini",
        input_cost_per_1m=1.25,
        output_cost_per_1m=5.00,
        typical_ttft_ms=420.0,
        typical_tokens_per_sec=70.0,
        param_hint="Balanced Frontier",
    ),
    "gemini-4-neon": ModelSpec(
        model_id="gemini-4-neon",
        display_name="Gemini 4 Neon",
        tier="strong",
        provider="gemini",
        input_cost_per_1m=2.50,
        output_cost_per_1m=10.00,
        typical_ttft_ms=550.0,
        typical_tokens_per_sec=55.0,
        param_hint="Frontier Reasoning",
    ),
    # OpenAI
    "gpt-4o-mini": ModelSpec(
        model_id="gpt-4o-mini",
        display_name="GPT-4o Mini",
        tier="fast",
        provider="openai",
        input_cost_per_1m=0.15,
        output_cost_per_1m=0.60,
        typical_ttft_ms=180.0,
        typical_tokens_per_sec=110.0,
        param_hint="Small",
    ),
    "gpt-4o": ModelSpec(
        model_id="gpt-4o",
        display_name="GPT-4o",
        tier="strong",
        provider="openai",
        input_cost_per_1m=2.50,
        output_cost_per_1m=10.00,
        typical_ttft_ms=550.0,
        typical_tokens_per_sec=55.0,
        param_hint="Frontier",
    ),
    # Groq (OpenAI-compatible)
    "llama-3.1-8b-instant": ModelSpec(
        model_id="llama-3.1-8b-instant",
        display_name="Llama 3.1 8B Instant (Groq)",
        tier="fast",
        provider="groq",
        input_cost_per_1m=0.05,
        output_cost_per_1m=0.08,
        typical_ttft_ms=90.0,
        typical_tokens_per_sec=280.0,
        param_hint="8B",
    ),
    "llama-3.3-70b-versatile": ModelSpec(
        model_id="llama-3.3-70b-versatile",
        display_name="Llama 3.3 70B Versatile (Groq)",
        tier="strong",
        provider="groq",
        input_cost_per_1m=0.59,
        output_cost_per_1m=0.79,
        typical_ttft_ms=260.0,
        typical_tokens_per_sec=120.0,
        param_hint="70B",
    ),
    # OpenRouter (OpenAI-compatible)
    "google/gemma-3-4b-it": ModelSpec(
        model_id="google/gemma-3-4b-it",
        display_name="Gemma 3 4B IT (OpenRouter)",
        tier="fast",
        provider="openrouter",
        input_cost_per_1m=0.05,
        output_cost_per_1m=0.15,
        typical_ttft_ms=160.0,
        typical_tokens_per_sec=130.0,
        param_hint="4B",
    ),
    "anthropic/claude-3.7-sonnet": ModelSpec(
        model_id="anthropic/claude-3.7-sonnet",
        display_name="Claude 3.7 Sonnet (OpenRouter)",
        tier="strong",
        provider="openrouter",
        input_cost_per_1m=3.00,
        output_cost_per_1m=15.00,
        typical_ttft_ms=650.0,
        typical_tokens_per_sec=52.0,
        param_hint="Frontier",
    ),
    # Local Ollama
    "qwen2.5:3b": ModelSpec(
        model_id="qwen2.5:3b",
        display_name="Qwen 2.5 3B (Local Ollama)",
        tier="fast",
        provider="ollama",
        input_cost_per_1m=0.02,  # amortized local compute cost estimate
        output_cost_per_1m=0.04,
        typical_ttft_ms=150.0,
        typical_tokens_per_sec=45.0,
        param_hint="3B local",
    ),
}


def get_model_spec(model_id: str, tier: Literal["fast", "strong"] = "fast", provider: str = "custom") -> ModelSpec:
    """Return a ModelSpec from catalog or a sensible fallback."""
    if model_id in MODEL_CATALOG:
        return MODEL_CATALOG[model_id]
    if tier == "fast":
        return ModelSpec(
            model_id=model_id,
            display_name=model_id,
            tier="fast",
            provider=provider,
            input_cost_per_1m=0.08,
            output_cost_per_1m=0.25,
            typical_ttft_ms=150.0,
            typical_tokens_per_sec=130.0,
            param_hint="Small",
        )
    return ModelSpec(
        model_id=model_id,
        display_name=model_id,
        tier="strong",
        provider=provider,
        input_cost_per_1m=2.50,
        output_cost_per_1m=10.00,
        typical_ttft_ms=550.0,
        typical_tokens_per_sec=50.0,
        param_hint="Frontier",
    )


class RouterSettings(BaseSettings):
    """Runtime settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    router_provider: str = Field(default="auto", alias="ROUTER_PROVIDER")
    router_complexity_threshold: float = Field(default=0.55, alias="ROUTER_COMPLEXITY_THRESHOLD")
    router_model_dir: str = Field(default=str(DEFAULT_MODEL_DIR), alias="ROUTER_MODEL_DIR")

    # Gemini
    gemini_api_key: Optional[str] = Field(default=None, alias="GEMINI_API_KEY")
    gemini_fast_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_FAST_MODEL")
    gemini_strong_model: str = Field(default="gemini-4-neon", alias="GEMINI_STRONG_MODEL")

    # OpenAI
    openai_api_key: Optional[str] = Field(default=None, alias="OPENAI_API_KEY")
    openai_fast_model: str = Field(default="gpt-4o-mini", alias="OPENAI_FAST_MODEL")
    openai_strong_model: str = Field(default="gpt-4o", alias="OPENAI_STRONG_MODEL")

    # Groq
    groq_api_key: Optional[str] = Field(default=None, alias="GROQ_API_KEY")
    groq_fast_model: str = Field(default="llama-3.1-8b-instant", alias="GROQ_FAST_MODEL")
    groq_strong_model: str = Field(default="llama-3.3-70b-versatile", alias="GROQ_STRONG_MODEL")

    # OpenRouter
    openrouter_api_key: Optional[str] = Field(default=None, alias="OPENROUTER_API_KEY")
    openrouter_fast_model: str = Field(default="google/gemma-3-4b-it", alias="OPENROUTER_FAST_MODEL")
    openrouter_strong_model: str = Field(default="anthropic/claude-3.7-sonnet", alias="OPENROUTER_STRONG_MODEL")

    # Ollama
    ollama_base_url: str = Field(default="http://localhost:11434/v1", alias="OLLAMA_BASE_URL")
    ollama_fast_model: str = Field(default="qwen2.5:3b", alias="OLLAMA_FAST_MODEL")

    # Server
    gateway_host: str = Field(default="127.0.0.1", alias="GATEWAY_HOST")
    gateway_port: int = Field(default=8000, alias="GATEWAY_PORT")

    def resolve_provider(self) -> str:
        """Select active provider based on explicit setting or available API keys."""
        choice = self.router_provider.lower().strip()
        if choice != "auto":
            return choice
        if self.gemini_api_key or os.getenv("GOOGLE_API_KEY"):
            return "gemini"
        if self.openai_api_key:
            return "openai"
        if self.groq_api_key:
            return "groq"
        if self.openrouter_api_key:
            return "openrouter"
        return "demo"

    def resolve_model_dir(self) -> Path:
        p = Path(self.router_model_dir)
        return p if p.is_absolute() else PROJECT_ROOT / p


def load_settings() -> RouterSettings:
    """Create a fresh settings instance."""
    return RouterSettings()
