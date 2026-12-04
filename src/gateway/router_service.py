"""Core SmartRouterService uniting PyTorch difficulty classification, providers, and telemetry."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Literal, Optional

from src.config import RouterSettings, load_settings
from src.gateway.metrics import RequestMetric, TelemetryTracker
from src.providers.base import BaseLLMProvider, LLMResponse, Tier
from src.providers.factory import build_provider
from src.router_model.predictor import RouterPredictor, RoutingDecision


@dataclass
class RoutedCompletion:
    """Single completion produced via the Smart LLM Router."""

    decision: RoutingDecision
    response: LLMResponse
    total_latency_ms: float  # routing_latency_ms + llm latency_ms
    baseline_cost_usd: float
    baseline_latency_ms: float
    cost_savings_pct: float
    latency_speedup_x: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "decision": self.decision.to_dict(),
            "response": self.response.to_dict(),
            "total_latency_ms": self.total_latency_ms,
            "baseline_cost_usd": self.baseline_cost_usd,
            "baseline_latency_ms": self.baseline_latency_ms,
            "cost_savings_pct": self.cost_savings_pct,
            "latency_speedup_x": self.latency_speedup_x,
        }


@dataclass
class SideBySideComparison:
    """Direct side-by-side comparison: Smart Router vs. Always-Frontier baseline."""

    prompt: str
    decision: RoutingDecision
    routed_response: LLMResponse
    baseline_response: LLMResponse
    routed_total_latency_ms: float
    baseline_latency_ms: float
    cost_saved_usd: float
    cost_savings_pct: float
    latency_saved_ms: float
    latency_speedup_x: float
    reused_frontier_call: bool

    def to_dict(self) -> Dict[str, object]:
        return {
            "prompt": self.prompt,
            "decision": self.decision.to_dict(),
            "routed_response": self.routed_response.to_dict(),
            "baseline_response": self.baseline_response.to_dict(),
            "routed_total_latency_ms": self.routed_total_latency_ms,
            "baseline_latency_ms": self.baseline_latency_ms,
            "cost_saved_usd": self.cost_saved_usd,
            "cost_savings_pct": self.cost_savings_pct,
            "latency_saved_ms": self.latency_saved_ms,
            "latency_speedup_x": self.latency_speedup_x,
            "reused_frontier_call": self.reused_frontier_call,
        }


class SmartRouterService:
    """Orchestrates DistilBERT complexity routing, multi-provider inference, and telemetry."""

    def __init__(
        self,
        settings: Optional[RouterSettings] = None,
        predictor: Optional[RouterPredictor] = None,
        provider: Optional[BaseLLMProvider] = None,
        tracker: Optional[TelemetryTracker] = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.predictor = predictor or RouterPredictor(
            model_dir=self.settings.resolve_model_dir(),
            default_threshold=self.settings.router_complexity_threshold,
        )
        self.provider = provider or build_provider(self.settings)
        self.tracker = tracker or TelemetryTracker()

    def classify(self, prompt: str, threshold: Optional[float] = None) -> RoutingDecision:
        return self.predictor.predict(prompt, threshold=threshold)

    def _estimate_baseline_for_response(self, response: LLMResponse) -> tuple[float, float]:
        """Compute what Always-Frontier would have cost and taken for this prompt."""
        if response.tier == "strong":
            return response.cost_usd, response.latency_ms

        strong_spec = self.provider.get_tier_spec("strong")
        # Frontier models typically generate ~1.4x–1.7x more tokens on open prompts
        est_strong_out = max(response.output_tokens, int(response.output_tokens * 1.45))
        base_cost = strong_spec.estimate_cost(response.input_tokens, est_strong_out)
        base_latency = strong_spec.typical_ttft_ms + (est_strong_out / strong_spec.typical_tokens_per_sec) * 1000.0
        return round(base_cost, 7), round(base_latency, 2)

    def route_and_generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        threshold: Optional[float] = None,
        force_tier: Optional[Literal["fast", "strong"]] = None,
        temperature: float = 0.3,
        max_tokens: int = 512,
        simulate_latency: bool = True,
        record_telemetry: bool = True,
    ) -> RoutedCompletion:
        decision = self.predictor.predict(prompt, threshold=threshold)
        selected_tier: Tier = force_tier if force_tier in ("fast", "strong") else decision.tier

        response = self.provider.generate(
            prompt=prompt,
            tier=selected_tier,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            simulate_latency=simulate_latency,
        )

        total_latency_ms = round(decision.routing_latency_ms + response.latency_ms, 2)
        baseline_cost, baseline_latency = self._estimate_baseline_for_response(response)

        cost_savings_pct = (
            max(0.0, (baseline_cost - response.cost_usd) / baseline_cost * 100.0)
            if baseline_cost > 0
            else 0.0
        )
        speedup_x = baseline_latency / max(total_latency_ms, 1e-6)

        quality_est = response.quality_score_est
        if quality_est is None:
            quality_est = 0.995 if selected_tier == "strong" else (0.99 if decision.complexity_score < 0.5 else 0.78)

        if record_telemetry:
            self.tracker.record(
                RequestMetric(
                    timestamp=TelemetryTracker.now(),
                    prompt_preview=prompt[:90] + ("..." if len(prompt) > 90 else ""),
                    tier=selected_tier,
                    model_id=response.model_id,
                    complexity_score=decision.complexity_score,
                    routing_overhead_ms=decision.routing_latency_ms,
                    routed_latency_ms=total_latency_ms,
                    baseline_latency_ms=baseline_latency,
                    routed_cost_usd=response.cost_usd,
                    baseline_cost_usd=baseline_cost,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    quality_est=quality_est,
                )
            )

        return RoutedCompletion(
            decision=decision,
            response=response,
            total_latency_ms=total_latency_ms,
            baseline_cost_usd=baseline_cost,
            baseline_latency_ms=baseline_latency,
            cost_savings_pct=round(cost_savings_pct, 1),
            latency_speedup_x=round(speedup_x, 2),
        )

    def compare_side_by_side(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        threshold: Optional[float] = None,
        temperature: float = 0.3,
        max_tokens: int = 512,
        simulate_latency: bool = True,
        record_telemetry: bool = True,
    ) -> SideBySideComparison:
        """Run both the Smart Router and the Always-Frontier baseline on the same prompt."""
        decision = self.predictor.predict(prompt, threshold=threshold)

        routed_resp = self.provider.generate(
            prompt=prompt,
            tier=decision.tier,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            simulate_latency=simulate_latency,
        )

        # If router already chose the strong tier, reuse it instead of calling the frontier model twice
        if decision.tier == "strong":
            baseline_resp = routed_resp
            reused = True
        else:
            baseline_resp = self.provider.generate(
                prompt=prompt,
                tier="strong",
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                simulate_latency=simulate_latency,
            )
            reused = False

        routed_total_lat = round(decision.routing_latency_ms + routed_resp.latency_ms, 2)
        baseline_lat = round(baseline_resp.latency_ms, 2)

        cost_saved = max(0.0, baseline_resp.cost_usd - routed_resp.cost_usd)
        cost_savings_pct = (
            (cost_saved / baseline_resp.cost_usd) * 100.0 if baseline_resp.cost_usd > 0 else 0.0
        )
        lat_saved = baseline_lat - routed_total_lat
        speedup_x = baseline_lat / max(routed_total_lat, 1e-6)

        if record_telemetry:
            quality_est = routed_resp.quality_score_est
            if quality_est is None:
                quality_est = 0.995 if decision.tier == "strong" else 0.99
            self.tracker.record(
                RequestMetric(
                    timestamp=TelemetryTracker.now(),
                    prompt_preview=prompt[:90] + ("..." if len(prompt) > 90 else ""),
                    tier=decision.tier,
                    model_id=routed_resp.model_id,
                    complexity_score=decision.complexity_score,
                    routing_overhead_ms=decision.routing_latency_ms,
                    routed_latency_ms=routed_total_lat,
                    baseline_latency_ms=baseline_lat,
                    routed_cost_usd=routed_resp.cost_usd,
                    baseline_cost_usd=baseline_resp.cost_usd,
                    input_tokens=routed_resp.input_tokens,
                    output_tokens=routed_resp.output_tokens,
                    quality_est=quality_est,
                )
            )

        return SideBySideComparison(
            prompt=prompt,
            decision=decision,
            routed_response=routed_resp,
            baseline_response=baseline_resp,
            routed_total_latency_ms=routed_total_lat,
            baseline_latency_ms=baseline_lat,
            cost_saved_usd=round(cost_saved, 7),
            cost_savings_pct=round(cost_savings_pct, 1),
            latency_saved_ms=round(lat_saved, 2),
            latency_speedup_x=round(speedup_x, 2),
            reused_frontier_call=reused,
        )
