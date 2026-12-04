"""Tests for the 30-query production workload benchmark."""

from __future__ import annotations

from src.evaluation.benchmark import run_workload_benchmark
from src.gateway.router_service import SmartRouterService
from src.providers.demo_provider import DemoLLMProvider


def test_production_workload_benchmark_hits_demo_targets() -> None:
    service = SmartRouterService(provider=DemoLLMProvider(latency_scale=0.0))
    summary = run_workload_benchmark(service=service, threshold=0.55, simulate_latency=False)

    assert summary.total_queries == 30
    assert summary.routing_accuracy_pct >= 85.0
    assert summary.cost_savings_pct >= 45.0
    assert summary.latency_speedup_x >= 1.8
    assert summary.quality_retention_pct >= 96.0
