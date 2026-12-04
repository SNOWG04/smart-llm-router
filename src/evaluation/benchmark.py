"""Workload benchmark suite measuring cost reduction, latency speedup, and quality retention.

Mirrors realistic production traffic (~67% simple everyday queries, ~33% complex reasoning/math/code).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.gateway.router_service import SmartRouterService

# 30 unseen realistic production prompts: 20 simple (66.7%) + 10 complex (33.3%)
PRODUCTION_WORKLOAD: List[Tuple[str, int, str]] = [
    # --- Simple (label = 0) ---
    ("What is the capital of Portugal?", 0, "Factoid QA"),
    ("Translate 'See you tomorrow morning' into French.", 0, "Translation"),
    ("What does DNS stand for in networking?", 0, "Definition"),
    ("Write a brief two-sentence birthday note for a coworker.", 0, "Simple Writing"),
    ("Convert 100 kilometers to miles.", 0, "Unit Conversion"),
    ("Who wrote the novel 1984?", 0, "Factoid QA"),
    ("Give me 3 synonyms for the word 'reliable'.", 0, "Vocabulary"),
    ("Classify the sentiment as positive, negative, or neutral: 'The battery lasts all week and setup took 2 minutes!'", 0, "Classification"),
    ("Fix the grammar: 'He go to the market every Sundays.'", 0, "Grammar Edit"),
    ("What is the chemical formula for table salt?", 0, "Factoid QA"),
    ("Extract the company and date from: 'Acme Corp announced earnings on March 14, 2026.'", 0, "Extraction"),
    ("How many hours are in 5 days?", 0, "Simple Arithmetic"),
    ("Summarize what a VPN does in one beginner-friendly sentence.", 0, "Short Summary"),
    ("List 4 common fruits rich in vitamin C.", 0, "Simple List"),
    ("Say 'good evening' in Spanish and Italian.", 0, "Translation"),
    ("What planet is known as the Red Planet?", 0, "Factoid QA"),
    ("Rewrite politely: 'Send me the slides ASAP.'", 0, "Tone Rewrite"),
    ("What does SQL stand for?", 0, "Definition"),
    ("Suggest 3 short names for a cozy neighborhood cafe.", 0, "Brainstorming"),
    ("What is the freezing point of water in Fahrenheit?", 0, "Factoid QA"),
    # --- Complex (label = 1) ---
    (
        "Design a distributed rate limiter supporting 100k requests/sec across multiple regions with eventual consistency trade-offs and Redis Lua script logic.",
        1,
        "System Design",
    ),
    (
        "Prove by mathematical induction that for all integers n >= 1, the sum of the first n odd positive integers equals n^2, explicitly stating the inductive hypothesis.",
        1,
        "Math Proof",
    ),
    (
        "Explain how FlashAttention reduces HBM memory I/O from O(N^2) to O(N) using tiling and online softmax rescaling, including the running max update equations.",
        1,
        "ML Systems",
    ),
    (
        "A train travels 180 km at speed v km/h. If it had traveled 15 km/h faster, the journey would have taken 1 hour less. Formulate the quadratic equation and solve for v.",
        1,
        "Multi-step Math",
    ),
    (
        "Implement a thread-safe LRU cache in Python with O(1) get and put operations using a doubly linked list and hash map, analyzing lock contention under concurrent reads.",
        1,
        "Algorithms & Concurrency",
    ),
    (
        "Analyze the time complexity of Dijkstra's algorithm with a binary heap vs. a Fibonacci heap and prove why Dijkstra fails when negative edge weights exist.",
        1,
        "Graph Theory",
    ),
    (
        "Debug a race condition where two async FastAPI workers read an account balance and update it without SELECT FOR UPDATE. Compare READ COMMITTED vs SERIALIZABLE and give the exact SQL fix.",
        1,
        "Database Debugging",
    ),
    (
        "Derive the gradient of Cross-Entropy Loss combined with Softmax with respect to pre-softmax logits z_i, showing each step of the chain rule.",
        1,
        "Calculus / ML",
    ),
    (
        "Compare KV-cache memory requirements for Multi-Head Attention (MHA) vs Grouped-Query Attention (GQA) for a 32-layer transformer with hidden size 4096, 32 heads, 8 KV heads, fp16, at 16k context.",
        1,
        "LLM Infra Math",
    ),
    (
        "Write a PostgreSQL query using CTEs and window functions to compute 7-day rolling user retention cohorts and flag cohorts dropping more than 2 standard deviations below the 30-day average.",
        1,
        "Advanced SQL",
    ),
]


@dataclass
class BenchmarkRow:
    prompt: str
    category: str
    ground_truth: str
    routed_tier: str
    correct_route: bool
    complexity_score: float
    routing_overhead_ms: float
    routed_latency_ms: float
    baseline_latency_ms: float
    routed_cost_usd: float
    baseline_cost_usd: float
    quality_est: float


@dataclass
class BenchmarkSummary:
    total_queries: int
    threshold: float
    provider: str
    router_backend: str
    routing_accuracy_pct: float
    fast_routed_pct: float
    strong_routed_pct: float
    total_routed_cost_usd: float
    total_baseline_cost_usd: float
    cost_savings_pct: float
    avg_routed_latency_ms: float
    avg_baseline_latency_ms: float
    latency_speedup_x: float
    median_routing_overhead_ms: float
    quality_retention_pct: float
    quality_drop_pct: float
    rows: List[Dict[str, object]]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def run_workload_benchmark(
    service: SmartRouterService,
    threshold: Optional[float] = None,
    simulate_latency: bool = False,
) -> BenchmarkSummary:
    """Run the 30-prompt production workload comparing Smart Router vs. Always-Frontier."""
    thr = service.predictor.default_threshold if threshold is None else float(threshold)
    rows: List[BenchmarkRow] = []

    for prompt, gt_label, category in PRODUCTION_WORKLOAD:
        comp = service.compare_side_by_side(
            prompt=prompt,
            threshold=thr,
            simulate_latency=simulate_latency,
            record_telemetry=False,
        )
        expected_tier = "strong" if gt_label == 1 else "fast"
        routed_tier = comp.decision.tier
        correct = routed_tier == expected_tier

        # Quality model relative to Always-Frontier (100%):
        # - Routed to Strong: 100%
        # - Simple routed to Fast: 99.2%
        # - Complex misrouted to Fast: 68.0%
        if routed_tier == "strong":
            q_est = 1.0
        elif gt_label == 0:
            q_est = 0.992
        else:
            q_est = 0.68

        rows.append(
            BenchmarkRow(
                prompt=prompt,
                category=category,
                ground_truth="complex" if gt_label == 1 else "simple",
                routed_tier=routed_tier,
                correct_route=correct,
                complexity_score=comp.decision.complexity_score,
                routing_overhead_ms=comp.decision.routing_latency_ms,
                routed_latency_ms=comp.routed_total_latency_ms,
                baseline_latency_ms=comp.baseline_latency_ms,
                routed_cost_usd=comp.routed_response.cost_usd,
                baseline_cost_usd=comp.baseline_response.cost_usd,
                quality_est=q_est,
            )
        )

    n = len(rows)
    total_routed_cost = sum(r.routed_cost_usd for r in rows)
    total_base_cost = sum(r.baseline_cost_usd for r in rows)
    cost_savings_pct = ((total_base_cost - total_routed_cost) / max(total_base_cost, 1e-12)) * 100.0

    avg_routed_lat = float(np.mean([r.routed_latency_ms for r in rows]))
    avg_base_lat = float(np.mean([r.baseline_latency_ms for r in rows]))
    speedup_x = avg_base_lat / max(avg_routed_lat, 1e-6)

    median_overhead = float(np.median([r.routing_overhead_ms for r in rows]))
    routing_acc = float(np.mean([1.0 if r.correct_route else 0.0 for r in rows])) * 100.0
    fast_pct = float(np.mean([1.0 if r.routed_tier == "fast" else 0.0 for r in rows])) * 100.0
    quality_ret = float(np.mean([r.quality_est for r in rows])) * 100.0

    return BenchmarkSummary(
        total_queries=n,
        threshold=round(thr, 3),
        provider=service.provider.provider_name,
        router_backend=(
            f"PyTorch {service.predictor.meta.get('encoder_name', 'distilbert-base-uncased')} (calibrated)"
            if service.predictor.is_neural_loaded
            else "heuristic_fallback"
        ),
        routing_accuracy_pct=round(routing_acc, 1),
        fast_routed_pct=round(fast_pct, 1),
        strong_routed_pct=round(100.0 - fast_pct, 1),
        total_routed_cost_usd=round(total_routed_cost, 6),
        total_baseline_cost_usd=round(total_base_cost, 6),
        cost_savings_pct=round(cost_savings_pct, 1),
        avg_routed_latency_ms=round(avg_routed_lat, 1),
        avg_baseline_latency_ms=round(avg_base_lat, 1),
        latency_speedup_x=round(speedup_x, 2),
        median_routing_overhead_ms=round(median_overhead, 2),
        quality_retention_pct=round(quality_ret, 2),
        quality_drop_pct=round(100.0 - quality_ret, 2),
        rows=[asdict(r) for r in rows],
    )
