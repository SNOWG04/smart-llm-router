"""Thread-safe live telemetry tracker for Smart Router vs. Always-Frontier comparison."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Deque, Dict, List


@dataclass
class RequestMetric:
    timestamp: float
    prompt_preview: str
    tier: str
    model_id: str
    complexity_score: float
    routing_overhead_ms: float
    routed_latency_ms: float
    baseline_latency_ms: float
    routed_cost_usd: float
    baseline_cost_usd: float
    input_tokens: int
    output_tokens: int
    quality_est: float


class TelemetryTracker:
    """Tracks cumulative savings, latency speedup, tier distribution, and recent requests."""

    def __init__(self, max_history: int = 500) -> None:
        self._lock = threading.Lock()
        self._history: Deque[RequestMetric] = deque(maxlen=max_history)
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._history.clear()
            self.total_requests = 0
            self.fast_requests = 0
            self.strong_requests = 0
            self.total_routed_cost_usd = 0.0
            self.total_baseline_cost_usd = 0.0
            self.total_routed_latency_ms = 0.0
            self.total_baseline_latency_ms = 0.0
            self.total_routing_overhead_ms = 0.0
            self.total_complexity_score = 0.0
            self.total_quality_est = 0.0

    def record(self, metric: RequestMetric) -> None:
        with self._lock:
            self._history.append(metric)
            self.total_requests += 1
            if metric.tier == "fast":
                self.fast_requests += 1
            else:
                self.strong_requests += 1
            self.total_routed_cost_usd += metric.routed_cost_usd
            self.total_baseline_cost_usd += metric.baseline_cost_usd
            self.total_routed_latency_ms += metric.routed_latency_ms
            self.total_baseline_latency_ms += metric.baseline_latency_ms
            self.total_routing_overhead_ms += metric.routing_overhead_ms
            self.total_complexity_score += metric.complexity_score
            self.total_quality_est += metric.quality_est

    def summary(self) -> Dict[str, object]:
        with self._lock:
            n = self.total_requests
            if n == 0:
                return {
                    "total_requests": 0,
                    "fast_requests": 0,
                    "strong_requests": 0,
                    "fast_share_pct": 0.0,
                    "strong_share_pct": 0.0,
                    "total_routed_cost_usd": 0.0,
                    "total_baseline_cost_usd": 0.0,
                    "cost_saved_usd": 0.0,
                    "cost_savings_pct": 0.0,
                    "avg_routed_latency_ms": 0.0,
                    "avg_baseline_latency_ms": 0.0,
                    "latency_speedup_x": 1.0,
                    "avg_routing_overhead_ms": 0.0,
                    "avg_complexity_score": 0.0,
                    "est_quality_retention_pct": 100.0,
                }

            cost_saved = max(0.0, self.total_baseline_cost_usd - self.total_routed_cost_usd)
            cost_savings_pct = (
                (cost_saved / self.total_baseline_cost_usd) * 100.0
                if self.total_baseline_cost_usd > 0
                else 0.0
            )
            avg_routed_lat = self.total_routed_latency_ms / n
            avg_base_lat = self.total_baseline_latency_ms / n
            speedup_x = avg_base_lat / max(avg_routed_lat, 1e-6)

            return {
                "total_requests": n,
                "fast_requests": self.fast_requests,
                "strong_requests": self.strong_requests,
                "fast_share_pct": round((self.fast_requests / n) * 100.0, 1),
                "strong_share_pct": round((self.strong_requests / n) * 100.0, 1),
                "total_routed_cost_usd": round(self.total_routed_cost_usd, 6),
                "total_baseline_cost_usd": round(self.total_baseline_cost_usd, 6),
                "cost_saved_usd": round(cost_saved, 6),
                "cost_savings_pct": round(cost_savings_pct, 1),
                "avg_routed_latency_ms": round(avg_routed_lat, 1),
                "avg_baseline_latency_ms": round(avg_base_lat, 1),
                "latency_speedup_x": round(speedup_x, 2),
                "avg_routing_overhead_ms": round(self.total_routing_overhead_ms / n, 2),
                "avg_complexity_score": round(self.total_complexity_score / n, 3),
                "est_quality_retention_pct": round((self.total_quality_est / n) * 100.0, 2),
            }

    def recent(self, limit: int = 25) -> List[Dict[str, object]]:
        with self._lock:
            items = list(self._history)[-limit:]
            items.reverse()
            return [asdict(item) for item in items]

    @staticmethod
    def now() -> float:
        return time.time()
