"""Realistic offline Demo/Simulation LLM provider (runs with zero API keys).

Models realistic token budgets, cost differentials (Qwen-2.5-3B / Gemma-4B vs. Frontier LLM),
and latency profiles so side-by-side routing demos work out of the box.
"""

from __future__ import annotations

import hashlib
import re
import time
from typing import Dict, Optional, Tuple

from src.config import MODEL_CATALOG, ModelSpec
from src.providers.base import BaseLLMProvider, LLMResponse, Tier

# Canned high-signal responses for common live demo prompts
_DEMO_KNOWLEDGE: Dict[str, Tuple[str, str]] = {
    "capital of france": (
        "The capital of France is **Paris**.",
        "The capital of France is **Paris**, located in the Île-de-France region along the Seine River.",
    ),
    "translate": (
        "**Translation:** *\"¡Buenos días! ¿Cómo estás?\"* (or equivalent target language translation, concise and accurate).",
        "**Translation:** *\"¡Buenos días! ¿Cómo estás?\"*\n\n- **Register:** Polite / everyday conversational tone.\n- **Literal breakdown:** *Buenos días* (Good morning) + *¿Cómo estás?* (How are you?).",
    ),
    "photosynthesis": (
        "Photosynthesis is the process by which plants, algae, and some bacteria convert sunlight, water, and carbon dioxide into glucose (energy) and oxygen.",
        "Photosynthesis converts solar energy into chemical energy across two coupled stages: light-dependent reactions in the thylakoid membranes (producing ATP, NADPH, and O₂) and the Calvin cycle in the stroma (fixing CO₂ into glucose).",
    ),
    "http": (
        "**HTTP** stands for **Hypertext Transfer Protocol**, the foundation of data communication on the World Wide Web.",
        "**HTTP** stands for **Hypertext Transfer Protocol**, an application-layer request-response protocol built over TCP/QUIC that powers web clients, REST APIs, and browsers.",
    ),
    "rate limiter": (
        "You can build a rate limiter with Redis using a sliding window or token bucket key per user ID and expire keys after 60 seconds. Use replicas to scale.",
        "### Distributed Rate Limiter (100k RPS, Multi-Region)\n\n"
        "1. **Algorithm:** Token Bucket or Sliding Window Counter stored in regional Redis clusters.\n"
        "2. **Atomicity (Redis Lua):** Execute `HMGET tokens last_refill`, refill `min(cap, tokens + dt * rate)`, decrement atomically in one RTT to eliminate TOCTOU races.\n"
        "3. **Multi-Region Consistency:** Keep hot-path enforcement **local** (sub-2ms p99) with async CRDT / delta gossip every 50–100ms across regions. Trade-off: allows bounded burst overshoot `O(R × Δt)` during partitions in exchange for availability (AP in PACELC).\n"
        "4. **Fail-Open Circuit Breaker:** Fall back to in-process local token buckets if Redis p99 > 5ms.",
    ),
    "flashattention": (
        "FlashAttention speeds up attention by computing it in smaller tiles inside SRAM instead of storing the full N×N matrix in GPU memory.",
        "### FlashAttention Memory Hierarchy & Online Softmax\n\n"
        "Standard attention materializes `S = QK^T` and `P = softmax(S)` in HBM (`O(N^2)` HBM I/O). FlashAttention tiles `Q, K, V` into on-chip SRAM (`M` bytes) and fuses matmul + softmax + `PV` in one kernel (`O(N^2 d^2 / M)` HBM reads/writes, linear in `N` for typical head dims).\n\n"
        "**Online Softmax Recurrence:** For block `j`, track running max `m_new = max(m_old, m_j)` and rescaled normalizer `l_new = exp(m_old - m_new)·l_old + exp(m_j - m_new)·l_j`, then rescale the running output accumulator `O_new = (l_old·exp(m_old - m_new)·O_old + P_j V_j) / l_new`.",
    ),
    "induction": (
        "Base case n=1: 1 = 1^2. Assume true for k, then add 2k+1 to get k^2 + 2k + 1 = (k+1)^2. Therefore it holds for all n >= 1.",
        "### Proof by Mathematical Induction\n\n"
        "**Claim:** $\\sum_{i=1}^{n} (2i - 1) = n^2$ for all integers $n \\ge 1$.\n\n"
        "1. **Base Case ($n=1$):** LHS $= 2(1)-1 = 1$, RHS $= 1^2 = 1$. Holds.\n"
        "2. **Inductive Hypothesis:** Assume for an arbitrary $k \\ge 1$ that $\\sum_{i=1}^{k} (2i - 1) = k^2$.\n"
        "3. **Inductive Step ($n = k + 1$):**\n"
        "   $$\\sum_{i=1}^{k+1} (2i - 1) = \\underbrace{\\sum_{i=1}^{k} (2i - 1)}_{=\\,k^2 \\text{ (by IH)}} + (2(k+1) - 1) = k^2 + 2k + 1 = (k+1)^2.$$\n"
        "By the principle of mathematical induction, the identity holds for all $n \\ge 1$.",
    ),
    "lru cache": (
        "Use Python's `OrderedDict` with `move_to_end` and `popitem(last=False)` inside a `threading.Lock` for O(1) get/put.",
        "### Thread-Safe O(1) LRU Cache (Doubly Linked List + Hash Map)\n\n"
        "- **Data Structures:** `dict[key -> Node]` for O(1) lookup + sentinel head/tail doubly linked list for O(1) promotion and tail eviction.\n"
        "- **Concurrency:** Guard mutating operations (`get` promotes node, `put` inserts/evicts) with a `threading.RLock()` or shard the cache into `K` striped partitions (`hash(key) % K`) to cut lock contention by `K×` under high read concurrency.\n"
        "- **Complexity:** `O(1)` worst-case time for both `get` and `put`, `O(capacity)` space.",
    ),
    "dijkstra": (
        "Dijkstra's algorithm runs in O((V+E) log V) with a binary heap and fails on negative edges because it assumes distances only increase.",
        "### Complexity & Negative-Weight Failure Proof for Dijkstra\n\n"
        "- **Binary Heap:** `O((V + E) log V)` (`V` extract-min + up to `E` decrease-key ops).\n"
        "- **Fibonacci Heap:** `O(E + V log V)` amortized (`O(1)` amortized decrease-key, `O(log V)` extract-min).\n"
        "- **Why Negative Weights Break Greedy Invariant:** Dijkstra permanently settles vertex `u` with minimum tentative distance `d[u]`, relying on monotonicity (`d[v] >= d[u]` for any path extending `u`). With a negative edge `(w, u)` where `w` is settled later (`d[w] > d[u]`), `d[w] + weight(w, u)` can be `< d[u]`, invalidating the already-settled distance.",
    ),
    "race condition": (
        "Wrap the read and update in a database transaction with row locking so two workers cannot update the balance at the same time.",
        "### Diagnosing Lost-Update / Check-Then-Act Race Condition\n\n"
        "- **Root Cause:** Under default `READ COMMITTED`, both FastAPI workers observe the same committed balance `B` before either commits, causing double-spend.\n"
        "- **Fix Option 1 (Pessimistic Lock):** `SELECT balance FROM accounts WHERE id = $1 FOR UPDATE;` inside a transaction.\n"
        "- **Fix Option 2 (Atomic Conditional Update — Best Throughput):** `UPDATE accounts SET balance = balance - $2 WHERE id = $1 AND balance >= $2 RETURNING balance;` — zero explicit row-hold round-trips.\n"
        "- **Isolation Comparison:** `SERIALIZABLE` (SSI in Postgres) detects rw-antidependency cycles and aborts one tx with `40001` (requires retry logic).",
    ),
}


class DemoLLMProvider(BaseLLMProvider):
    """Offline simulated two-tier provider with realistic latency, token counts, and pricing."""

    provider_name = "demo"

    def __init__(self, latency_scale: float = 0.22) -> None:
        """
        Args:
            latency_scale: Multiplier for simulated wall-clock sleep so the UI feels snappy
                while preserving authentic reported latency metrics (ms) for comparison.
        """
        self.fast_spec: ModelSpec = MODEL_CATALOG["qwen2.5-3b-fast"]
        self.strong_spec: ModelSpec = MODEL_CATALOG["frontier-reasoning-70b+"]
        self.latency_scale = latency_scale

    def get_tier_spec(self, tier: Tier) -> ModelSpec:
        return self.fast_spec if tier == "fast" else self.strong_spec

    def _synthesize_answer(self, prompt: str, tier: Tier) -> Tuple[str, int, float]:
        low = prompt.lower()
        for keyword, (fast_ans, strong_ans) in _DEMO_KNOWLEDGE.items():
            if keyword in low:
                text = fast_ans if tier == "fast" else strong_ans
                out_tokens = max(24, int(len(text.split()) * 1.45))
                is_hard_topic = keyword in {"rate limiter", "flashattention", "induction", "lru cache", "dijkstra", "race condition"}
                quality = 0.99 if (tier == "strong" or not is_hard_topic) else 0.72
                return text, out_tokens, quality

        # Deterministic synthetic answer tailored to prompt structure
        is_complex_prompt = (
            len(prompt.split()) > 26
            or bool(re.search(r"\b(prove|derive|design|implement|debug|algorithm|optimize|sql|complexity|compare)\b", low))
        )
        if tier == "fast":
            if not is_complex_prompt:
                text = (
                    f"**[Fast Open Tier — {self.fast_spec.display_name}]**\n\n"
                    f"Direct concise response to: *\"{prompt[:140]}\"*\n\n"
                    f"Handled in a single lightweight forward pass with minimal token overhead and ~3.4x faster response time."
                )
                return text, 58, 0.985
            text = (
                f"**[Fast Open Tier — {self.fast_spec.display_name}]**\n\n"
                f"High-level summary for: *\"{prompt[:140]}\"*\n\n"
                f"Provides a brief outline of the core idea, though deeper step-by-step derivations, edge cases, "
                f"and formal verification benefit from escalating to the Strong reasoning tier."
            )
            return text, 72, 0.69

        # Strong tier
        if is_complex_prompt:
            text = (
                f"**[Strong Frontier Tier — {self.strong_spec.display_name}]**\n\n"
                f"Structured multi-step analysis for: *\"{prompt[:140]}\"*\n\n"
                f"1. **Problem Decomposition:** Identifies underlying constraints, invariants, and edge cases.\n"
                f"2. **Step-by-Step Reasoning / Architecture:** Derives exact formulation, complexity bounds, and failure modes.\n"
                f"3. **Verification & Trade-offs:** Cross-checks boundary conditions and provides production-ready recommendations."
            )
            return text, 210, 0.995

        text = (
            f"**[Strong Frontier Tier — {self.strong_spec.display_name}]**\n\n"
            f"Comprehensive answer for: *\"{prompt[:140]}\"*\n\n"
            f"Note: Although this prompt is straightforward, the Always-Frontier baseline still incurs full "
            f"frontier TTFT (~620ms) and ~35× higher per-token pricing compared to routing it to the Fast open model."
        )
        return text, 115, 0.995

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
        text, out_tokens, quality_est = self._synthesize_answer(prompt, tier)
        out_tokens = min(out_tokens, max_tokens)

        sys_words = len(system_prompt.split()) if system_prompt else 0
        in_tokens = max(12, int((len(prompt.split()) + sys_words) * 1.38))

        # Deterministic jitter (+/- 8%) derived from prompt hash so comparisons are reproducible
        h = int(hashlib.md5(f"{prompt}:{tier}".encode("utf-8")).hexdigest()[:8], 16)
        jitter = 0.92 + (h % 17) / 100.0

        # Realistic total latency = TTFT + decode_time
        reported_latency_ms = (spec.typical_ttft_ms + (out_tokens / spec.typical_tokens_per_sec) * 1000.0) * jitter

        if simulate_latency and self.latency_scale > 0:
            sleep_sec = min(0.65, (reported_latency_ms / 1000.0) * self.latency_scale)
            time.sleep(sleep_sec)

        cost_usd = spec.estimate_cost(in_tokens, out_tokens)
        return LLMResponse(
            text=text,
            model_id=spec.model_id,
            display_name=spec.display_name,
            provider=self.provider_name,
            tier=tier,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            total_tokens=in_tokens + out_tokens,
            latency_ms=round(reported_latency_ms, 2),
            cost_usd=round(cost_usd, 7),
            is_simulated=True,
            quality_score_est=quality_est,
        )
