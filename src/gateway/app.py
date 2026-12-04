"""FastAPI OpenAI-compatible Smart LLM Router Gateway.

Run locally:
    uvicorn src.gateway.app:app --host 127.0.0.1 --port 8000 --reload
"""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.gateway.router_service import SmartRouterService

_service: Optional[SmartRouterService] = None


def get_service() -> SmartRouterService:
    global _service
    if _service is None:
        _service = SmartRouterService()
    return _service


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Preload PyTorch DistilBERT router once on startup for sub-20ms request latency
    get_service()
    yield


app = FastAPI(
    title="Smart LLM Router Gateway",
    description="OpenAI-compatible LLM routing gateway powered by a fine-tuned PyTorch DistilBERT complexity classifier.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = Field(default="smart-router", description="Use 'smart-router' (auto), 'fast', or 'strong'.")
    messages: List[ChatMessage]
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=16, le=4096)
    routing_threshold: Optional[float] = Field(default=None, ge=0.05, le=0.95)


class RouteOnlyRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    threshold: Optional[float] = Field(default=None, ge=0.05, le=0.95)


class CompareRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    system_prompt: Optional[str] = None
    threshold: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=16, le=4096)
    simulate_latency: bool = True


@app.get("/health")
def health() -> Dict[str, Any]:
    svc = get_service()
    return {
        "status": "ok",
        "provider": svc.provider.provider_name,
        "fast_model": svc.provider.get_tier_spec("fast").model_id,
        "strong_model": svc.provider.get_tier_spec("strong").model_id,
        "neural_router_loaded": svc.predictor.is_neural_loaded,
        "router_backend": (
            f"PyTorch {svc.predictor.meta.get('encoder_name', 'distilbert-base-uncased')}"
            if svc.predictor.is_neural_loaded
            else "heuristic_fallback"
        ),
        "default_threshold": svc.predictor.default_threshold,
    }


@app.get("/v1/model-info")
def model_info() -> Dict[str, Any]:
    svc = get_service()
    return {
        "neural_router_loaded": svc.predictor.is_neural_loaded,
        "meta": svc.predictor.meta,
        "eval_report": svc.predictor.eval_report,
        "fast_tier": svc.provider.get_tier_spec("fast").__dict__,
        "strong_tier": svc.provider.get_tier_spec("strong").__dict__,
    }


@app.post("/v1/route")
def route_prompt(req: RouteOnlyRequest) -> Dict[str, Any]:
    svc = get_service()
    decision = svc.classify(req.prompt, threshold=req.threshold)
    target_spec = svc.provider.get_tier_spec(decision.tier)
    return {
        "decision": decision.to_dict(),
        "selected_model": target_spec.model_id,
        "selected_display_name": target_spec.display_name,
    }


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest, response: Response) -> Dict[str, Any]:
    """OpenAI-compatible Chat Completions endpoint with automatic complexity routing."""
    svc = get_service()
    user_msgs = [m.content for m in req.messages if m.role == "user"]
    if not user_msgs:
        raise HTTPException(status_code=400, detail="At least one user message is required.")

    system_msgs = [m.content for m in req.messages if m.role == "system"]
    system_prompt = "\n".join(system_msgs) if system_msgs else None
    latest_prompt = user_msgs[-1]

    force_tier: Optional[Literal["fast", "strong"]] = None
    model_req = req.model.lower().strip()
    if model_req in ("fast", "small", "simple"):
        force_tier = "fast"
    elif model_req in ("strong", "frontier", "complex"):
        force_tier = "strong"

    result = svc.route_and_generate(
        prompt=latest_prompt,
        system_prompt=system_prompt,
        threshold=req.routing_threshold,
        force_tier=force_tier,
        temperature=req.temperature,
        max_tokens=req.max_tokens,
    )

    # Expose routing observability in standard HTTP headers
    response.headers["X-Router-Tier"] = result.response.tier
    response.headers["X-Router-Model"] = result.response.model_id
    response.headers["X-Router-Complexity"] = str(result.decision.complexity_score)
    response.headers["X-Router-Overhead-Ms"] = str(result.decision.routing_latency_ms)
    response.headers["X-Router-Cost-Savings-Pct"] = str(result.cost_savings_pct)

    return {
        "id": f"chatcmpl-router-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": result.response.model_id,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": result.response.text,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": result.response.input_tokens,
            "completion_tokens": result.response.output_tokens,
            "total_tokens": result.response.total_tokens,
        },
        "router_metadata": {
            "tier": result.response.tier,
            "complexity_score": result.decision.complexity_score,
            "confidence": result.decision.confidence,
            "threshold": result.decision.threshold,
            "routing_latency_ms": result.decision.routing_latency_ms,
            "llm_latency_ms": result.response.latency_ms,
            "total_latency_ms": result.total_latency_ms,
            "cost_usd": result.response.cost_usd,
            "baseline_cost_usd": result.baseline_cost_usd,
            "cost_savings_pct": result.cost_savings_pct,
            "latency_speedup_x": result.latency_speedup_x,
            "router_backend": result.decision.model_backend,
            "is_simulated": result.response.is_simulated,
        },
    }


@app.post("/v1/compare")
def compare_side_by_side(req: CompareRequest) -> Dict[str, Any]:
    svc = get_service()
    comp = svc.compare_side_by_side(
        prompt=req.prompt,
        system_prompt=req.system_prompt,
        threshold=req.threshold,
        temperature=req.temperature,
        max_tokens=req.max_tokens,
        simulate_latency=req.simulate_latency,
    )
    return comp.to_dict()


@app.get("/v1/metrics")
def get_metrics(limit: int = 25) -> Dict[str, Any]:
    svc = get_service()
    return {
        "summary": svc.tracker.summary(),
        "recent": svc.tracker.recent(limit=limit),
    }


@app.post("/v1/metrics/reset")
def reset_metrics() -> Dict[str, str]:
    get_service().tracker.reset()
    return {"status": "reset"}
