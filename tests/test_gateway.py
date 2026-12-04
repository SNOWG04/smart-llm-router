"""Integration tests for the FastAPI OpenAI-compatible Smart LLM Router gateway."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.gateway.app import app

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "fast_model" in data
    assert "strong_model" in data


def test_route_only_endpoint() -> None:
    resp = client.post("/v1/route", json={"prompt": "What is the capital of Japan?", "threshold": 0.55})
    assert resp.status_code == 200
    body = resp.json()
    assert body["decision"]["tier"] in ("fast", "strong")
    assert 0.0 <= body["decision"]["complexity_score"] <= 1.0


def test_openai_compatible_chat_completions() -> None:
    client.post("/v1/metrics/reset")
    payload = {
        "model": "smart-router",
        "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Translate 'Good morning' to Spanish."},
        ],
        "temperature": 0.2,
        "max_tokens": 128,
    }
    resp = client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200
    assert "X-Router-Tier" in resp.headers
    body = resp.json()
    assert body["object"] == "chat.completion"
    assert len(body["choices"]) == 1
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert len(body["choices"][0]["message"]["content"]) > 0
    assert "router_metadata" in body

    metrics_resp = client.get("/v1/metrics")
    assert metrics_resp.status_code == 200
    assert metrics_resp.json()["summary"]["total_requests"] >= 1


def test_compare_side_by_side_endpoint() -> None:
    resp = client.post(
        "/v1/compare",
        json={
            "prompt": "What does HTTP stand for?",
            "threshold": 0.55,
            "simulate_latency": False,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["decision"]["tier"] == "fast"
    assert body["cost_savings_pct"] > 50.0
    assert body["latency_speedup_x"] > 1.5
