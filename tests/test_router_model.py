"""Unit tests for the PyTorch router model, temperature calibration, and predictor."""

from __future__ import annotations

import torch

from src.router_model.dataset import build_router_dataset
from src.router_model.model import compute_ece
from src.router_model.predictor import RouterPredictor


def test_curated_dataset_splits_balanced() -> None:
    bundle = build_router_dataset(max_samples=80, seed=7, use_hf=False)
    total = len(bundle.train_texts) + len(bundle.val_texts) + len(bundle.test_texts)
    assert total == 80
    assert set(bundle.train_labels) == {0, 1}
    assert set(bundle.val_labels) == {0, 1}
    assert set(bundle.test_labels) == {0, 1}


def test_ece_perfect_vs_miscalibrated() -> None:
    labels = torch.tensor([0, 0, 1, 1])
    good_probs = torch.tensor([0.05, 0.05, 0.95, 0.95])
    bad_probs = torch.tensor([0.45, 0.45, 0.55, 0.55])
    assert compute_ece(good_probs, labels) < compute_ece(bad_probs, labels)


def test_predictor_classifies_simple_vs_complex() -> None:
    predictor = RouterPredictor()
    simple = predictor.predict("What is the capital of France?", threshold=0.55)
    complex_q = predictor.predict(
        "Design a distributed rate limiter supporting 100k RPS across regions with Redis Lua scripts and CAP trade-offs.",
        threshold=0.55,
    )
    assert simple.tier == "fast"
    assert complex_q.tier == "strong"
    assert complex_q.complexity_score > simple.complexity_score
    assert simple.routing_latency_ms >= 0.0
