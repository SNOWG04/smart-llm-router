"""PyTorch training, calibration, and evaluation CLI for the Smart LLM Router.

Usage:
    python -m src.router_model.train --max-samples 1400 --epochs 3 --freeze-layers 2
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, DataCollatorWithPadding, get_cosine_schedule_with_warmup

from src.config import DEFAULT_MODEL_DIR
from src.router_model.dataset import build_router_dataset
from src.router_model.model import QueryDifficultyClassifier, compute_ece

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


class PromptDataset(Dataset):
    """Tokenized prompt dataset for dynamic padding."""

    def __init__(self, texts: List[str], labels: List[int], tokenizer: AutoTokenizer, max_length: int = 128) -> None:
        self.encodings = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


@torch.no_grad()
def collect_logits(
    model: QueryDifficultyClassifier,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run inference over a DataLoader and return (logits, labels)."""
    model.eval()
    all_logits: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        logits = model(input_ids=input_ids, attention_mask=attention_mask, apply_temperature=False)
        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())
    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0)


def compute_threshold_sweep(
    probs_complex: np.ndarray,
    labels: np.ndarray,
) -> List[Dict[str, float]]:
    """Simulate cost savings, latency speedup, and quality retention across routing thresholds.

    Assumes:
    - Fast model handles simple queries with ~98.5% frontier-equivalent quality and complex queries with ~66% quality.
    - Strong model handles all queries with 100% reference quality.
    - Relative cost: Fast = 0.03x of Strong; Relative latency: Fast = 0.24x of Strong (plus ~0.01x router overhead).
    """
    sweep: List[Dict[str, float]] = []
    for thr in np.linspace(0.15, 0.90, 16):
        routed_strong = probs_complex >= thr
        routed_fast = ~routed_strong
        n = max(1, len(labels))

        frac_fast = float(routed_fast.mean())
        frac_strong = float(routed_strong.mean())

        # Per-sample simulated quality relative to always-frontier (100%)
        qualities = np.where(
            routed_strong,
            1.0,
            np.where(labels == 0, 0.992, 0.66),
        )
        quality_retention = float(qualities.mean())
        quality_drop_pct = (1.0 - quality_retention) * 100.0

        # Cost & latency relative to always-frontier (= 1.0)
        rel_cost = frac_strong * 1.0 + frac_fast * 0.035
        cost_savings_pct = (1.0 - rel_cost) * 100.0

        rel_latency = frac_strong * 1.0 + frac_fast * 0.23 + 0.012  # +1.2% DistilBERT overhead
        speedup_x = 1.0 / max(rel_latency, 1e-6)

        preds = routed_strong.astype(int)
        sweep.append(
            {
                "threshold": round(float(thr), 2),
                "accuracy": round(float(accuracy_score(labels, preds)), 4),
                "f1": round(float(f1_score(labels, preds, zero_division=0)), 4),
                "complex_recall": round(float(recall_score(labels, preds, zero_division=0)), 4),
                "fast_route_pct": round(frac_fast * 100.0, 1),
                "cost_savings_pct": round(cost_savings_pct, 1),
                "latency_speedup_x": round(speedup_x, 2),
                "quality_retention_pct": round(quality_retention * 100.0, 2),
                "quality_drop_pct": round(quality_drop_pct, 2),
            }
        )
    return sweep


def train_router(
    encoder_name: str = "distilbert-base-uncased",
    output_dir: Path = DEFAULT_MODEL_DIR,
    max_samples: int = 1600,
    epochs: int = 3,
    batch_size: int = 32,
    max_length: int = 128,
    lr: float = 3e-5,
    head_lr: float = 2e-4,
    freeze_layers: int = 2,
    seed: int = 42,
    use_hf: bool = True,
) -> Dict[str, object]:
    """Fine-tune the PyTorch DistilBERT router, calibrate temperature, and save artifacts."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        num_threads = min(8, os.cpu_count() or 4)
        torch.set_num_threads(num_threads)
    logger.info("Training Smart LLM Router on device=%s | encoder=%s", device, encoder_name)

    t0 = time.perf_counter()
    bundle = build_router_dataset(max_samples=max_samples, seed=seed, use_hf=use_hf)
    logger.info(
        "Dataset ready | train=%d val=%d test=%d | sources=%s",
        len(bundle.train_texts),
        len(bundle.val_texts),
        len(bundle.test_texts),
        bundle.source_counts,
    )

    tokenizer = AutoTokenizer.from_pretrained(encoder_name)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")

    train_ds = PromptDataset(bundle.train_texts, bundle.train_labels, tokenizer, max_length=max_length)
    val_ds = PromptDataset(bundle.val_texts, bundle.val_labels, tokenizer, max_length=max_length)
    test_ds = PromptDataset(bundle.test_texts, bundle.test_labels, tokenizer, max_length=max_length)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collator)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collator)

    model = QueryDifficultyClassifier(
        encoder_name=encoder_name,
        dropout=0.2,
        freeze_bottom_layers=freeze_layers,
        pretrained=True,
    ).to(device)

    # Differential learning rates: smaller LR for pretrained encoder, larger LR for new classifier head
    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_params = list(model.head.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": lr, "weight_decay": 0.01},
            {"params": head_params, "lr": head_lr, "weight_decay": 0.01},
        ]
    )

    total_steps = max(1, len(train_loader) * epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(total_steps * 0.12)),
        num_training_steps=total_steps,
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.03)

    best_val_f1 = -1.0
    best_state = None
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        ep_start = time.perf_counter()
        model.train()
        running_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits = model(input_ids=input_ids, attention_mask=attention_mask, apply_temperature=False)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.item())
            n_batches += 1

        val_logits, val_labels_t = collect_logits(model, val_loader, device)
        val_probs = torch.softmax(val_logits, dim=-1)[:, 1].numpy()
        val_preds = (val_probs >= 0.5).astype(int)
        val_y = val_labels_t.numpy()

        val_acc = float(accuracy_score(val_y, val_preds))
        val_f1 = float(f1_score(val_y, val_preds, zero_division=0))
        val_auc = float(roc_auc_score(val_y, val_probs))
        ep_time = time.perf_counter() - ep_start

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, n_batches), 4),
            "val_accuracy": round(val_acc, 4),
            "val_f1": round(val_f1, 4),
            "val_roc_auc": round(val_auc, 4),
            "epoch_sec": round(ep_time, 1),
        }
        history.append(epoch_record)
        logger.info("Epoch %d/%d | %s", epoch, epochs, epoch_record)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    # Post-hoc Temperature Scaling calibration on validation logits
    val_logits, val_labels_t = collect_logits(model, val_loader, device)
    raw_val_probs = torch.softmax(val_logits, dim=-1)[:, 1]
    ece_before = compute_ece(raw_val_probs, val_labels_t)

    best_temp = model.calibrate_temperature(val_logits, val_labels_t)
    cal_val_probs = torch.softmax(val_logits / best_temp, dim=-1)[:, 1]
    ece_after = compute_ece(cal_val_probs, val_labels_t)
    logger.info(
        "Temperature calibration complete | T=%.3f | Val ECE: %.4f -> %.4f",
        best_temp,
        ece_before,
        ece_after,
    )

    # Final held-out test set evaluation
    test_logits, test_labels_t = collect_logits(model, test_loader, device)
    test_probs_raw = torch.softmax(test_logits, dim=-1)[:, 1]
    test_probs_cal = torch.softmax(test_logits / best_temp, dim=-1)[:, 1]

    y_true = test_labels_t.numpy()
    p_cal = test_probs_cal.numpy()
    y_pred = (p_cal >= 0.5).astype(int)

    cm = confusion_matrix(y_true, y_pred).tolist()
    test_ece_raw = compute_ece(test_probs_raw, test_labels_t)
    test_ece_cal = compute_ece(test_probs_cal, test_labels_t)

    # Benchmark single-query CPU inference latency
    sample_enc = tokenizer(
        "Explain how FlashAttention reduces memory bandwidth overhead using tiling.",
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    ).to(device)
    model.eval()
    with torch.no_grad():
        for _ in range(3):  # warmup
            _ = model(sample_enc["input_ids"], sample_enc["attention_mask"], apply_temperature=True)
        latencies = []
        for _ in range(25):
            s = time.perf_counter()
            _ = model(sample_enc["input_ids"], sample_enc["attention_mask"], apply_temperature=True)
            latencies.append((time.perf_counter() - s) * 1000.0)
    median_infer_ms = float(np.median(latencies))

    # Build reliability diagram bins on test set
    reliability_bins = []
    edges = np.linspace(0.0, 1.0, 11)
    for i in range(10):
        lo, hi = edges[i], edges[i + 1]
        mask = (p_cal >= lo) & (p_cal <= hi if i == 9 else p_cal < hi)
        if mask.any():
            reliability_bins.append(
                {
                    "bin_center": round(float((lo + hi) / 2.0), 2),
                    "mean_predicted_prob": round(float(p_cal[mask].mean()), 4),
                    "actual_positive_rate": round(float(y_true[mask].mean()), 4),
                    "count": int(mask.sum()),
                }
            )

    total_time = time.perf_counter() - t0
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    eval_report = {
        "encoder_name": encoder_name,
        "device": str(device),
        "training_seconds": round(total_time, 1),
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "freeze_bottom_layers": freeze_layers,
        "max_length": max_length,
        "dataset": {
            "train_size": len(bundle.train_texts),
            "val_size": len(bundle.val_texts),
            "test_size": len(bundle.test_texts),
            "source_counts": bundle.source_counts,
        },
        "calibration": {
            "temperature": round(best_temp, 4),
            "val_ece_before": round(ece_before, 4),
            "val_ece_after": round(ece_after, 4),
            "test_ece_before": round(test_ece_raw, 4),
            "test_ece_after": round(test_ece_cal, 4),
            "reliability_bins": reliability_bins,
        },
        "test_metrics": {
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_true, p_cal)), 4),
            "pr_auc": round(float(average_precision_score(y_true, p_cal)), 4),
            "confusion_matrix": cm,
            "median_inference_ms": round(median_infer_ms, 2),
        },
        "threshold_sweep": compute_threshold_sweep(p_cal, y_true),
        "history": history,
    }

    output_dir = Path(output_dir)
    model.save_checkpoint(output_dir, tokenizer, extra_meta={"max_length": max_length})
    (output_dir / "eval_report.json").write_text(json.dumps(eval_report, indent=2), encoding="utf-8")

    logger.info(
        "Saved trained router to %s | Test Acc=%.4f F1=%.4f ROC-AUC=%.4f | Median Inference=%.2f ms",
        output_dir,
        eval_report["test_metrics"]["accuracy"],
        eval_report["test_metrics"]["f1"],
        eval_report["test_metrics"]["roc_auc"],
        median_infer_ms,
    )
    return eval_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune PyTorch DistilBERT Smart LLM Router")
    parser.add_argument("--encoder", type=str, default="distilbert-base-uncased")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--max-samples", type=int, default=1600)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--head-lr", type=float, default=2e-4)
    parser.add_argument("--freeze-layers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--offline-curated-only", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_router(
        encoder_name=args.encoder,
        output_dir=Path(args.output_dir),
        max_samples=args.max_samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_length=args.max_length,
        lr=args.lr,
        head_lr=args.head_lr,
        freeze_layers=args.freeze_layers,
        seed=args.seed,
        use_hf=not args.offline_curated_only,
    )
