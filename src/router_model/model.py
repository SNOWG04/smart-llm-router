"""PyTorch Query Difficulty Classifier with Temperature-Scaled Confidence Calibration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer


class QueryDifficultyClassifier(nn.Module):
    """DistilBERT / DeBERTa encoder with hybrid [CLS]+Mean pooling & temperature scaling.

    Predicts binary query complexity:
        0 -> Simple  (route to Fast / Small model, e.g., Qwen/Gemma 3B-4B or Flash-Lite)
        1 -> Complex (route to Strong / Frontier reasoning LLM)
    """

    def __init__(
        self,
        encoder_name: str = "distilbert-base-uncased",
        dropout: float = 0.2,
        freeze_bottom_layers: int = 0,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.encoder_name = encoder_name
        self.dropout_rate = dropout

        self.config = AutoConfig.from_pretrained(encoder_name)
        if pretrained:
            self.encoder = AutoModel.from_pretrained(encoder_name, config=self.config)
        else:
            self.encoder = AutoModel.from_config(self.config)

        hidden_size = self.config.hidden_size
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 2),
        )

        # Learnable post-hoc calibration scalar (Guo et al., 2017)
        self.temperature = nn.Parameter(torch.ones(1), requires_grad=False)

        if freeze_bottom_layers > 0:
            self._freeze_layers(freeze_bottom_layers)

    def _freeze_layers(self, num_layers: int) -> None:
        """Optionally freeze embeddings and bottom N transformer blocks for faster CPU fine-tuning."""
        if hasattr(self.encoder, "embeddings"):
            for param in self.encoder.embeddings.parameters():
                param.requires_grad = False

        layers = None
        if hasattr(self.encoder, "transformer") and hasattr(self.encoder.transformer, "layer"):
            layers = self.encoder.transformer.layer  # DistilBERT
        elif hasattr(self.encoder, "encoder") and hasattr(self.encoder.encoder, "layer"):
            layers = self.encoder.encoder.layer  # BERT / DeBERTa / RoBERTa

        if layers is not None:
            for layer in layers[:num_layers]:
                for param in layer.parameters():
                    param.requires_grad = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        apply_temperature: bool = False,
    ) -> torch.Tensor:
        """Return class logits of shape [batch_size, 2]."""
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state  # [B, L, H]

        # [CLS] representation
        cls_repr = hidden[:, 0, :]

        # Attention-masked mean pooling
        mask = attention_mask.unsqueeze(-1).type_as(hidden)  # [B, L, 1]
        summed = (hidden * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1e-6)
        mean_repr = summed / denom

        pooled = torch.cat([cls_repr, mean_repr], dim=-1)  # [B, 2H]
        logits = self.head(pooled)  # [B, 2]

        if apply_temperature:
            temp = self.temperature.clamp(min=0.05, max=10.0)
            logits = logits / temp
        return logits

    @torch.no_grad()
    def predict_proba(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        calibrated: bool = True,
    ) -> torch.Tensor:
        """Return class probabilities [P(simple), P(complex)] of shape [B, 2]."""
        logits = self.forward(input_ids, attention_mask, apply_temperature=calibrated)
        return F.softmax(logits, dim=-1)

    def calibrate_temperature(
        self,
        val_logits: torch.Tensor,
        val_labels: torch.Tensor,
        max_iter: int = 50,
        min_temp: float = 0.85,
        max_temp: float = 5.0,
    ) -> float:
        """Optimize temperature scalar on validation logits via L-BFGS to minimize NLL.

        Uses a mild prior toward T=1.0 and bounds T >= 0.85 to prevent over-sharpening
        when the validation split is near-separable.
        """
        device = val_logits.device
        log_temp = nn.Parameter(torch.zeros(1, device=device))
        optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=max_iter)
        criterion = nn.CrossEntropyLoss()

        def _closure() -> torch.Tensor:
            optimizer.zero_grad()
            temp = torch.exp(log_temp).clamp(min=min_temp, max=max_temp)
            nll = criterion(val_logits / temp, val_labels)
            reg = 0.02 * (log_temp ** 2).mean()
            loss = nll + reg
            loss.backward()
            return loss

        optimizer.step(_closure)
        best_temp = float(torch.exp(log_temp).clamp(min=min_temp, max=max_temp).item())
        with torch.no_grad():
            self.temperature.fill_(best_temp)
        return best_temp

    def save_checkpoint(
        self,
        save_dir: Path,
        tokenizer: AutoTokenizer,
        extra_meta: Optional[dict] = None,
    ) -> None:
        """Persist PyTorch state dict, tokenizer, and router metadata."""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        # Save encoder config + tokenizer so offline loading never needs network access
        self.config.save_pretrained(save_dir / "encoder_config")
        tokenizer.save_pretrained(save_dir / "tokenizer")

        torch.save(self.state_dict(), save_dir / "router_weights.pt")
        meta = {
            "encoder_name": self.encoder_name,
            "dropout": self.dropout_rate,
            "temperature": float(self.temperature.item()),
            "labels": {"0": "simple", "1": "complex"},
        }
        if extra_meta:
            meta.update(extra_meta)
        (save_dir / "router_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load_checkpoint(
        cls,
        save_dir: Path,
        device: Optional[torch.device] = None,
    ) -> tuple["QueryDifficultyClassifier", AutoTokenizer, dict]:
        """Load trained PyTorch model and tokenizer from disk."""
        save_dir = Path(save_dir)
        meta = json.loads((save_dir / "router_meta.json").read_text(encoding="utf-8"))
        encoder_cfg_dir = save_dir / "encoder_config"
        tokenizer_dir = save_dir / "tokenizer"

        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
        model = cls(
            encoder_name=str(encoder_cfg_dir),
            dropout=float(meta.get("dropout", 0.2)),
            pretrained=False,
        )
        model.encoder_name = meta["encoder_name"]

        map_loc = device if device is not None else torch.device("cpu")
        state = torch.load(save_dir / "router_weights.pt", map_location=map_loc, weights_only=True)
        model.load_state_dict(state)
        model.to(map_loc)
        model.eval()
        return model, tokenizer, meta


def compute_ece(probs_positive: torch.Tensor, labels: torch.Tensor, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) for binary probability predictions."""
    probs = probs_positive.detach().cpu().float()
    targets = labels.detach().cpu().float()
    confidences = torch.where(probs >= 0.5, probs, 1.0 - probs)
    preds = (probs >= 0.5).float()
    accuracies = (preds == targets).float()

    bin_boundaries = torch.linspace(0.0, 1.0, n_bins + 1)
    ece = torch.zeros(1)
    n = max(1, len(targets))
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (confidences > lo) & (confidences <= hi)
        if in_bin.any():
            prop = in_bin.float().sum() / n
            ece += prop * torch.abs(accuracies[in_bin].mean() - confidences[in_bin].mean())
    return float(ece.item())
