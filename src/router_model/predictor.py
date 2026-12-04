"""Fast inference wrapper for the trained PyTorch DistilBERT complexity router."""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional

import torch

from src.config import DEFAULT_MODEL_DIR
from src.router_model.model import QueryDifficultyClassifier

logger = logging.getLogger(__name__)

_REASONING_CUES_RE = re.compile(
    r"\b(prove|derive|theorem|algorithm|implement|debug|optimize|architect|design|"
    r"distributed|complexity|big-?o|equation|integral|derivative|matrix|eigenvalue|"
    r"probability|recursion|dynamic programming|sql|kubernetes|race condition|consensus|"
    r"trade-?offs?|compare and contrast|step by step|calculate|how many|if .* then)\b",
    re.IGNORECASE,
)
_CODE_CUE_RE = re.compile(r"(```|def\s+\w+\(|class\s+\w+|SELECT\s+.*FROM|import\s+\w+|\{|\};)", re.IGNORECASE)
_MATH_CUE_RE = re.compile(r"(\d+\s*[\+\-\*/\^=]\s*\d+|\$\d+|percent|ratio|fraction|\bx\^|\bn\b)", re.IGNORECASE)


@dataclass
class RoutingDecision:
    """Output of the PyTorch prompt complexity router."""

    prompt: str
    tier: Literal["fast", "strong"]
    label: Literal["simple", "complex"]
    complexity_score: float  # Calibrated P(complex) in [0, 1]
    simple_score: float  # Calibrated P(simple) in [0, 1]
    confidence: float  # max(P(simple), P(complex))
    threshold: float
    routing_latency_ms: float
    model_backend: str
    temperature: float
    prompt_word_count: int
    detected_signals: List[str]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _extract_signals(prompt: str) -> List[str]:
    signals: List[str] = []
    words = prompt.split()
    if len(words) >= 35:
        signals.append(f"long_prompt ({len(words)} words)")
    elif len(words) <= 12:
        signals.append(f"short_prompt ({len(words)} words)")
    if _REASONING_CUES_RE.search(prompt):
        signals.append("reasoning_or_design_terms")
    if _CODE_CUE_RE.search(prompt):
        signals.append("code_or_sql_syntax")
    if _MATH_CUE_RE.search(prompt):
        signals.append("quantitative_or_math_pattern")
    if not signals:
        signals.append("general_natural_language")
    return signals


class RouterPredictor:
    """Loads the fine-tuned PyTorch DistilBERT model and classifies prompts in ~10–25ms."""

    def __init__(
        self,
        model_dir: Path = DEFAULT_MODEL_DIR,
        default_threshold: float = 0.55,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.default_threshold = default_threshold
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[QueryDifficultyClassifier] = None
        self.tokenizer = None
        self.meta: Dict[str, object] = {}
        self.eval_report: Optional[Dict[str, object]] = None
        self.max_length: int = 128
        self.is_neural_loaded: bool = False

        self._try_load()

    def _try_load(self) -> None:
        weights_path = self.model_dir / "router_weights.pt"
        if not weights_path.exists():
            logger.warning(
                "No trained router checkpoint found at %s. Falling back to transparent heuristic mode "
                "until `python -m src.router_model.train` is run.",
                weights_path,
            )
            return

        try:
            self.model, self.tokenizer, self.meta = QueryDifficultyClassifier.load_checkpoint(
                self.model_dir, device=self.device
            )
            self.max_length = int(self.meta.get("max_length", 128))
            self.is_neural_loaded = True
            report_path = self.model_dir / "eval_report.json"
            if report_path.exists():
                self.eval_report = json.loads(report_path.read_text(encoding="utf-8"))
            logger.info(
                "Loaded PyTorch router (%s, T=%.3f) on %s",
                self.meta.get("encoder_name"),
                float(self.meta.get("temperature", 1.0)),
                self.device,
            )
        except Exception as exc:
            logger.error("Failed to load PyTorch checkpoint from %s: %s", self.model_dir, exc)
            self.is_neural_loaded = False

    def _heuristic_score(self, prompt: str) -> float:
        """Fallback scorer used ONLY when trained DistilBERT weights are absent."""
        score = 0.12
        words = len(prompt.split())
        score += min(0.28, words / 120.0)
        if _REASONING_CUES_RE.search(prompt):
            score += 0.42
        if _CODE_CUE_RE.search(prompt):
            score += 0.25
        if _MATH_CUE_RE.search(prompt):
            score += 0.20
        return float(max(0.02, min(0.98, score)))

    @torch.no_grad()
    def predict(
        self,
        prompt: str,
        threshold: Optional[float] = None,
    ) -> RoutingDecision:
        """Classify a single prompt and return calibrated complexity + routing tier."""
        thr = self.default_threshold if threshold is None else float(threshold)
        start = time.perf_counter()

        if self.is_neural_loaded and self.model is not None and self.tokenizer is not None:
            enc = self.tokenizer(
                prompt,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)
            probs = self.model.predict_proba(input_ids, attention_mask, calibrated=True)[0]
            p_simple = float(probs[0].item())
            p_complex = float(probs[1].item())
            temp = float(self.model.temperature.item())
            backend = f"PyTorch {self.meta.get('encoder_name', 'distilbert-base-uncased')} (calibrated)"
        else:
            p_complex = self._heuristic_score(prompt)
            p_simple = 1.0 - p_complex
            temp = 1.0
            backend = "heuristic_fallback (run train.py for PyTorch DistilBERT)"

        latency_ms = (time.perf_counter() - start) * 1000.0
        is_complex = p_complex >= thr

        return RoutingDecision(
            prompt=prompt,
            tier="strong" if is_complex else "fast",
            label="complex" if is_complex else "simple",
            complexity_score=round(p_complex, 4),
            simple_score=round(p_simple, 4),
            confidence=round(max(p_simple, p_complex), 4),
            threshold=round(thr, 3),
            routing_latency_ms=round(latency_ms, 2),
            model_backend=backend,
            temperature=round(temp, 4),
            prompt_word_count=len(prompt.split()),
            detected_signals=_extract_signals(prompt),
        )

    @torch.no_grad()
    def predict_batch(
        self,
        prompts: List[str],
        threshold: Optional[float] = None,
    ) -> List[RoutingDecision]:
        """Batch-classify prompts efficiently."""
        if not prompts:
            return []
        thr = self.default_threshold if threshold is None else float(threshold)

        if not (self.is_neural_loaded and self.model is not None and self.tokenizer is not None):
            return [self.predict(p, threshold=thr) for p in prompts]

        start = time.perf_counter()
        enc = self.tokenizer(
            prompts,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        )
        probs = self.model.predict_proba(
            enc["input_ids"].to(self.device),
            enc["attention_mask"].to(self.device),
            calibrated=True,
        ).cpu()
        per_item_ms = ((time.perf_counter() - start) * 1000.0) / len(prompts)
        temp = float(self.model.temperature.item())
        backend = f"PyTorch {self.meta.get('encoder_name', 'distilbert-base-uncased')} (calibrated)"

        decisions: List[RoutingDecision] = []
        for idx, prompt in enumerate(prompts):
            p_simple = float(probs[idx, 0].item())
            p_complex = float(probs[idx, 1].item())
            is_complex = p_complex >= thr
            decisions.append(
                RoutingDecision(
                    prompt=prompt,
                    tier="strong" if is_complex else "fast",
                    label="complex" if is_complex else "simple",
                    complexity_score=round(p_complex, 4),
                    simple_score=round(p_simple, 4),
                    confidence=round(max(p_simple, p_complex), 4),
                    threshold=round(thr, 3),
                    routing_latency_ms=round(per_item_ms, 2),
                    model_backend=backend,
                    temperature=round(temp, 4),
                    prompt_word_count=len(prompt.split()),
                    detected_signals=_extract_signals(prompt),
                )
            )
        return decisions
