"""
Utility functions for epistemic/aleatoric uncertainty and calibration metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch


@dataclass
class CalibrationMetrics:
    ece: float
    brier: float
    nll: float


def epistemic_aleatoric_split(prob_samples: torch.Tensor, aleatoric: torch.Tensor) -> Dict[str, torch.Tensor]:
    epistemic = prob_samples.var(dim=0)
    aleatoric_mean = aleatoric.mean(dim=0)
    total = epistemic + aleatoric_mean
    return {
        "epistemic": epistemic,
        "aleatoric": aleatoric_mean,
        "total_uncertainty": total,
    }


def expected_calibration_error(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 15) -> float:
    confidences, predictions = probs.max(dim=1)
    accuracies = predictions.eq(labels)
    ece = torch.zeros(1, device=probs.device)
    bin_boundaries = torch.linspace(0, 1, n_bins + 1, device=probs.device)
    for lower, upper in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        mask = (confidences > lower) & (confidences <= upper)
        if not mask.any():
            continue
        acc = accuracies[mask].float().mean()
        conf = confidences[mask].mean()
        ece += mask.float().mean() * (acc - conf).abs()
    return float(ece.item())


def brier_score(probs: torch.Tensor, labels: torch.Tensor) -> float:
    one_hot = torch.zeros_like(probs).scatter_(1, labels.unsqueeze(1), 1.0)
    return float(((probs - one_hot) ** 2).sum(dim=1).mean().item())


def negative_log_likelihood(log_probs: torch.Tensor, labels: torch.Tensor) -> float:
    return float(torch.nn.functional.nll_loss(log_probs, labels).item())


def compute_calibration(probs: torch.Tensor, labels: torch.Tensor, log_probs: torch.Tensor) -> CalibrationMetrics:
    return CalibrationMetrics(
        ece=expected_calibration_error(probs, labels),
        brier=brier_score(probs, labels),
        nll=negative_log_likelihood(log_probs, labels),
    )
