"""
Behavioral hallucination detection utilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch


@dataclass
class HallucinationMetrics:
    mean_distance: float
    exceed_rate: float
    auc_proxy: float


def latent_mahalanobis(features: torch.Tensor, reference_mean: torch.Tensor, inv_cov: torch.Tensor) -> torch.Tensor:
    diff = features - reference_mean
    return torch.diag(diff @ inv_cov @ diff.t()).unsqueeze(-1)


def behavioral_flags(distance: torch.Tensor, threshold: float) -> torch.Tensor:
    return (distance > threshold).float()


def compute_metrics(distance: torch.Tensor, flags: torch.Tensor) -> HallucinationMetrics:
    mean_distance = float(distance.mean().item())
    exceed_rate = float(flags.mean().item())
    auc_proxy = float((distance * flags).mean().item())
    return HallucinationMetrics(mean_distance, exceed_rate, auc_proxy)


def build_reference_statistics(latents: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    mean = latents.mean(dim=0, keepdim=True)
    cov = torch.from_numpy(torch.cov(latents.T)).to(latents.device)
    inv_cov = torch.linalg.pinv(cov + 1e-4 * torch.eye(cov.size(0), device=cov.device))
    return mean, inv_cov
