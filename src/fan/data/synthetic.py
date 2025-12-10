"""
Synthetic dataset generator for Failure Anticipation Networks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
from torch.utils.data import Dataset


@dataclass
class SyntheticConfig:
    num_samples: int = 4000
    input_dim: int = 16
    num_classes: int = 3
    seed: int = 13
    min_noise_scale: float = 0.4
    max_noise_scale: float = 2.0
    hallucination_threshold: float = 1.2
    risk_bins: Tuple[float, float] = (0.9, 1.4)


def make_latent_clusters(config: SyntheticConfig) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(config.seed)
    centers = torch.randn(config.num_classes, config.input_dim) * 4
    labels = torch.randint(0, config.num_classes, (config.num_samples,))
    noise = torch.randn(config.num_samples, config.input_dim)
    scales = torch.linspace(config.min_noise_scale, config.max_noise_scale, steps=config.num_samples).unsqueeze(1)
    features = centers[labels] + noise * scales
    drift_score = scales.squeeze(1)
    return features.float(), labels.long(), drift_score.float()


class SyntheticFailureDataset(Dataset):
    def __init__(self, config: SyntheticConfig):
        features, labels, drift = make_latent_clusters(config)
        self.features = features
        self.labels = labels
        self.drift = drift
        self.hallucination = (drift > config.hallucination_threshold).long()
        bins = torch.tensor(config.risk_bins, dtype=torch.float32)
        self.risk_class = torch.bucketize(drift, boundaries=bins).long()

    def __len__(self) -> int:
        return self.features.size(0)

    def __getitem__(self, idx: int):
        return {
            "features": self.features[idx],
            "label": self.labels[idx],
            "drift": self.drift[idx],
            "hallucination": self.hallucination[idx],
            "risk": self.risk_class[idx],
        }


def train_val_split(dataset: SyntheticFailureDataset, val_ratio: float = 0.2):
    n_val = int(len(dataset) * val_ratio)
    indices = torch.randperm(len(dataset))
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]
    return torch.utils.data.Subset(dataset, train_idx), torch.utils.data.Subset(dataset, val_idx)
