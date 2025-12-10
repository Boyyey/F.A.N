"""
Core Failure Anticipation Network module definitions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch import nn
from torch.nn import functional as F

from .structs import HallucinationPacket, PredictionPacket, TensorStruct, UncertaintyPacket


@dataclass
class FANConfig:
    input_dim: int
    hidden_dim: int = 128
    num_classes: int = 3
    dropout: float = 0.1
    risk_classes: int = 3


class StochasticMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            if isinstance(layer, nn.Dropout):
                if self.training:
                    x = layer(x)
                else:
                    x = F.dropout(x, layer.p, training=True)
            else:
                x = layer(x)
        return x


class FailureAnticipationNet(nn.Module):
    """
    Multi-head network that predicts answers, uncertainty, hallucinations, and risk.
    """

    def __init__(self, config: FANConfig):
        super().__init__()
        self.config = config
        self.encoder = StochasticMLP(config.input_dim, config.hidden_dim, config.dropout)
        self.pred_head = nn.Linear(config.hidden_dim, config.num_classes)
        self.aleatoric_head = nn.Linear(config.hidden_dim, 1)
        self.hallu_head = nn.Linear(config.hidden_dim, 2)
        self.risk_head = nn.Linear(config.hidden_dim, config.risk_classes)

    def forward(self, batch: TensorStruct) -> Dict[str, torch.Tensor]:
        features = self.encoder(batch.features)
        logits = self.pred_head(features)
        probs = logits.softmax(dim=-1)
        aleatoric = F.softplus(self.aleatoric_head(features))
        hallu_logits = self.hallu_head(features)
        risk_logits = self.risk_head(features)
        return {
            "features": features,
            "logits": logits,
            "probabilities": probs,
            "aleatoric": aleatoric,
            "hallucination_logits": hallu_logits,
            "risk_logits": risk_logits,
        }

    @torch.no_grad()
    def inference(
        self,
        batch: TensorStruct,
        mc_samples: int = 20,
    ) -> Dict[str, object]:
        self.eval()
        preds = []
        representations = []
        aleatoric = []
        hallu = []
        risk = []
        for _ in range(mc_samples):
            outputs = self.forward(batch)
            preds.append(outputs["probabilities"])
            representations.append(outputs["features"])
            aleatoric.append(outputs["aleatoric"])
            hallu.append(outputs["hallucination_logits"])
            risk.append(outputs["risk_logits"])
        probs = torch.stack(preds).mean(0)
        epistemic = torch.stack(preds).var(0)
        aleatoric_mean = torch.stack(aleatoric).mean(0)
        entropy = (-probs * (probs.clamp_min(1e-8)).log()).sum(dim=-1, keepdim=True)
        confidence = probs.max(dim=-1, keepdim=True).values
        hallucination_prob = torch.stack(hallu).softmax(-1).mean(0)
        latent_distance = torch.stack(representations).mean(0).norm(dim=-1, keepdim=True)
        risk_prob = torch.stack(risk).softmax(-1).mean(0)
        return {
            "prediction": PredictionPacket(
                logits=probs.log(),
                probabilities=probs,
                representation=torch.stack(representations).mean(0),
            ),
            "uncertainty": UncertaintyPacket(
                epistemic=epistemic,
                aleatoric=aleatoric_mean,
                entropy=entropy,
                confidence=confidence,
            ),
            "hallucination": HallucinationPacket(
                outlier_score=hallucination_prob[:, 1:2],
                latent_distance=latent_distance,
                behavioral_flags=(hallucination_prob[:, 1] > 0.5).float().unsqueeze(-1),
            ),
            "risk": risk_prob,
        }
