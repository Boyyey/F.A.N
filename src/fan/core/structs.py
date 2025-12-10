"""
C-inspired struct definitions for Failure Anticipation Networks.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Sequence, Tuple

import torch


class ActionPolicy(str, Enum):
    CONTINUE = "continue"
    HALT = "halt"
    ESCALATE = "escalate"


@dataclass
class TensorStruct:
    """
    Minimal wrapper that mimics a C-style struct for tensors.
    """

    features: torch.Tensor
    targets: Optional[torch.Tensor] = None
    metadata: Optional[Dict[str, torch.Tensor]] = None


@dataclass
class PredictionPacket:
    logits: torch.Tensor
    probabilities: torch.Tensor
    representation: torch.Tensor


@dataclass
class UncertaintyPacket:
    epistemic: torch.Tensor
    aleatoric: torch.Tensor
    entropy: torch.Tensor
    confidence: torch.Tensor


@dataclass
class HallucinationPacket:
    outlier_score: torch.Tensor
    latent_distance: torch.Tensor
    behavioral_flags: torch.Tensor


@dataclass
class RiskPacket:
    expected_cost: torch.Tensor
    risk_class: torch.Tensor
    policy: Optional[Sequence[ActionPolicy]] = None

    def aggregate(self) -> Tuple[float, float]:
        """
        Return scalar summaries for reporting.
        """
        return (
            float(self.expected_cost.mean().item()),
            float(self.risk_class.float().mean().item()),
        )
