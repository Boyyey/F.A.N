"""
Decision policies for early stopping / escalation based on FAN outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch

from fan.core.structs import ActionPolicy, HallucinationPacket, UncertaintyPacket


@dataclass
class PolicyConfig:
    confidence_threshold: float = 0.55
    entropy_threshold: float = 0.9
    hallucination_threshold: float = 0.4
    risk_cost_threshold: float = 0.45


def triage_decision(
    uncertainty: UncertaintyPacket,
    hallucination: HallucinationPacket,
    risk_prob: torch.Tensor,
    config: PolicyConfig,
) -> Dict[str, ActionPolicy]:
    decisions = {}
    confidence_mask = uncertainty.confidence.squeeze(-1) < config.confidence_threshold
    entropy_mask = uncertainty.entropy.squeeze(-1) > config.entropy_threshold
    hallu_mask = hallucination.outlier_score.squeeze(-1) > config.hallucination_threshold
    risk_mask = risk_prob[:, -1] > config.risk_cost_threshold
    for idx in range(confidence_mask.size(0)):
        if hallu_mask[idx] or risk_mask[idx]:
            decisions[idx] = ActionPolicy.ESCALATE
        elif confidence_mask[idx] or entropy_mask[idx]:
            decisions[idx] = ActionPolicy.HALT
        else:
            decisions[idx] = ActionPolicy.CONTINUE
    return decisions
