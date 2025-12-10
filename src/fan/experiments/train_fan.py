"""
Experiment script for training Failure Anticipation Networks.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from fan.core.model import FANConfig
from fan.core.trainer import FANTrainer, TrainerConfig
from fan.control.policies import PolicyConfig
from fan.data.synthetic import SyntheticConfig


def main():
    model_config = FANConfig(input_dim=16, hidden_dim=128, num_classes=3, risk_classes=3)
    data_config = SyntheticConfig(num_samples=5000, input_dim=16, num_classes=3)
    trainer_config = TrainerConfig(epochs=10, batch_size=128, learning_rate=2e-3)
    policy_config = PolicyConfig(
        confidence_threshold=0.65,
        entropy_threshold=0.8,
        hallucination_threshold=0.45,
        risk_cost_threshold=0.5,
    )
    trainer = FANTrainer(model_config, data_config, trainer_config, policy_config)

    trainer.fit()
    trainer.save()
    history = trainer.export_history()
    Path(trainer_config.artifact_dir).mkdir(parents=True, exist_ok=True)
    history_path = Path(trainer_config.artifact_dir) / "history.json"
    with history_path.open("w", encoding="utf-8") as fp:
        json.dump(history, fp, indent=2)
    print(f"Saved training history to {history_path}")


if __name__ == "__main__":
    torch.manual_seed(42)
    main()
