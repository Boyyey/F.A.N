"""
Training and evaluation utilities for Failure Anticipation Networks.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader

from fan.analysis.uncertainty import CalibrationMetrics, compute_calibration
from fan.control.policies import PolicyConfig, triage_decision
from fan.core.model import FANConfig, FailureAnticipationNet
from fan.core.structs import TensorStruct
from fan.data.synthetic import SyntheticConfig, SyntheticFailureDataset, train_val_split


def collate_records(batch):
    features = torch.stack([record["features"] for record in batch])
    labels = torch.stack([record["label"] for record in batch])
    drift = torch.stack([record["drift"] for record in batch])
    hallucination = torch.stack([record["hallucination"] for record in batch])
    risk = torch.stack([record["risk"] for record in batch])
    return {
        "features": features,
        "label": labels,
        "drift": drift,
        "hallucination": hallucination,
        "risk": risk,
    }


@dataclass
class TrainerConfig:
    epochs: int = 50
    batch_size: int = 64
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    mc_samples: int = 20
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    artifact_dir: str = "artifacts"
    loss_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "task": 1.0,
            "aleatoric": 0.2,
            "hallucination": 0.6,
            "risk": 0.6,
        }
    )


class FANTrainer:
    def __init__(
        self,
        model_config: FANConfig,
        data_config: SyntheticConfig,
        trainer_config: TrainerConfig,
        policy_config: PolicyConfig | None = None,
    ):
        self.model_config = model_config
        self.data_config = data_config
        self.config = trainer_config
        self.policy_config = policy_config or PolicyConfig()
        self.device = torch.device(self.config.device)
        self.model = FailureAnticipationNet(model_config).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        dataset = SyntheticFailureDataset(data_config)
        self.train_ds, self.val_ds = train_val_split(dataset)
        self.train_loader = DataLoader(
            self.train_ds,
            batch_size=self.config.batch_size,
            shuffle=True,
            collate_fn=collate_records,
        )
        self.val_loader = DataLoader(
            self.val_ds,
            batch_size=self.config.batch_size,
            shuffle=False,
            collate_fn=collate_records,
        )
        self.criterion_task = nn.CrossEntropyLoss()
        self.criterion_binary = nn.BCEWithLogitsLoss()
        self.criterion_risk = nn.CrossEntropyLoss()
        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "val_accuracy": [],
        }

    def _to_device(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {k: v.to(self.device) for k, v in batch.items()}

    def _build_tensor_struct(self, batch: Dict[str, torch.Tensor]) -> TensorStruct:
        return TensorStruct(features=batch["features"], targets=batch["label"])

    def _forward_losses(self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        losses = {
            "task": self.criterion_task(outputs["logits"], batch["label"]),
            "aleatoric": nn.functional.mse_loss(outputs["aleatoric"].squeeze(-1), batch["drift"]),
            "hallucination": self.criterion_task(outputs["hallucination_logits"], batch["hallucination"]),
            "risk": self.criterion_risk(outputs["risk_logits"], batch["risk"]),
        }
        total = sum(self.config.loss_weights[key] * loss for key, loss in losses.items())
        losses["total"] = total
        return losses

    def train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        for batch in self.train_loader:
            batch = self._to_device(batch)
            tensor_struct = self._build_tensor_struct(batch)
            outputs = self.model(tensor_struct)
            losses = self._forward_losses(outputs, batch)
            self.optimizer.zero_grad()
            losses["total"].backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()
            total_loss += losses["total"].item()
        return total_loss / len(self.train_loader)

    @torch.no_grad()
    def evaluate(self) -> Tuple[float, Dict[str, float], CalibrationMetrics, Dict[str, int]]:
        self.model.eval()
        total_loss = 0.0
        correct = 0
        hallu_correct = 0
        risk_correct = 0
        n_samples = 0
        prob_list = []
        log_prob_list = []
        label_list = []
        policy_counter = Counter()

        for batch in self.val_loader:
            batch = self._to_device(batch)
            tensor_struct = self._build_tensor_struct(batch)
            outputs = self.model(tensor_struct)
            losses = self._forward_losses(outputs, batch)
            total_loss += losses["total"].item()

            inference = self.model.inference(tensor_struct, mc_samples=self.config.mc_samples)
            probs = inference["prediction"].probabilities
            log_probs = inference["prediction"].logits
            preds = probs.argmax(dim=-1)
            hallu_preds = inference["hallucination"].behavioral_flags.squeeze(-1).long()
            risk_preds = inference["risk"].argmax(dim=-1)

            correct += (preds == batch["label"]).sum().item()
            hallu_correct += (hallu_preds == batch["hallucination"]).sum().item()
            risk_correct += (risk_preds == batch["risk"]).sum().item()
            n_samples += batch["label"].size(0)

            prob_list.append(probs.cpu())
            log_prob_list.append(log_probs.cpu())
            label_list.append(batch["label"].cpu())

            decisions = triage_decision(
                inference["uncertainty"],
                inference["hallucination"],
                inference["risk"],
                self.policy_config,
            )
            policy_counter.update(decisions.values())

        avg_loss = total_loss / len(self.val_loader)
        accuracy = correct / n_samples
        hallu_accuracy = hallu_correct / n_samples
        risk_accuracy = risk_correct / n_samples
        calibration = compute_calibration(
            torch.cat(prob_list),
            torch.cat(label_list),
            torch.cat(log_prob_list),
        )
        policy_counts = {policy.value: count for policy, count in policy_counter.items()}
        metrics = {
            "accuracy": accuracy,
            "hallucination_accuracy": hallu_accuracy,
            "risk_accuracy": risk_accuracy,
        }
        return avg_loss, metrics, calibration, policy_counts

    def fit(self):
        for epoch in range(1, self.config.epochs + 1):
            train_loss = self.train_epoch()
            val_loss, metrics, _, _ = self.evaluate()
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_accuracy"].append(metrics["accuracy"])
            print(
                f"[Epoch {epoch:03d}] train_loss={train_loss:.4f} "
                f"val_loss={val_loss:.4f} val_acc={metrics['accuracy']:.4f}"
            )

    def save(self, file_name: str = "fan.pt"):
        Path(self.config.artifact_dir).mkdir(parents=True, exist_ok=True)
        path = Path(self.config.artifact_dir) / file_name
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "model_config": self.model_config.__dict__,
                "data_config": self.data_config.__dict__,
                "trainer_config": self.config.__dict__,
            },
            path,
        )
        print(f"Saved checkpoint to {path}")

    def export_history(self) -> Dict[str, List[float]]:
        return self.history
