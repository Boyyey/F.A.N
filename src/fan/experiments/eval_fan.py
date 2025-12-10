"""
Evaluation script for trained FAN checkpoints.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from fan.control.policies import PolicyConfig, triage_decision
from fan.core.model import FANConfig, FailureAnticipationNet
from fan.core.structs import TensorStruct
from fan.data.synthetic import SyntheticConfig, SyntheticFailureDataset, train_val_split


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Failure Anticipation Networks.")
    parser.add_argument("--checkpoint", type=str, default="artifacts/fan.pt", help="Path to checkpoint.")
    parser.add_argument("--mc-samples", type=int, default=50, help="Monte Carlo samples for uncertainty.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location=args.device)
    model_config = FANConfig(**checkpoint["model_config"])
    data_config = SyntheticConfig(**checkpoint["data_config"])
    model = FailureAnticipationNet(model_config).to(args.device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    dataset = SyntheticFailureDataset(data_config)
    _, val_ds = train_val_split(dataset)
    loader = torch.utils.data.DataLoader(val_ds, batch_size=256, shuffle=False, collate_fn=lambda b: {
        "features": torch.stack([row["features"] for row in b]),
        "label": torch.stack([row["label"] for row in b]),
        "drift": torch.stack([row["drift"] for row in b]),
        "hallucination": torch.stack([row["hallucination"] for row in b]),
        "risk": torch.stack([row["risk"] for row in b]),
    })

    metrics = {
        "accuracy": 0.0,
        "hallucination_accuracy": 0.0,
        "risk_accuracy": 0.0,
        "samples": 0,
        "policy_counts": {},
    }
    policy_config = PolicyConfig()
    policy_counts = {}

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(args.device) for k, v in batch.items()}
            packet = model.inference(
                TensorStruct(features=batch["features"], targets=batch["label"]),
                mc_samples=args.mc_samples,
            )
            probs = packet["prediction"].probabilities
            preds = probs.argmax(dim=-1)
            hallu_preds = packet["hallucination"].behavioral_flags.squeeze(-1).long()
            risk_preds = packet["risk"].argmax(dim=-1)

            metrics["accuracy"] += (preds == batch["label"]).sum().item()
            metrics["hallucination_accuracy"] += (hallu_preds == batch["hallucination"]).sum().item()
            metrics["risk_accuracy"] += (risk_preds == batch["risk"]).sum().item()
            metrics["samples"] += batch["label"].size(0)

            decisions = triage_decision(
                packet["uncertainty"],
                packet["hallucination"],
                packet["risk"],
                policy_config,
            )
            for policy in decisions.values():
                policy_counts[policy.value] = policy_counts.get(policy.value, 0) + 1

    metrics["accuracy"] /= metrics["samples"]
    metrics["hallucination_accuracy"] /= metrics["samples"]
    metrics["risk_accuracy"] /= metrics["samples"]
    metrics["policy_counts"] = policy_counts

    out_path = Path(args.checkpoint).with_suffix(".eval.json")
    with out_path.open("w", encoding="utf-8") as fp:
        json.dump(metrics, fp, indent=2)
    print(f"Saved evaluation metrics to {out_path}")


if __name__ == "__main__":
    main()
