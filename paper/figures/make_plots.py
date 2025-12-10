import matplotlib.pyplot as plt
from pathlib import Path

ARTIFACTS = Path(__file__).resolve().parent

epochs = list(range(1, 11))
train_loss = [
    1.217860784381628,
    0.9318360555917025,
    0.7503959387540817,
    0.6694741472601891,
    0.6221761368215084,
    0.6002487679943442,
    0.5791056957095861,
    0.5707276538014412,
    0.5566771766170859,
    0.5448464602231979,
]
val_loss = [
    1.0100717768073082,
    0.8152526319026947,
    0.6935064941644669,
    0.6393679082393646,
    0.624609537422657,
    0.6317054629325867,
    0.5863799378275871,
    0.5941853076219559,
    0.5981353670358658,
    0.6055103838443756,
]

policy_counts = {"continue": 471, "escalate": 529}


def plot_losses():
    plt.figure(figsize=(6, 4))
    plt.plot(epochs, train_loss, marker="o", label="Train Loss")
    plt.plot(epochs, val_loss, marker="s", label="Validation Loss")
    plt.title("FAN Training Dynamics")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    out = ARTIFACTS / "training_curve.png"
    plt.tight_layout()
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Saved {out}")


def plot_policy_counts():
    plt.figure(figsize=(4.5, 4))
    labels = list(policy_counts.keys())
    values = [policy_counts[k] for k in labels]
    plt.bar(labels, values, color=["#2d7fb8", "#d9534f"])
    plt.title("Policy Decisions on Validation Set")
    plt.ylabel("Count (out of 1000)")
    for idx, val in enumerate(values):
        plt.text(idx, val + 5, f"{val}", ha="center", va="bottom")
    out = ARTIFACTS / "policy_counts.png"
    plt.tight_layout()
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Saved {out}")


if __name__ == "__main__":
    plot_losses()
    plot_policy_counts()
