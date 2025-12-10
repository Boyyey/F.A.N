# Failure Anticipation Networks (FAN) – Project Blueprint

## Objectives
1. **Neural self-evaluation** – A model that predicts task answers *and* its own failure probability.
2. **C-based architectural discipline** – Deterministic module graph, explicit memory passing, and struct-like data containers while implementing in Python (for rapid experimentation).
3. **Three meta-predictions per query**
   - **Self-confidence score** (probability of correctness)
   - **Self-uncertainty estimate** (epistemic + aleatoric decomposition)
   - **Risk evaluation** (task-specific cost-aware failure risk)
4. **Behavioral hallucination predictor** – Detects when the answer distribution diverges from training data manifolds.
5. **Early-stopping on self-doubt** – Inference halts or escalates whenever predicted failure risk crosses a policy threshold.

## High-Level Architecture
```
┌─────────────────────────────────────────────────────────────┐
│                    Failure Anticipation Network             │
├─────────────────────────────────────────────────────────────┤
│ InputAdapter → FeatureEncoder → TaskHead                    │
│                      ↘                                      │
│               UncertaintyHead (MC-dropout + ensemble)       │
│               HallucinationHead (behavioral detector)       │
│               RiskHead (cost-sensitive classifier)          │
│                                                             │
│ ControlFlow: EarlyStopController monitors heads + policies  │
└─────────────────────────────────────────────────────────────┘
```

### Modules (Python packages under `src/`)
1. **`fan/core/structs.py`**
   - `TensorStruct`, `PredictionPacket`, `UncertaintyPacket`, `RiskPacket`
   - Mimic C-style structs with typed `NamedTuple`/`dataclass` definitions.
2. **`fan/core/model.py`**
   - `FailureAnticipationNet` built with PyTorch
   - Encoder + multitask heads, MC-dropout for epistemic uncertainty
3. **`fan/analysis/uncertainty.py`**
   - Functions for epistemic/aleatoric decomposition using stochastic forward passes
   - Calibration metrics (ECE, Brier score)
4. **`fan/analysis/hallucination.py`**
   - Behavioral detectors using latent distance + density estimation
5. **`fan/control/policies.py`**
   - Early-stopping policies (threshold-based, Bayesian risk minimization)
6. **`experiments/`**
   - Training/inference scripts
   - Synthetic benchmark dataset generation for demonstration

### Data Flow Contracts
- **InputAdapter** – Cleans and batches task features → `TensorStruct`
- **Model forward** – Returns `PredictionPacket`
- **Uncertainty routines** – Produce `UncertaintyPacket`
- **Risk head + policy** – `RiskPacket` with recommended action (continue / halt / escalate)

## Minimum Viable Demo
1. Synthetic QA dataset (tabular semantics + text stub) to illustrate concept.
2. Lightweight PyTorch trainer with logging (Weights & Biases optional stub).
3. Evaluation notebook/pipeline generating metrics + plots for paper.

## Research Paper (LaTeX in `paper/`)
- Abstract, Introduction, Related Work (uncertainty, calibration, hallucination detection).
- FAN architecture section with diagrams (TikZ + descriptive tables).
- Experiments on synthetic tasks + ablations.
- Discussion + future work + ethical considerations.

## Deliverables
- Python package under `src/`
- `.gitignore`, `README.md`, `LICENSE`
- `paper/fan_paper.tex` + figures/data references
- Repro scripts: `train_fan.py`, `eval_fan.py`.

## Open Questions / Next Steps
1. Choose synthetic dataset spec (structured classification vs QA).
2. Determine ensemble size vs MC-dropout budget.
3. Define hallucination heuristics (latent Mahalanobis vs autoencoder error).
4. Design policy thresholds for early stop vs escalate.
