# Failure Anticipation Networks (FAN)

> Neural nets that predict their own mistakes by emitting answers, calibrated confidences, hallucination scores, and risk-aware policies.

## Highlights
- **C-inspired modularity** implemented in Python/PyTorch: explicit tensor "structs" route data between heads.
- **Epistemic + aleatoric uncertainty** via MC dropout and variance regression.
- **Behavioral hallucination predictor** trained on synthetic drift signals and latent geometry.
- **Policy layer with early stopping** that halts or escalates when the model expresses self-doubt.
- **Research artifact**: reproducible training/eval scripts and a LaTeX paper (`paper/fan_paper.tex`).

## Repository Layout
```
F.A.N/
├── src/fan/
│   ├── core/          # Model, structs, trainer
│   ├── analysis/      # Uncertainty + hallucination utilities
│   ├── control/       # Early-stopping policies
│   ├── data/          # Synthetic dataset generator
│   └── experiments/   # Training / evaluation scripts
├── paper/             # LaTeX research paper
├── README.md
├── DESIGN.md          # High-level blueprint
├── LICENSE            # MIT License (AmirHossein Rasti)
└── .gitignore
```

## Getting Started
1. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # Windows PowerShell
   pip install torch numpy
   ```
2. Run training on the synthetic benchmark:
   ```bash
   python -m fan.experiments.train_fan
   ```
   Artifacts (checkpoint + history) land in `artifacts/`.
3. Evaluate a trained checkpoint:
   ```bash
   python -m fan.experiments.eval_fan --checkpoint artifacts/fan.pt
   ```

## Research Paper
Compile `paper/fan_paper.tex` with LaTeX (e.g., `pdflatex`). The manuscript documents the motivation, architecture, metrics, and ethical framing of FAN.

## License
MIT License © AmirHossein Rasti. See [LICENSE](LICENSE).
