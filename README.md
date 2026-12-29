# Q-TDAW: Quantum-Inspired Trust- and Drift-Aware Weighting for Byzantine-Resilient Federated Intrusion Detection

Official implementation, five-trial experimental logs, figure-generation scripts, and LaTeX manuscript sources for:

> **Q-TDAW: Quantum-Inspired Trust- and Drift-Aware Weighting for Byzantine-Resilient Federated Intrusion Detection in Non-Stationary IoT Networks**  
> Pouya Derakhshan Barjoei and Mahdi Laki Mahaleh

---

## Overview

Q-TDAW is a server-side, $f$-agnostic, and root-data-free aggregation framework for Byzantine-resilient Federated Intrusion Detection Systems (FIDS) under concurrent Non-IID concept drift and adaptive poisoning. It combines:
1. **Tri-Channel Leave-One-Out (LOO) Interferometry** (classifier-head directional opposition, full-update Euclidean energy excess, and Fisher-$z$ lower semi-MAD phase-locking).
2. **Born-Rule Interference Weighting** ($\cos^2(\phi_i/2)$ and $\sin^2(\phi_i/2)$) evaluated analytically on classical hardware.
3. **Drift-Protected Unitary $R_y$ Trust-State Evolution** to preserve honest drifting clients while suppressing malicious updates.
4. **Worst-Case Median-Norm Capping** ($\kappa = 1.6\times$ median client update norm).

> **Note on Privacy & Scope:** No physical quantum hardware or QPU speedup is claimed. Because LOO interferometry inspects individual client updates $\{\Delta_i^{(t)}\}$, Q-TDAW is not directly compatible with black-box secure aggregation that conceals per-client updates.

---

## Repository Structure

```text
Q-TDAW-FIDS/
├── main.tex                          # Complete IEEEtran manuscript (v3.5)
├── tables_qtdaw_v3.tex               # Auto-formatted LaTeX tables (Tables I–VIII)
├── references.bib                    # Verified BibTeX library (43 references)
├── run_q1_experiments.py             # FoolsGold ALIE & 3-param sensitivity runner
├── figures/
│   ├── fig0_architecture.pdf
│   ├── fig1_round_dynamics.pdf
│   ├── fig2_malw_vs_hdrw_tradeoff.pdf
│   ├── fig3_ablation_study.pdf
│   ├── fig4_failure_mode_lf_t4.pdf
│   └── fig5_sensitivity_analysis.pdf # 3-parameter sensitivity sweep (5 trials)
└── results/
    ├── results_foolsgold_alie_5t.csv # FoolsGold vs. Q-TDAW under ALIE (5 trials)
    └── results_sensitivity_5t.csv    # 80-trial sensitivity sweep CSV
```

---

## Environment & Hardware

All experiments were executed using PyTorch on a CUDA-enabled GPU (Google Colab T4):
- **Python:** 3.10+
- **Core Packages:** `torch`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`

Install dependencies with:
```bash
pip install torch numpy pandas scikit-learn scipy matplotlib
```

---

## Dataset Manifest (CIC-IoT-2023)

This study uses a fixed, reproducible subset of **9 CSV shard files** ($60{,}568$ flows total, $46$ tabular traffic features, $4$ classes capped at $20{,}000$ per class with seed `42`):
- `part-00000.csv`
- `part-00001.csv`
- `part-00002.csv`
- `part-00004.csv`
- `part-00005.csv`
- `part-00006.csv`
- `part-00007.csv`
- `part-00008.csv`
- `part-00009.csv`

*(Note: `part-00003.csv` was omitted from the fixed local subset prior to experimentation; the exact same 9-shard manifest is shared across all baselines and trials.)*

- **Class Distribution:** Class 0 (*Benign*: 20,000), Class 1 (*DDoS-SYN_Flood*: 20,000), Class 2 (*Mirai-greeth*: 20,000), Class 3 (*DictionaryBruteForce*: 568 / 0.94%).
- **FLTrust Root Set:** 296 disjoint reference samples ($80/80/80/56$).
- **Client Pool:** $N = 20$ clients, Dirichlet Non-IID ($\alpha = 0.3$), local split $70\%/15\%/15\%$ (train/val/test).

---

## Reproducing the Q1 Experiments

To reproduce the 5-trial **FoolsGold vs. Q-TDAW (ALIE Collusion)** comparison and the **80-trial Hyperparameter Sensitivity Sweep** ($\lambda_\phi$, $\gamma_{\mathrm{prot}}$, $\kappa$):

```bash
python run_q1_experiments.py
```

This script generates:
- `results_foolsgold_alie_5t.csv`
- `results_sensitivity_5t.csv`
- `fig5_sensitivity_analysis.pdf`

---

## Key Empirical Results Summary

| Scenario | Metric | Baseline | Q-TDAW (Ours) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **ALIE Collusion (30% Mal.)** | MalW (%) | Multi-Krum ($f=6$): `42.86 ± 0.00%` | **`0.00 ± 0.00%`** | $p_{\mathrm{Holm}} < 0.05$ |
| **ALIE Collusion (vs. FoolsGold)** | MalW (%) | FoolsGold: `10.88 ± 5.53%` | **`0.00 ± 0.00%`** | $p = 0.0117$, $d = -1.97$ |
| **Adaptive Sign-Flip (30% Mal.)** | MalW (%) | Multi-Krum ($f=6$): `10.00 ± 4.04%` | **`3.38 ± 1.82%`** | HDrW: `37.86 ± 10.22%` |
| **Adaptive Label-Flip (30% Mal.)** | Post-F1 (%) | FLTrust: `79.97 ± 2.40%` | `75.05 ± 18.58%` | Outlier Trial 4 documented |
| **Drift-Only Control (0% Mal.)** | Post-F1 (%) | FedAvg: `83.33 ± 1.55%` | `83.22 ± 1.45%` | No sig. diff. detected |

---

## Citation

If you use this code or data in your research, please cite:
```bibtex
@article{barjoei2026qtdaw,
  title={Q-TDAW: Quantum-Inspired Trust- and Drift-Aware Weighting for Byzantine-Resilient Federated Intrusion Detection in Non-Stationary IoT Networks},
  author={Barjoei, Pouya Derakhshan and Mahaleh, Mahdi Laki},
  year={2026}
}
```

## License

This repository is released under the **MIT License**.