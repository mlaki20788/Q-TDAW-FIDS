# Q-TDAW: Quantum-Inspired Interferometric Trust- and Drift-Aware Aggregation

Official code, experimental CSV logs, figures, and IEEE LaTeX tables for:
> **Q-TDAW: Quantum-Inspired Interferometric Trust- and Drift-Aware Aggregation for Byzantine-Resilient Federated Intrusion Detection in Non-Stationary IoT Networks**

## Repository Structure
- `step3_qtdaw_v3.py` — Full PyTorch implementation of Q-TDAW v3.2, all baselines (`FedAvg`, `FedProx`, `FedTrust`, `XAI-FedIDS`, `Multi-Krum`, `Trimmed Mean`, `FLTrust`), ablations (`No Phase`, `Linear-TDAW`, `No Mem`, `No Cap`), controlled subspace drift + ISAC jitter, and adaptive poisoning attacks.
- `results/` — Verified 5-trial summary and round-by-round CSV logs (`adaptive_sign_flip`, `alie`, `adaptive_label_flip`, `none` drift-only control, and oracle `f=6` sensitivity).
- `figures/` — Vector PDF/PNG figures (`fig0`–`fig4`) and auto-generated IEEE LaTeX tables (`tables_qtdaw_v3.tex`).
- `requirements.txt` — Python dependencies.

## Dataset
Raw dataset files are not redistributed here due to file size limits. Download **CIC-IoT-2023** from the official Canadian Institute for Cybersecurity release (or its Kaggle mirror) and place these exact 9 CSV shards into a local directory (e.g., `./data/ciciot2023/`):
- `part-00000`, `part-00001`, `part-00002`, and `part-00004` through `part-00009`.

## Reproducing the Experiments
```bash
pip install -r requirements.txt

# Adaptive Sign-Flip (30% malicious, 25% honest drift, 5 trials)
python step3_qtdaw_v3.py --data_dir ./data/ciciot2023 --dataset ciciot2023 \
  --n_clients 20 --alpha 0.3 --n_drifting 8 --n_malicious 6 \
  --drift_type abrupt --attack adaptive_sign_flip --trials 1,2,3,4,5 \
  --rounds 20 --r0 10 --w_cal 5 --epochs 3 --isac_jitter 0.10 \
  --lambda_phi 1.0 --norm_cap_mult 1.6 --out_prefix final_sf_5t

# Replace --attack with: alie | adaptive_label_flip | none
```

## License
Choose a license (e.g., MIT) via GitHub's *Add file -> Create new file -> LICENSE* if you want explicit reuse terms.
