# Q-TDAW: Quantum-Inspired Trust- and Drift-Aware Weighting for Byzantine-Resilient Federated IDS

Official implementation, multi-trial benchmark logs, figures, and LaTeX source for:
**"Q-TDAW: Quantum-Inspired Trust- and Drift-Aware Weighting for Byzantine-Resilient Federated Intrusion Detection in Non-Stationary IoT Networks"**

## Repository Structure

Q-TDAW-FIDS/
- `step3_qtdaw_v3.py` — Main CIC-IoT-2023 benchmark (5 trials)
- `benchmark_ciciomt2024_v2.py` — CIC-IoMT-2024 benchmark with modern baselines (FoolsGold, RFA, Bucketing-Krum)
- `benchmark_gradual_ipm.py` — Gradual drift + Inner Product Manipulation (IPM) evaluation
- `benchmark_foolsgold_n10.py` — Standalone matched n=10 ALIE comparison vs. FoolsGold
- `eval_safety_ciciomt2024.py` — Minority-class recall (C3-Rec) and Attack-to-Benign (A->B) on CIC-IoMT-2024
- `sensitivity_grid_ciciomt2024.py` — 2x2x2 multi-parameter interaction grid sweep
- `test_noisy_alie.py` — Noise-perturbed ALIE evaluation
- `results/` — Raw CSV logs for all experiments
- `figures/` — Generated PDF figures used in the manuscript
- `tables_qtdaw_v3.tex` — LaTeX tables for CIC-IoT-2023
- `table_ciciomt2024_v2.tex` — LaTeX table for CIC-IoMT-2024
- `main.tex` — Full IEEEtran manuscript source
- `references.bib` — Bibliography
- `requirements.txt` — Python dependencies

## Datasets
- **CIC-IoT-2023**: 9 CSV shards (`part-00000`–`part-00002`, `part-00004`–`part-00009`; 60,568 flows, 46 features, 4 classes).
- **CIC-IoMT-2024**: 7 CSV files from `WiFi_and_MQTT/train/` (`Benign_train`, `MQTT-DDoS-Connect_Flood_train`, `TCP_IP-DDoS-SYN` [4 files], `ARP_Spoofing_train`; 75,338 flows, 39 features, 4 classes).

All global standardization scalers and class weights are fit strictly on the union of client training splits after Dirichlet partitioning (alpha = 0.3).

## Reproducing Key Experiments

```bash
pip install -r requirements.txt

# CIC-IoMT-2024 modern baselines (FoolsGold, RFA, Bucketing-Krum)
python benchmark_ciciomt2024_v2.py

# Gradual drift & IPM attack
python benchmark_gradual_ipm.py

# Matched n=10 FoolsGold vs. Q-TDAW ALIE comparison
python benchmark_foolsgold_n10.py

# CIC-IoMT-2024 safety metrics (C3-Rec & A->B)
python eval_safety_ciciomt2024.py

# Multi-parameter interaction sensitivity grid
python sensitivity_grid_ciciomt2024.py

# Noise-perturbed ALIE
python test_noisy_alie.py
