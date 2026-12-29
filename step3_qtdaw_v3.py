import os
import glob
import math
import time
import copy
import argparse
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score, accuracy_score
from scipy.stats import ttest_rel, wilcoxon


# -----------------------------
# 1. Reproducibility & Tensor Utilities
# -----------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_trainable_names(model: nn.Module):
    return [name for name, _ in model.named_parameters()]


def flatten_delta(local_sd, global_sd, trainable_names):
    parts = [(local_sd[k].float() - global_sd[k].float()).reshape(-1) for k in trainable_names]
    return torch.cat(parts, dim=0)


def cos_sim_vec(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> float:
    denom = float(a.norm().item() * b.norm().item()) + eps
    return float(torch.dot(a, b).item() / denom)


def apply_delta_keep_buffers(local_sd, base_sd, delta_vec: torch.Tensor, trainable_names):
    """Apply modified trainable delta while preserving local BatchNorm buffers."""
    out = {k: v.clone() for k, v in local_sd.items()}
    offset = 0
    for k in trainable_names:
        numel = base_sd[k].numel()
        shape = base_sd[k].shape
        out[k] = base_sd[k].float() + delta_vec[offset:offset + numel].reshape(shape).float()
        offset += numel
    return out


def apply_delta_with_median_buffers(local_sds, base_sd, delta_vec: torch.Tensor, trainable_names):
    """Apply server-computed coordinate-wise delta with Byzantine-robust median BN buffers."""
    out = {}
    trainable_set = set(trainable_names)
    offset = 0
    for k, v in base_sd.items():
        if k in trainable_set:
            numel = v.numel()
            out[k] = v.float() + delta_vec[offset:offset + numel].reshape(v.shape).float()
            offset += numel
        elif v.is_floating_point():
            stacked_buf = torch.stack([sd[k].float() for sd in local_sds], dim=0)
            out[k] = torch.median(stacked_buf, dim=0).values
        else:
            out[k] = local_sds[0][k].clone()
    return out


def aggregate_state_dicts(state_dicts, weights, fallback_sd=None):
    w = np.asarray(weights, dtype=np.float64)
    w = np.maximum(0.0, w)
    total = float(w.sum())
    if total <= 1e-12:
        if fallback_sd is not None:
            return {k: v.clone() for k, v in fallback_sd.items()}
        w = np.ones(len(state_dicts), dtype=np.float64) / len(state_dicts)
    else:
        w = w / total

    best_idx = int(np.argmax(w))
    out = {}
    for k in state_dicts[0].keys():
        if state_dicts[0][k].is_floating_point():
            acc = torch.zeros_like(state_dicts[0][k], dtype=torch.float32)
            for wi, sd in zip(w, state_dicts):
                if wi > 0.0:
                    acc.add_(sd[k].float(), alpha=float(wi))
            out[k] = acc
        else:
            out[k] = state_dicts[best_idx][k].clone()
    return out


# -----------------------------
# 2. Model Architecture
# -----------------------------
class IDSMLP(nn.Module):
    def __init__(self, in_features: int = 46, num_classes: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# -----------------------------
# 3. Data Loading (Synthetic OR Real CSVs)
# -----------------------------
def make_synthetic_data(seed: int = 42, n_features: int = 46):
    rng = np.random.RandomState(seed)
    counts = {0: 6000, 1: 6000, 2: 4500, 3: 600}
    centers = rng.normal(0, 1.2, size=(4, n_features))
    Xs, ys = [], []
    for cls, cnt in counts.items():
        cov_scale = rng.uniform(0.7, 1.2, size=(1, n_features))
        x_c = centers[cls] + rng.normal(0, 1.0, size=(cnt, n_features)) * cov_scale
        Xs.append(x_c)
        ys.append(np.full(cnt, cls, dtype=np.int64))
    X = np.vstack(Xs).astype(np.float32)
    y = np.concatenate(ys)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def _map_label_name(raw_name: str, dataset: str):
    s = str(raw_name).lower().strip()
    if dataset == "ciciot2023":
        if "benign" in s:
            return 0
        if ("ddos-syn_flood" in s or "ddos-syn flood" in s or "ddos-synflood" in s
                or ("ddos" in s and "syn" in s and "synonymous" not in s)):
            return 1
        if "mirai-greeth" in s or ("mirai" in s and "greeth" in s):
            return 2
        if "dictionarybrute" in s or "dictionary_brute" in s or "dictionary brute" in s:
            return 3
    elif dataset == "ciciomt2024":
        if "benign" in s:
            return 0
        if ("ddos-syn" in s or ("tcp" in s and "ddos" in s and "syn" in s)):
            return 1
        if "mqtt" in s and "ddos" in s and "publish" in s:
            return 2
        if "arp" in s and "spoof" in s:
            return 3
    return None


def load_real_csv_data(data_dir: str, dataset: str = "ciciot2023",
                       max_per_class: int = 20000, seed: int = 42):
    rng = np.random.RandomState(seed)
    csv_files = sorted(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found under {data_dir}")

    buckets_X = {0: [], 1: [], 2: [], 3: []}
    feature_cols_ref = None

    for path in csv_files:
        try:
            sample_df = pd.read_csv(path, nrows=5, low_memory=False)
        except Exception:
            continue
        label_col = next((c for c in sample_df.columns if c.strip().lower() in ("label", "class", "attack_type")), None)
        file_cls = _map_label_name(os.path.basename(path), dataset) if label_col is None else None
        if label_col is None and file_cls is None:
            continue

        for chunk in pd.read_csv(path, chunksize=100000, low_memory=False):
            if label_col is not None:
                mapped = chunk[label_col].map(lambda v: _map_label_name(v, dataset))
                chunk = chunk[mapped.notna()].copy()
                if len(chunk) == 0:
                    continue
                y_chunk = mapped[mapped.notna()].astype(np.int64).values
                feat_df = chunk.drop(columns=[label_col])
            else:
                y_chunk = np.full(len(chunk), file_cls, dtype=np.int64)
                feat_df = chunk

            num_df = feat_df.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
            valid_mask = ~num_df.isna().any(axis=1)
            num_df = num_df[valid_mask]
            y_chunk = y_chunk[valid_mask.values]
            if len(num_df) == 0:
                continue

            if feature_cols_ref is None:
                feature_cols_ref = list(num_df.columns)
            elif not set(feature_cols_ref).issubset(num_df.columns):
                continue
            vals = num_df[feature_cols_ref].values.astype(np.float32)

            for c in range(4):
                cur_total = sum(len(a) for a in buckets_X[c])
                if cur_total >= max_per_class * 2:
                    continue
                idx = np.where(y_chunk == c)[0]
                if len(idx) > 0:
                    need = (max_per_class * 2) - cur_total
                    buckets_X[c].append(vals[idx[:need]])

    Xs, ys = [], []
    for c in range(4):
        if not buckets_X[c]:
            raise RuntimeError(f"Class {c} had 0 samples matched in {data_dir} for dataset={dataset}!")
        arr = np.vstack(buckets_X[c])
        if len(arr) > max_per_class:
            sel = rng.choice(len(arr), size=max_per_class, replace=False)
            arr = arr[sel]
        Xs.append(arr)
        ys.append(np.full(len(arr), c, dtype=np.int64))
        print(f"  Class {c}: {len(arr)} samples loaded.")

    X = np.vstack(Xs).astype(np.float32)
    y = np.concatenate(ys)
    perm = rng.permutation(len(y))
    print(f"Total loaded: {len(y)} samples, {X.shape[1]} features from {len(csv_files)} CSV files.")
    return X[perm], y[perm]


# -----------------------------
# 4. Leakage-Free Non-IID Partitioning & Realistic Subspace Drift
# -----------------------------
def partition_dirichlet(y, n_clients=20, alpha=0.3, seed=42, min_samples=150):
    rng = np.random.RandomState(seed)
    n_classes = int(y.max() + 1)
    for _ in range(50):
        client_indices = [[] for _ in range(n_clients)]
        for c in range(n_classes):
            c_idx = np.where(y == c)[0]
            rng.shuffle(c_idx)
            props = rng.dirichlet(np.repeat(alpha, n_clients))
            cuts = (np.cumsum(props) * len(c_idx)).astype(int)[:-1]
            splits = np.split(c_idx, cuts)
            for i, sp in enumerate(splits):
                client_indices[i].extend(sp.tolist())
        if all(len(ci) >= min_samples for ci in client_indices):
            return [np.array(ci, dtype=np.int64) for ci in client_indices]

    sizes = [len(ci) for ci in client_indices]
    for i in range(n_clients):
        while len(client_indices[i]) < min_samples:
            donor = int(np.argmax(sizes))
            client_indices[i].append(client_indices[donor].pop())
            sizes[donor] -= 1
            sizes[i] += 1
    return [np.array(ci, dtype=np.int64) for ci in client_indices]


def prepare_scenario(X, y, n_clients=20, alpha=0.3, scenario_seed=42,
                     severity="strong", drift_norm=None, n_drifting=8, n_malicious=4,
                     isac_jitter=0.10):
    rng = np.random.RandomState(scenario_seed)

    # 1. Strictly disjoint root dataset for FLTrust (max 80/class, <=10% of any class)
    root_indices = []
    for c in range(4):
        c_idx = np.where(y == c)[0]
        take = min(80, max(10, int(0.10 * len(c_idx))))
        take = min(take, len(c_idx) // 3)
        sel = rng.choice(c_idx, size=take, replace=False)
        root_indices.append(sel)
    root_indices = np.concatenate(root_indices)
    keep_mask = np.ones(len(y), dtype=bool)
    keep_mask[root_indices] = False

    X_root_raw, y_root = X[root_indices], y[root_indices]
    X_pool, y_pool = X[keep_mask], y[keep_mask]

    # 2. Dirichlet Non-IID partitioning on remaining pool
    min_req = 120 if len(y_pool) < 30000 else 180
    client_idxs = partition_dirichlet(y_pool, n_clients=n_clients, alpha=alpha,
                                      seed=scenario_seed + 17, min_samples=min_req)

    # 3. 70 / 15 / 15 split per client
    raw_clients = []
    train_for_scaler = []
    train_labels_all = []
    for i in range(n_clients):
        idx = client_idxs[i].copy()
        rng.shuffle(idx)
        n = len(idx)
        n_tr = int(0.70 * n)
        n_va = int(0.15 * n)
        tr, va, te = idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]
        raw_clients.append((tr, va, te))
        train_for_scaler.append(X_pool[tr])
        train_labels_all.append(y_pool[tr])

    X_tr_all = np.vstack(train_for_scaler)
    y_tr_all = np.concatenate(train_labels_all)
    mean = X_tr_all.mean(axis=0, keepdims=True)
    std = X_tr_all.std(axis=0, keepdims=True) + 1e-8

    X_pool_std = ((X_pool - mean) / std).astype(np.float32)
    root_X = ((X_root_raw - mean) / std).astype(np.float32)
    root_y = y_root.astype(np.int64)

    counts = np.bincount(y_tr_all, minlength=4).astype(np.float64)
    raw_cw = (len(y_tr_all) / (4.0 * np.maximum(counts, 1.0))) ** 0.5
    raw_cw = raw_cw / raw_cw.mean()
    class_weights = np.clip(raw_cw, 0.5, 4.0).astype(np.float32)

    clients = []
    for i, (tr, va, te) in enumerate(raw_clients):
        clients.append({
            "X_tr": X_pool_std[tr], "y_tr": y_pool[tr],
            "X_va": X_pool_std[va], "y_va": y_pool[va],
            "X_te": X_pool_std[te], "y_te": y_pool[te],
        })

    # 4. Select drifting & malicious clients
    drifting_clients = sorted(rng.choice(n_clients, size=n_drifting, replace=False).tolist())
    non_drifting = [i for i in range(n_clients) if i not in drifting_clients]
    n_mal_drift = min(len(drifting_clients), n_malicious // 2)
    n_mal_clean = min(len(non_drifting), n_malicious - n_mal_drift)
    mal_extra = n_malicious - (n_mal_drift + n_mal_clean)
    malicious_clients = sorted(
        drifting_clients[:n_mal_drift]
        + non_drifting[:n_mal_clean]
        + drifting_clients[n_mal_drift:n_mal_drift + mal_extra]
    )

    # 5. Controlled subspace drift vector (25% of features, fixed total L2 norm)
    d = X_pool_std.shape[1]
    k_sub = max(4, int(0.25 * d))
    sub_idx = rng.choice(d, size=k_sub, replace=False)
    target_norm = drift_norm if drift_norm is not None else (1.5 if severity == "moderate" else 3.0)
    u = rng.normal(0.0, 1.0, size=(k_sub,))
    u = u / (np.linalg.norm(u) + 1e-12)
    v_shift = np.zeros(d, dtype=np.float32)
    v_shift[sub_idx] = (u * target_norm).astype(np.float32)

    def _apply_subspace_shift(X_in, y_in, local_rng):
        X_out = X_in.copy()
        atk_mask = (y_in != 0)
        ben_mask = ~atk_mask
        if atk_mask.any():
            eps = np.zeros((int(atk_mask.sum()), d), dtype=np.float32)
            eps[:, sub_idx] = local_rng.normal(0.0, 0.15, size=(int(atk_mask.sum()), k_sub)).astype(np.float32)
            X_out[atk_mask] = X_out[atk_mask] + v_shift + eps
        if ben_mask.any():
            X_out[ben_mask] = X_out[ben_mask] + 0.25 * v_shift
        if isac_jitter > 0.0:
            X_out = X_out + local_rng.normal(0.0, isac_jitter, size=X_out.shape).astype(np.float32)
        return X_out

    X_test = np.vstack([c["X_te"] for c in clients]).astype(np.float32)
    y_test = np.concatenate([c["y_te"] for c in clients]).astype(np.int64)
    X_test_shifted = _apply_subspace_shift(X_test, y_test, np.random.RandomState(scenario_seed + 999))

    client_drifted_cache = {}
    for cid in drifting_clients:
        c = clients[cid]
        c_rng = np.random.RandomState(scenario_seed + 31 * (cid + 1))
        X_shifted = _apply_subspace_shift(c["X_tr"], c["y_tr"], c_rng)
        client_drifted_cache[cid] = {
            "X_orig": c["X_tr"],
            "X_shifted": X_shifted,
            "y": c["y_tr"],
        }

    return {
        "clients": clients,
        "root_X": root_X,
        "root_y": root_y,
        "class_weights": class_weights,
        "X_test": X_test,
        "y_test": y_test,
        "X_test_shifted": X_test_shifted,
        "drifting_clients": drifting_clients,
        "malicious_clients": malicious_clients,
        "client_drifted_cache": client_drifted_cache,
        "in_features": d,
        "drift_l2_norm": float(np.linalg.norm(v_shift)),
        "drift_subspace_k": k_sub,
    }


def get_round_client_data(scenario, cid, t, R0, drift_type="abrupt"):
    base = scenario["clients"][cid]
    if cid not in scenario["drifting_clients"] or t <= R0:
        return base["X_tr"], base["y_tr"]

    cache = scenario["client_drifted_cache"][cid]
    if drift_type == "abrupt":
        shift_frac = 1.0
    elif drift_type == "gradual":
        shift_frac = min(1.0, 0.2 * (t - R0))
    elif drift_type == "recurring":
        if (R0 + 1 <= t <= R0 + 4) or (t >= R0 + 8):
            shift_frac = 1.0
        else:
            return base["X_tr"], base["y_tr"]
    elif drift_type == "asynchronous":
        idx = scenario["drifting_clients"].index(cid)
        if t < R0 + 1 + idx:
            return base["X_tr"], base["y_tr"]
        shift_frac = 1.0
    else:
        shift_frac = 1.0

    X_orig, X_shift, y_all = cache["X_orig"], cache["X_shifted"], cache["y"]
    n = len(y_all)
    n_shift = int(round(shift_frac * n))
    if n_shift >= n:
        return X_shift, y_all
    return np.vstack([X_shift[:n_shift], X_orig[n_shift:]]).astype(np.float32), y_all


# -----------------------------
# 5. Training & Evaluation
# -----------------------------
@torch.no_grad()
def evaluate_model(model: nn.Module, X_np: np.ndarray, y_np: np.ndarray, device, batch_size=1024):
    model.eval()
    preds = []
    X_t = torch.from_numpy(X_np)
    for start in range(0, len(X_t), batch_size):
        xb = X_t[start:start + batch_size].to(device)
        preds.append(model(xb).argmax(dim=1).cpu().numpy())
    y_pred = np.concatenate(preds)

    macro_f1 = f1_score(y_np, y_pred, average="macro", zero_division=0)
    acc = accuracy_score(y_np, y_pred)
    c3_mask = (y_np == 3)
    c3_rec = float((y_pred[c3_mask] == 3).mean()) if c3_mask.any() else 0.0
    atk_mask = (y_np != 0)
    atk_to_benign = float((y_pred[atk_mask] == 0).mean()) if atk_mask.any() else 0.0
    return {
        "macro_f1": float(macro_f1),
        "acc": float(acc),
        "c3_rec": c3_rec,
        "atk_to_benign": atk_to_benign,
    }


def local_train(global_model: nn.Module, X_np, y_np, device, class_weights=None,
                epochs=3, batch_size=256, lr=1e-3, fedprox_mu=0.0, seed=0):
    model = copy.deepcopy(global_model).to(device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    cw_t = torch.tensor(class_weights, dtype=torch.float32, device=device) if class_weights is not None else None
    crit = nn.CrossEntropyLoss(weight=cw_t)

    g_params = [p.detach().clone() for p in global_model.to(device).parameters()] if fedprox_mu > 0 else None

    g = torch.Generator()
    g.manual_seed(seed)
    ds = TensorDataset(torch.from_numpy(X_np), torch.from_numpy(y_np))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=g)

    for _ in range(epochs):
        for xb, yb in loader:
            if len(xb) < 2:
                continue
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = crit(logits, yb)
            if fedprox_mu > 0.0:
                prox = 0.0
                for p, gp in zip(model.parameters(), g_params):
                    prox = prox + torch.sum((p - gp) ** 2)
                loss = loss + 0.5 * fedprox_mu * prox
            loss.backward()
            opt.step()

    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


# -----------------------------
# 6. Tri-Channel LOO Mach-Zehnder Interferometry (Server-Side, GPU-Accelerated)
# -----------------------------
@torch.no_grad()
def compute_loo_interferometry(deltas, local_sds, global_sd_cpu, head_names, device):
    """
    Leave-One-Out (zero self-inclusion bias) tri-channel phase anomaly detector:
      1. z_dir: Classifier-head directional opposition against LOO median (sign-flip / inversion)
      2. z_ene: Full-update LOO Euclidean energy excess (sign-flip / scaling / norm inflation)
      3. z_col: Hyper-coherent collusion phase-locking (ALIE / adaptive label-flip gangs)
    Returns z_total (np.ndarray [N]) and med_client_norm (float).
    """
    N = len(deltas)
    F = torch.stack(deltas, dim=0).to(device)
    C = torch.stack([flatten_delta(sd, global_sd_cpu, head_names) for sd in local_sds], dim=0).to(device)

    norms = F.norm(dim=1)
    med_client_norm = float(torch.median(norms).item())

    Fn = F / (norms.unsqueeze(1) + 1e-12)
    Cn = C / (C.norm(dim=1, keepdim=True) + 1e-12)
    P_full = (Fn @ Fn.T).cpu().numpy()
    P_cls = (Cn @ Cn.T).cpu().numpy()

    k_col = max(2, min(3, N // 6))
    cls_loo = np.zeros(N, dtype=np.float64)
    d_loo = np.zeros(N, dtype=np.float64)
    top_full = np.zeros(N, dtype=np.float64)
    top_cls = np.zeros(N, dtype=np.float64)

    for i in range(N):
        others = [j for j in range(N) if j != i]
        med_f = torch.median(F[others], dim=0).values
        med_c = torch.median(C[others], dim=0).values
        cls_loo[i] = float(torch.dot(C[i], med_c) / (C[i].norm() * med_c.norm() + 1e-12))
        d_loo[i] = float((F[i] - med_f).norm().item())
        top_full[i] = float(np.mean(np.sort(P_full[i, others])[-k_col:]))
        top_cls[i] = float(np.mean(np.sort(P_cls[i, others])[-k_col:]))

    # Channel 1: Classifier-head directional opposition
    m_cls = float(np.median(cls_loo))
    mad_cls = 1.4826 * float(np.median(np.abs(cls_loo - m_cls)))
    s_cls = max(mad_cls, 0.15)
    z_dir = np.maximum(0.0, (m_cls - cls_loo) / s_cls - 1.0) + 3.0 * np.maximum(0.0, -cls_loo)

    # Channel 2: Excess LOO Euclidean energy (one-sided)
    m_d = float(np.median(d_loo))
    mad_d = 1.4826 * float(np.median(np.abs(d_loo - m_d)))
    s_d = max(mad_d, 0.20 * max(m_d, 1e-6))
    z_ene = np.maximum(0.0, (d_loo - m_d) / s_d - 1.5)

    # Channel 3: Fisher-z angular phase-locking with lower semi-MAD (immune to <=49% colluders)
    fz_cls = np.arctanh(np.clip(top_cls, -0.9999, 0.9999))
    m_fz = float(np.median(fz_cls))
    lower_dev = m_fz - fz_cls[fz_cls <= m_fz]
    s_fz = max(1.4826 * float(np.median(lower_dev)) if len(lower_dev) > 0 else 0.30, 0.30)
    z_col_cls = 1.8 * np.maximum(0.0, (fz_cls - m_fz) / s_fz - 4.0)

    fz_full = np.arctanh(np.clip(top_full, -0.9999, 0.9999))
    m_tf = float(np.median(fz_full))
    lower_tf = m_tf - fz_full[fz_full <= m_tf]
    s_tf = max(1.4826 * float(np.median(lower_tf)) if len(lower_tf) > 0 else 0.12, 0.12)
    z_col_full = (top_full > 0.65).astype(np.float64) * np.maximum(0.0, (fz_full - m_tf) / s_tf - 3.0)

    z_col = z_col_cls + z_col_full
    z_total = z_dir + z_ene + z_col
    return z_total, med_client_norm


# -----------------------------
# 7. Federated Simulation Loop (Oracle-Free Online Defenses)
# -----------------------------
def run_fl_method(
    method: str, scenario, trial_seed: int, device,
    R: int = 20, R0: int = 10, W_cal: int = 5, E: int = 3, batch_size: int = 256, lr: float = 1e-3,
    drift_type: str = "abrupt", attack: str = "none", use_class_weights: bool = True,
    gamma: float = 8.0, wb: int = 3, beta_h: float = 0.8,
    lambda_phi: float = 1.0, eta_d: float = 1.2, eta_phi: float = 1.2, eta_r: float = 0.5,
    tau_T: float = 0.55, gamma_prot: float = 0.85, norm_cap_mult: float = 1.6,
    krum_f: int = None, alie_z: float = 1.5
):
    set_seed(trial_seed)
    n_clients = len(scenario["clients"])
    in_features = scenario["in_features"]
    malicious_set = set(scenario["malicious_clients"]) if attack != "none" else set()
    honest_drifting = [i for i in scenario["drifting_clients"] if i not in malicious_set]
    cw = scenario["class_weights"] if use_class_weights else None

    if krum_f is None:
        krum_f = max(1, n_clients // 4)

    global_model = IDSMLP(in_features=in_features, num_classes=4).to(device)
    trainable_names = get_trainable_names(global_model)
    head_names = trainable_names[-2:]  # Classifier head (weight & bias)
    eval_model = IDSMLP(in_features=in_features, num_classes=4).to(device)

    H = np.ones(n_clients, dtype=np.float64)
    prev_deltas = [None] * n_clients
    F_hist = [[] for _ in range(n_clients)]
    B = np.zeros(n_clients, dtype=np.float64)
    n_stat = np.zeros(n_clients, dtype=np.float64)

    theta = np.zeros(n_clients, dtype=np.float64)
    lin_ema = np.ones(n_clients, dtype=np.float64)

    round_logs = []
    mal_weight_shares_drift = []
    honest_drift_shares = []
    agg_times_ms = []

    for t in range(1, R + 1):
        global_sd_cpu = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}
        mu = 0.001 if method == "fedprox" else 0.0

        local_sds = []
        deltas = []
        raw_n = np.zeros(n_clients, dtype=np.float64)

        for i in range(n_clients):
            X_tr, y_tr = get_round_client_data(scenario, i, t, R0, drift_type=drift_type)
            is_mal_now = (i in malicious_set) and (t > R0)

            if is_mal_now and attack in ("label_flip", "adaptive_label_flip"):
                y_tr = np.zeros_like(y_tr)

            sd_i = local_train(
                global_model, X_tr, y_tr, device, class_weights=cw,
                epochs=E, batch_size=batch_size, lr=lr, fedprox_mu=mu,
                seed=trial_seed * 10000 + t * 100 + i
            )
            delta_i = flatten_delta(sd_i, global_sd_cpu, trainable_names)
            local_sds.append(sd_i)
            deltas.append(delta_i)
            raw_n[i] = float(len(X_tr))

        if t > R0 and malicious_set:
            if attack == "alie":
                honest_idx = [j for j in range(n_clients) if j not in malicious_set]
                h_stack = torch.stack([deltas[j] for j in honest_idx], dim=0)
                mu_h = h_stack.mean(dim=0)
                std_h = h_stack.std(dim=0, unbiased=False)
                for i in malicious_set:
                    deltas[i] = mu_h - alie_z * std_h
                    local_sds[i] = apply_delta_keep_buffers(local_sds[i], global_sd_cpu, deltas[i], trainable_names)
            elif attack in ("sign_flip", "adaptive_sign_flip"):
                for i in malicious_set:
                    deltas[i] = -2.0 * deltas[i]
                    local_sds[i] = apply_delta_keep_buffers(local_sds[i], global_sd_cpu, deltas[i], trainable_names)
            elif attack == "scaling":
                for i in malicious_set:
                    deltas[i] = -5.0 * deltas[i]
                    local_sds[i] = apply_delta_keep_buffers(local_sds[i], global_sd_cpu, deltas[i], trainable_names)

        F_vec = np.zeros(n_clients, dtype=np.float64)
        S_vec = np.zeros(n_clients, dtype=np.float64)
        n_rep = raw_n.copy()

        for i in range(n_clients):
            S_i = 1.0 if prev_deltas[i] is None else 0.5 * (1.0 + cos_sim_vec(deltas[i], prev_deltas[i]))
            prev_deltas[i] = deltas[i]

            eval_model.load_state_dict(local_sds[i])
            F_i = evaluate_model(eval_model, scenario["clients"][i]["X_va"],
                                 scenario["clients"][i]["y_va"], device)["macro_f1"]

            is_mal_now = (i in malicious_set) and (t > R0)
            if is_mal_now and attack in ("adaptive_sign_flip", "adaptive_label_flip", "alie", "scaling"):
                if t > W_cal:
                    F_i = float(B[i])
                n_rep[i] = 3.0 * raw_n[i]

            F_vec[i] = F_i
            S_vec[i] = S_i
            F_hist[i].append(F_i)

        if t == W_cal:
            for i in range(n_clients):
                B[i] = float(np.mean(F_hist[i][-wb:]))
                n_stat[i] = float(n_rep[i])

        # Server-side aggregation (timed in ms)
        t_agg_start = time.perf_counter()

        T_vec = 0.5 * F_vec + 0.3 * S_vec + 0.2 * H
        n_cap = n_rep.copy() if t <= W_cal else np.minimum(n_rep, n_stat)
        delta_i_drift = np.zeros(n_clients, dtype=np.float64) if t <= W_cal else np.maximum(0.0, B - F_vec)

        if method in ("fedavg", "fedprox"):
            weights = n_rep.copy()
            new_sd = aggregate_state_dicts(local_sds, weights, fallback_sd=global_sd_cpu)

        elif method == "fedtrust":
            weights = T_vec * n_rep
            new_sd = aggregate_state_dicts(local_sds, weights, fallback_sd=global_sd_cpu)

        elif method == "xaifedids":
            D_vec = np.ones(n_clients, dtype=np.float64) if t <= W_cal else np.exp(-gamma * delta_i_drift)
            weights = T_vec * n_cap * D_vec
            new_sd = aggregate_state_dicts(local_sds, weights, fallback_sd=global_sd_cpu)

        elif method == "multikrum":
            stacked = torch.stack(deltas, dim=0).to(device)
            dists = torch.cdist(stacked, stacked, p=2).pow(2)
            k_nn = max(1, n_clients - krum_f - 2)
            sorted_d, _ = torch.sort(dists, dim=1)
            scores = sorted_d[:, 1:1 + k_nn].sum(dim=1)
            m_sel = max(1, n_clients - krum_f)
            chosen = torch.topk(scores, k=m_sel, largest=False).indices.cpu().tolist()
            weights = np.zeros(n_clients, dtype=np.float64)
            for idx in chosen:
                weights[idx] = 1.0
            new_sd = aggregate_state_dicts(local_sds, weights, fallback_sd=global_sd_cpu)

        elif method == "trimmed_mean":
            stacked = torch.stack(deltas, dim=0).to(device)
            trim_k = min(krum_f, (n_clients - 1) // 2)
            sorted_vals, sorted_idx = torch.sort(stacked, dim=0)
            kept_vals = sorted_vals[trim_k:n_clients - trim_k]
            kept_idx = sorted_idx[trim_k:n_clients - trim_k]
            delta_agg = kept_vals.mean(dim=0).cpu()
            counts = torch.bincount(kept_idx.reshape(-1), minlength=n_clients).double().cpu().numpy()
            weights = counts / max(1.0, float(counts.sum()))
            new_sd = apply_delta_with_median_buffers(local_sds, global_sd_cpu, delta_agg, trainable_names)

        elif method == "fltrust":
            # Root dataset is already class-balanced -> NO double class weighting!
            root_sd = local_train(
                global_model, scenario["root_X"], scenario["root_y"], device, class_weights=None,
                epochs=E, batch_size=batch_size, lr=lr, fedprox_mu=0.0,
                seed=trial_seed * 10000 + t * 100 + 99
            )
            delta_root = flatten_delta(root_sd, global_sd_cpu, trainable_names)
            root_norm = float(delta_root.norm().item())
            weights = np.zeros(n_clients, dtype=np.float64)
            scaled_sds = []
            for i in range(n_clients):
                c_r = cos_sim_vec(deltas[i], delta_root)
                weights[i] = max(0.0, c_r)
                d_norm = float(deltas[i].norm().item())
                scale = root_norm / (d_norm + 1e-12)
                scaled_d = deltas[i] * scale
                scaled_sds.append(apply_delta_keep_buffers(local_sds[i], global_sd_cpu, scaled_d, trainable_names))
            new_sd = aggregate_state_dicts(scaled_sds, weights, fallback_sd=global_sd_cpu)

        elif method in ("qtdaw", "qtdaw_nophase", "qtdaw_nomem", "qtdaw_nocap"):
            z_total, med_client_norm = compute_loo_interferometry(
                deltas, local_sds, global_sd_cpu, head_names, device
            )
            if method == "qtdaw_nophase":
                phi_vec = np.zeros(n_clients, dtype=np.float64)
            else:
                phi_vec = np.clip(lambda_phi * z_total, 0.0, math.pi)

            p_int = np.cos(0.5 * phi_vec) ** 2
            p_anom = np.sin(0.5 * phi_vec) ** 2

            theta_cur = np.zeros(n_clients, dtype=np.float64) if method == "qtdaw_nomem" else theta.copy()

            # Drift-aware unitary qubit rotation Ry(2 * d_theta_eff) strictly inside [0, pi/2]
            verified_rec = (p_int > 0.70).astype(np.float64) * np.maximum(0.0, T_vec * p_int - tau_T)
            d_theta_raw = (
                eta_phi * p_anom
                + eta_d * delta_i_drift * (1.0 - gamma_prot * p_int)
                - eta_r * verified_rec
            )
            d_theta_eff = np.clip(d_theta_raw, -theta_cur, 0.5 * math.pi - theta_cur)
            alpha_prev, beta_prev = np.cos(theta_cur), np.sin(theta_cur)
            ca, sa = np.cos(d_theta_eff), np.sin(d_theta_eff)
            alpha_new = ca * alpha_prev - sa * beta_prev
            beta_new = sa * alpha_prev + ca * beta_prev
            theta_new = np.clip(np.arctan2(beta_new, alpha_new), 0.0, 0.5 * math.pi)

            weights = n_cap * (np.cos(theta_new) ** 2) * p_int
            if method != "qtdaw_nomem":
                theta = theta_new

            if method == "qtdaw_nocap":
                new_sd = aggregate_state_dicts(local_sds, weights, fallback_sd=global_sd_cpu)
            else:
                capped_sds = []
                max_norm = norm_cap_mult * med_client_norm
                for i in range(n_clients):
                    d_norm = float(deltas[i].norm().item())
                    if med_client_norm > 1e-12 and d_norm > max_norm:
                        d_cap = deltas[i] * (max_norm / (d_norm + 1e-12))
                        capped_sds.append(apply_delta_keep_buffers(local_sds[i], global_sd_cpu, d_cap, trainable_names))
                    else:
                        capped_sds.append(local_sds[i])
                new_sd = aggregate_state_dicts(capped_sds, weights, fallback_sd=global_sd_cpu)

        elif method == "linear_tdaw":
            # Fair classical ablation: identical LOO anomaly signals + identical median-norm cap
            z_total, med_client_norm = compute_loo_interferometry(
                deltas, local_sds, global_sd_cpu, head_names, device
            )
            a_lin = np.clip(lambda_phi * z_total / math.pi, 0.0, 1.0)
            score = np.clip(0.5 * T_vec + 0.5 * (1.0 - a_lin) - 0.5 * delta_i_drift, 0.0, 1.0)
            lin_ema = 0.8 * lin_ema + 0.2 * score
            weights = n_cap * lin_ema

            capped_sds = []
            max_norm = norm_cap_mult * med_client_norm
            for i in range(n_clients):
                d_norm = float(deltas[i].norm().item())
                if med_client_norm > 1e-12 and d_norm > max_norm:
                    d_cap = deltas[i] * (max_norm / (d_norm + 1e-12))
                    capped_sds.append(apply_delta_keep_buffers(local_sds[i], global_sd_cpu, d_cap, trainable_names))
                else:
                    capped_sds.append(local_sds[i])
            new_sd = aggregate_state_dicts(capped_sds, weights, fallback_sd=global_sd_cpu)

        else:
            raise ValueError(f"Unknown method: {method}")

        agg_times_ms.append((time.perf_counter() - t_agg_start) * 1000.0)
        H = beta_h * H + (1.0 - beta_h) * T_vec

        w_sum = float(np.sum(np.maximum(0.0, weights)))
        mal_share = float(np.sum([max(0.0, weights[i]) for i in malicious_set]) / w_sum) if (w_sum > 1e-12 and malicious_set) else 0.0
        h_drift_share = float(np.sum([max(0.0, weights[i]) for i in honest_drifting]) / w_sum) if (w_sum > 1e-12 and honest_drifting) else 0.0
        if t > R0:
            if malicious_set:
                mal_weight_shares_drift.append(mal_share)
            if honest_drifting:
                honest_drift_shares.append(h_drift_share)

        global_model.load_state_dict(new_sd)

        te_orig = evaluate_model(global_model, scenario["X_test"], scenario["y_test"], device)
        te_shift = evaluate_model(global_model, scenario["X_test_shifted"], scenario["y_test"], device)

        round_logs.append({
            "method": method,
            "trial": trial_seed,
            "round": t,
            "orig_macro_f1": te_orig["macro_f1"] * 100.0,
            "orig_acc": te_orig["acc"] * 100.0,
            "orig_c3_rec": te_orig["c3_rec"] * 100.0,
            "atk_to_benign": te_orig["atk_to_benign"] * 100.0,
            "shift_macro_f1": te_shift["macro_f1"] * 100.0,
            "shift_c3_rec": te_shift["c3_rec"] * 100.0,
            "mal_share": mal_share * 100.0,
            "honest_drift_share": h_drift_share * 100.0,
            "agg_time_ms": agg_times_ms[-1],
        })

    pre_row = round_logs[R0 - 1]
    post_rows = round_logs[R0:]
    post_last = round_logs[-1]

    post_f1_mean = float(np.mean([r["orig_macro_f1"] for r in post_rows]))
    shift_f1_mean = float(np.mean([r["shift_macro_f1"] for r in post_rows]))

    summary = {
        "method": method,
        "trial": trial_seed,
        "pre_f1": pre_row["orig_macro_f1"],
        "post_f1_final": post_last["orig_macro_f1"],
        "post_f1_mean": post_f1_mean,
        "f1_drop_mean": pre_row["orig_macro_f1"] - post_f1_mean,
        "shift_f1_mean": shift_f1_mean,
        "orig_c3_rec_post": post_last["orig_c3_rec"],
        "shift_c3_rec_post": post_last["shift_c3_rec"],
        "atk_to_benign_post": post_last["atk_to_benign"],
        "mal_share_drift": float(np.mean(mal_weight_shares_drift) * 100.0) if mal_weight_shares_drift else 0.0,
        "honest_drift_share": float(np.mean(honest_drift_shares) * 100.0) if honest_drift_shares else 0.0,
        "agg_time_ms": float(np.mean(agg_times_ms)),
    }
    return summary, round_logs


# -----------------------------
# 8. Holm-Bonferroni & Main Runner
# -----------------------------
def holm_bonferroni(pvals):
    m = len(pvals)
    arr = np.array([1.0 if (p is None or np.isnan(p)) else float(p) for p in pvals], dtype=np.float64)
    order = np.argsort(arr)
    adj = np.ones(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, arr[idx] * (m - rank))
        adj[idx] = min(1.0, running_max)
    return adj


def print_stat_tests(df, metric, higher_is_better=False, title=""):
    if "qtdaw" not in df["method"].values or df["trial"].nunique() < 2:
        return
    q_df = df[df["method"] == "qtdaw"].sort_values("trial")
    q_vals = q_df[metric].values
    others = [m for m in df["method"].unique() if m != "qtdaw"]

    rows = []
    for m in others:
        o_df = df[df["method"] == m].sort_values("trial")
        o_vals = o_df[metric].values
        diff = (q_vals - o_vals) if higher_is_better else (o_vals - q_vals)
        mean_diff = float(np.mean(diff))
        if np.all(np.abs(diff) < 1e-12):
            t_stat, p_val = 0.0, 1.0
        else:
            t_stat, p_val = ttest_rel(q_vals, o_vals) if higher_is_better else ttest_rel(o_vals, q_vals)
            t_stat, p_val = float(t_stat), float(p_val)
        w_p = np.nan
        if len(diff) >= 5 and np.any(np.abs(diff) > 1e-12):
            try:
                _, w_p = wilcoxon(diff)
                w_p = float(w_p)
            except Exception:
                w_p = np.nan
        rows.append((m, mean_diff, t_stat, p_val, w_p))

    adj_p = holm_bonferroni([r[3] for r in rows])
    print(f"\n=== {title} (positive = Q-TDAW better) ===")
    for (m, md, ts, pv, wp), ph in zip(rows, adj_p):
        w_str = f" | wilcoxon_p={wp:.4f}" if not np.isnan(wp) else ""
        sig = "*" if ph < 0.05 else ""
        print(f"  vs {m:14s}: diff={md:+6.2f} pp | t={ts:+6.2f} | p={pv:.4f} | p_holm={ph:.4f}{sig}{w_str}")


def run_benchmark(
    data_dir=None, dataset="ciciot2023", synthetic=False, max_per_class=20000,
    n_clients=20, alpha=0.3, severity="strong", drift_norm=None, n_drifting=8, n_malicious=4,
    drift_type="abrupt", attack="adaptive_sign_flip", scenario_seed=42,
    trials=(1, 2, 3), R=20, R0=10, W_cal=5, E=3, isac_jitter=0.10,
    lambda_phi=1.0, norm_cap_mult=1.6, use_class_weights=True,
    methods=None, out_prefix="qtdaw_v3"
):
    device = get_device()
    print(f"Device: {device} | W_cal={W_cal}, R0={R0}, R={R} | n_clients={n_clients}, drift={n_drifting}, mal={n_malicious} | atk={attack}")
    t0_all = time.time()

    if synthetic or data_dir is None:
        X, y = make_synthetic_data(seed=scenario_seed)
    else:
        X, y = load_real_csv_data(data_dir, dataset=dataset, max_per_class=max_per_class, seed=scenario_seed)

    if methods is None:
        methods = [
            "fedavg", "fedprox", "multikrum", "trimmed_mean",
            "fedtrust", "fltrust", "xaifedids",
            "qtdaw", "qtdaw_nophase", "qtdaw_nomem", "qtdaw_nocap", "linear_tdaw"
        ]

    all_summaries = []
    all_rounds = []

    for tr in trials:
        trial_scenario_seed = scenario_seed + 1000 * tr
        scenario = prepare_scenario(
            X, y, n_clients=n_clients, alpha=alpha, scenario_seed=trial_scenario_seed,
            severity=severity, drift_norm=drift_norm, n_drifting=n_drifting,
            n_malicious=n_malicious, isac_jitter=isac_jitter
        )
        print(f"\n--- Trial {tr} (seed={trial_scenario_seed}) | root={len(scenario['root_y'])} | "
              f"drift_L2={scenario['drift_l2_norm']:.2f} | mal={scenario['malicious_clients']} ---")

        for m in methods:
            t0 = time.time()
            s, rlogs = run_fl_method(
                m, scenario, trial_seed=tr, device=device,
                R=R, R0=R0, W_cal=W_cal, E=E, drift_type=drift_type, attack=attack,
                use_class_weights=use_class_weights, lambda_phi=lambda_phi, norm_cap_mult=norm_cap_mult
            )
            dt = time.time() - t0
            all_summaries.append(s)
            all_rounds.extend(rlogs)
            print(
                f"  [{m:13s}] PreF1={s['pre_f1']:5.2f}% | PostMean={s['post_f1_mean']:5.2f}% | "
                f"ShiftF1={s['shift_f1_mean']:5.2f}% | C3={s['orig_c3_rec_post']:5.1f}% | "
                f"ShC3={s['shift_c3_rec_post']:5.1f}% | MalW={s['mal_share_drift']:4.1f}% | "
                f"HDrW={s['honest_drift_share']:4.1f}% | Agg={s['agg_time_ms']:4.1f}ms ({dt:.1f}s)"
            )

    df = pd.DataFrame(all_summaries)
    rdf = pd.DataFrame(all_rounds)
    df.to_csv(f"results_{out_prefix}.csv", index=False)
    rdf.to_csv(f"rounds_{out_prefix}.csv", index=False)

    cols = [
        "pre_f1", "post_f1_mean", "f1_drop_mean", "shift_f1_mean",
        "orig_c3_rec_post", "shift_c3_rec_post", "atk_to_benign_post",
        "mal_share_drift", "honest_drift_share", "agg_time_ms"
    ]
    print("\n=== SUMMARY (Mean +/- Std across independent trials) ===")
    print(df.groupby("method")[cols].agg(["mean", "std"]).round(2).to_string())

    print_stat_tests(df, "f1_drop_mean", higher_is_better=False, title="Paired Tests on Mean Post-Drift F1 Drop")
    if attack != "none":
        print_stat_tests(df, "mal_share_drift", higher_is_better=False, title="Paired Tests on Malicious Weight Share")

    print(f"\nSaved: results_{out_prefix}.csv and rounds_{out_prefix}.csv (Total: {time.time() - t0_all:.1f}s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--dataset", type=str, default="ciciot2023", choices=["ciciot2023", "ciciomt2024"])
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--max_per_class", type=int, default=20000)
    p.add_argument("--n_clients", type=int, default=20)
    p.add_argument("--alpha", type=float, default=0.3)
    p.add_argument("--severity", type=str, default="strong", choices=["moderate", "strong"])
    p.add_argument("--drift_norm", type=float, default=None)
    p.add_argument("--n_drifting", type=int, default=8)
    p.add_argument("--n_malicious", type=int, default=4)
    p.add_argument("--drift_type", type=str, default="abrupt",
                   choices=["abrupt", "gradual", "recurring", "asynchronous"])
    p.add_argument("--attack", type=str, default="adaptive_sign_flip",
                   choices=["none", "label_flip", "adaptive_label_flip", "sign_flip",
                            "adaptive_sign_flip", "alie", "scaling"])
    p.add_argument("--scenario_seed", type=int, default=42)
    p.add_argument("--trials", type=str, default="1,2,3,4,5")
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--r0", type=int, default=10)
    p.add_argument("--w_cal", type=int, default=5)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--isac_jitter", type=float, default=0.10)
    p.add_argument("--lambda_phi", type=float, default=1.0)
    p.add_argument("--norm_cap_mult", type=float, default=1.6)
    p.add_argument("--no_class_weights", action="store_true")
    p.add_argument("--methods", type=str, default=None)
    p.add_argument("--out_prefix", type=str, default="qtdaw_v3")
    args = p.parse_args()

    trials = tuple(int(x.strip()) for x in args.trials.split(",") if x.strip())
    methods = [m.strip() for m in args.methods.split(",") if m.strip()] if args.methods else None

    run_benchmark(
        data_dir=args.data_dir,
        dataset=args.dataset,
        synthetic=args.synthetic,
        max_per_class=args.max_per_class,
        n_clients=args.n_clients,
        alpha=args.alpha,
        severity=args.severity,
        drift_norm=args.drift_norm,
        n_drifting=args.n_drifting,
        n_malicious=args.n_malicious,
        drift_type=args.drift_type,
        attack=args.attack,
        scenario_seed=args.scenario_seed,
        trials=trials,
        R=args.rounds,
        R0=args.r0,
        W_cal=args.w_cal,
        E=args.epochs,
        isac_jitter=args.isac_jitter,
        lambda_phi=args.lambda_phi,
        norm_cap_mult=args.norm_cap_mult,
        use_class_weights=not args.no_class_weights,
        methods=methods,
        out_prefix=args.out_prefix,
    )
