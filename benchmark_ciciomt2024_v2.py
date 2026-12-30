import os, glob, time, math, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score
from scipy import stats

# =========================
# 1. Fixed Hyperparameters (EXACTLY matching CIC-IoT-2023)
# =========================
BASE_DIR = "/kaggle/input/datasets/outstandard09/ciciomt2024/Dataset/WiFI_and_MQTT/train"
OUT_CSV  = "/kaggle/working/results_ciciomt2024_v2_5t.csv"
OUT_TEX  = "/kaggle/working/table_ciciomt2024_v2.tex"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLIENTS = 20
ALPHA = 0.3
MIN_CLIENT_SAMPLES = 180
MAX_PER_CLASS = 20000
NUM_CLASSES = 4
ROUNDS = 20
W_CAL = 5
W_B = 3
R0 = 10
LOCAL_EPOCHS = 3
BATCH_SIZE = 256
LR = 1e-3

NUM_DRIFT = 8
DRIFT_NORM = 3.0
JITTER_STD = 0.10
NUM_MAL = 6
F_BOUND = 5
Z_ALIE = 1.5
SF_SCALE = -2.0

# Q-TDAW fixed params (zero retuning)
LAMBDA_PHI = 1.0
ETA_PHI = 1.2
ETA_D = 1.2
ETA_R = 0.5
GAMMA_PROT = 0.85
TAU_T = 0.55
KAPPA = 1.6
BETA_H = 0.8
K_COL = 3
EPS = 1e-12

TRIALS = [1, 2, 3, 4, 5]
ATTACKS = ["signflip", "alie"]
METHODS = [
    "FedAvg",
    "Multi-Krum",
    "Trimmed Mean",
    "FoolsGold",
    "RFA",
    "Bucketing-Krum",
    "FLTrust",
    "Q-TDAW",
]

# =========================
# 2. Data Loading
# =========================
def load_ciciomt2024(base_dir=BASE_DIR, max_per_class=MAX_PER_CLASS, seed=42):
    rng = np.random.default_rng(seed)
    all_csvs = sorted(glob.glob(os.path.join(base_dir, "*.csv")))

    def pick_files(patterns):
        return [p for p in all_csvs if any(pat in os.path.basename(p) for pat in patterns)]

    class_map = {
        0: pick_files(["Benign_train"]),
        1: pick_files(["MQTT-DDoS-Connect_Flood_train"]),
        2: pick_files(["TCP_IP-DDoS-SYN"]),
        3: pick_files(["ARP_Spoofing_train"]),
    }

    xs, ys = [], []
    feat_cols = None
    for c, files in class_map.items():
        if not files:
            raise FileNotFoundError(f"No CSV found for class {c} in {base_dir}")
        dfs = []
        for f in files:
            df = pd.read_csv(f, low_memory=False)
            if feat_cols is None:
                feat_cols = [col for col in df.columns if col.lower() not in ("label", "class", "target")]
            dfs.append(df[feat_cols])
        cdf = pd.concat(dfs, ignore_index=True).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        vals = cdf.to_numpy(dtype=np.float32)
        if len(vals) > max_per_class:
            idx = rng.choice(len(vals), size=max_per_class, replace=False)
            vals = vals[idx]
        xs.append(vals)
        ys.append(np.full(len(vals), c, dtype=np.int64))
        print(f"Class {c}: {len(vals):,} samples (from {len(files)} file(s))")

    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), len(feat_cols)

def dirichlet_partition(y, num_clients, alpha, min_samples, seed):
    rng = np.random.default_rng(seed)
    while True:
        client_idxs = [[] for _ in range(num_clients)]
        for c in np.unique(y):
            idx_c = np.where(y == c)[0]
            rng.shuffle(idx_c)
            props = rng.dirichlet(np.repeat(alpha, num_clients))
            splits = (np.cumsum(props) * len(idx_c)).astype(int)[:-1]
            parts = np.split(idx_c, splits)
            for i in range(num_clients):
                client_idxs[i].extend(parts[i].tolist())
        if all(len(ci) >= min_samples for ci in client_idxs):
            return [np.array(ci, dtype=np.int64) for ci in client_idxs]

def make_root_split(X, y, seed, per_class=80):
    rng = np.random.default_rng(seed)
    root_idx, rem_idx = [], []
    for c in np.unique(y):
        idx_c = np.where(y == c)[0]
        rng.shuffle(idx_c)
        take = min(per_class, int(0.1 * len(idx_c)), len(idx_c) // 3)
        root_idx.extend(idx_c[:take].tolist())
        rem_idx.extend(idx_c[take:].tolist())
    return np.array(root_idx), np.array(rem_idx)

# =========================
# 3. Model & Vector Helpers
# =========================
class IDSMLP(nn.Module):
    def __init__(self, in_dim, num_classes=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256),    nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128),    nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64),     nn.BatchNorm1d(64),  nn.ReLU(),
        )
        self.head = nn.Linear(64, num_classes)

    def forward(self, x):
        return self.head(self.net(x))

def get_trainable_keys(sd):
    return [k for k in sd.keys() if "num_batches_tracked" not in k and "running_" not in k]

def flatten_trainable(model_sd, ref_sd, t_keys):
    return torch.cat([(model_sd[k] - ref_sd[k]).float().reshape(-1) for k in t_keys])

def flatten_head(model_sd, ref_sd):
    return torch.cat([(model_sd[k] - ref_sd[k]).float().reshape(-1)
                      for k in ref_sd.keys() if k.startswith("head.")])

def apply_delta_to_sd(ref_sd, delta_vec, keys):
    new_sd = {k: v.clone() for k, v in ref_sd.items()}
    pos = 0
    for k in keys:
        n = new_sd[k].numel()
        new_sd[k] = (ref_sd[k].float() + delta_vec[pos:pos+n].view_as(ref_sd[k])).to(ref_sd[k].dtype)
        pos += n
    return new_sd

def aggregate_from_deltas(ref_sd, D, sds, weights_np, t_keys):
    w_t = torch.tensor(weights_np, dtype=torch.float32, device=D.device)
    agg_delta = (w_t.unsqueeze(1) * D).sum(dim=0)
    new_sd = apply_delta_to_sd(ref_sd, agg_delta, t_keys)
    top_i = int(np.argmax(weights_np))
    for k in ref_sd.keys():
        if "running_" in k:
            acc = torch.zeros_like(ref_sd[k], dtype=torch.float32)
            for sd, w in zip(sds, weights_np):
                if w > 0:
                    acc += float(w) * sd[k].float()
            new_sd[k] = acc.to(ref_sd[k].dtype)
        elif k.endswith("num_batches_tracked"):
            new_sd[k] = sds[top_i][k].clone()
    return new_sd

def train_local(base_sd, in_dim, X_tr, y_tr, class_w=None, epochs=LOCAL_EPOCHS):
    model = IDSMLP(in_dim, NUM_CLASSES).to(DEVICE)
    model.load_state_dict(base_sd)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    crit = nn.CrossEntropyLoss(weight=class_w)
    ds = TensorDataset(torch.from_numpy(X_tr).float(), torch.from_numpy(y_tr).long())
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
    for _ in range(epochs):
        for bx, by in dl:
            if bx.size(0) == 1:
                continue
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            opt.step()
    return {k: v.detach().clone() for k, v in model.state_dict().items()}

@torch.no_grad()
def eval_f1(sd, in_dim, X_ev, y_ev):
    model = IDSMLP(in_dim, NUM_CLASSES).to(DEVICE)
    model.load_state_dict(sd)
    model.eval()
    preds = []
    for i in range(0, len(X_ev), 1024):
        bx = torch.from_numpy(X_ev[i:i+1024]).float().to(DEVICE)
        preds.append(model(bx).argmax(dim=1).cpu().numpy())
    return float(f1_score(y_ev, np.concatenate(preds), average="macro") * 100.0)

def apply_drift(X, y, shift_mask, v_shift, rng):
    Xd = X.copy()
    atk = (y != 0)
    ben = ~atk
    if atk.any():
        eps_s = np.zeros_like(Xd[atk])
        eps_s[:, shift_mask] = rng.normal(0, 0.15, size=(atk.sum(), shift_mask.sum()))
        Xd[atk] = Xd[atk] + v_shift + eps_s + rng.normal(0, JITTER_STD, size=Xd[atk].shape)
    if ben.any():
        Xd[ben] = Xd[ben] + 0.25 * v_shift + rng.normal(0, JITTER_STD, size=Xd[ben].shape)
    return Xd.astype(np.float32)

# =========================
# 4. Modern Baseline Helpers
# =========================
def foolsgold_weights(hist_grads):
    # hist_grads: (N, P) cumulative gradient tensor
    N = hist_grads.size(0)
    norms = hist_grads.norm(dim=1, keepdim=True) + EPS
    normed = hist_grads / norms
    cs = (normed @ normed.T).cpu().numpy()
    np.fill_diagonal(cs, 0.0)
    maxcs = np.max(cs, axis=1)
    # Pardoning
    for i in range(N):
        for j in range(N):
            if i != j and maxcs[j] > maxcs[i] and maxcs[j] > EPS:
                cs[i, j] *= (maxcs[i] / maxcs[j])
    wv = 1.0 - np.max(cs, axis=1)
    wv = np.clip(wv, 0.0, 1.0)
    if wv.max() > EPS:
        wv = wv / wv.max()
    # Logit scaling
    wv = np.clip(wv, 1e-6, 1.0 - 1e-6)
    wv = np.log(wv / (1.0 - wv)) + 0.5
    wv = np.clip(wv, 0.0, 1.0)
    if wv.sum() <= EPS:
        return np.full(N, 1.0 / N)
    return wv / wv.sum()

def rfa_weiszfeld(D, max_iters=5, nu=1e-5):
    # Pillutla et al., TSP 2022 (Smoothed Weiszfeld geometric median)
    N = D.size(0)
    w = torch.full((N,), 1.0 / N, device=D.device, dtype=D.dtype)
    z = (w.unsqueeze(1) * D).sum(dim=0)
    for _ in range(max_iters):
        dists = torch.clamp((D - z.unsqueeze(0)).norm(dim=1), min=nu)
        alphas = 1.0 / dists
        w = alphas / alphas.sum()
        z = (w.unsqueeze(1) * D).sum(dim=0)
    return z, w.cpu().numpy()

# =========================
# 5. Single Trial Runner
# =========================
def run_trial(X_all, y_all, in_dim, attack, method, trial_id):
    seed = 42 + 1000 * trial_id
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    root_idx, rem_idx = make_root_split(X_all, y_all, seed, per_class=80)
    X_root_raw, y_root = X_all[root_idx], y_all[root_idx]
    X_rem, y_rem = X_all[rem_idx], y_all[rem_idx]

    c_idxs = dirichlet_partition(y_rem, NUM_CLIENTS, ALPHA, MIN_CLIENT_SAMPLES, seed)
    splits, tr_xs, tr_ys = [], [], []
    for ci in c_idxs:
        rng.shuffle(ci)
        n = len(ci)
        n_tr = int(0.70 * n); n_va = int(0.15 * n)
        tr_i, va_i, te_i = ci[:n_tr], ci[n_tr:n_tr+n_va], ci[n_tr+n_va:]
        splits.append((tr_i, va_i, te_i))
        tr_xs.append(X_rem[tr_i]); tr_ys.append(y_rem[tr_i])

    X_tr_cat = np.concatenate(tr_xs, axis=0)
    y_tr_cat = np.concatenate(tr_ys, axis=0)
    mu = X_tr_cat.mean(axis=0)
    sigma = X_tr_cat.std(axis=0) + 1e-6

    counts = np.bincount(y_tr_cat, minlength=NUM_CLASSES).astype(np.float64)
    tw = (len(y_tr_cat) / (NUM_CLASSES * np.maximum(counts, 1.0))) ** 0.5
    w_cls = np.clip(tw / tw.mean(), 0.5, 4.0)
    class_w = torch.tensor(w_cls, dtype=torch.float32, device=DEVICE)

    def norm(x): return ((x - mu) / sigma).astype(np.float32)

    X_root = norm(X_root_raw)
    clients, te_xs, te_ys = [], [], []
    for tr_i, va_i, te_i in splits:
        clients.append((norm(X_rem[tr_i]), y_rem[tr_i], norm(X_rem[va_i]), y_rem[va_i]))
        te_xs.append(norm(X_rem[te_i])); te_ys.append(y_rem[te_i])
    X_test = np.concatenate(te_xs, axis=0)
    y_test = np.concatenate(te_ys, axis=0)

    k_sub = max(4, int(0.25 * in_dim))
    shift_cols = rng.choice(in_dim, size=k_sub, replace=False)
    shift_mask = np.zeros(in_dim, dtype=bool); shift_mask[shift_cols] = True
    u = rng.normal(size=k_sub); u = u / (np.linalg.norm(u) + 1e-12) * DRIFT_NORM
    v_shift = np.zeros(in_dim, dtype=np.float32); v_shift[shift_cols] = u

    X_test_shift = apply_drift(X_test, y_test, shift_mask, v_shift, rng)

    perm = rng.permutation(NUM_CLIENTS)
    drift_set = set(perm[:NUM_DRIFT].tolist())
    mal_set = set(perm[:3].tolist()) | set(perm[NUM_DRIFT:NUM_DRIFT+3].tolist())
    hdrift_set = drift_set - mal_set

    model0 = IDSMLP(in_dim, NUM_CLASSES).to(DEVICE)
    global_sd = {k: v.detach().clone() for k, v in model0.state_dict().items()}
    t_keys = get_trainable_keys(global_sd)

    # Persistent states
    theta = np.zeros(NUM_CLIENTS, dtype=np.float64)
    H = np.ones(NUM_CLIENTS, dtype=np.float64)
    prev_deltas = [None] * NUM_CLIENTS
    F_hist = [[] for _ in range(NUM_CLIENTS)]
    B_ref = np.zeros(NUM_CLIENTS, dtype=np.float64)
    n_stat = np.zeros(NUM_CLIENTS, dtype=np.float64)
    fg_hist = None

    pre_f1 = 0.0
    post_f1s, shift_f1s, mal_ws, hdr_ws, agg_ms = [], [], [], [], []

    for r in range(1, ROUNDS + 1):
        sds, deltas, heads, F_rep, n_rep = [], [], [], [], []
        for i in range(NUM_CLIENTS):
            Xtr, ytr, Xva, yva = clients[i]
            if r > R0 and i in drift_set:
                Xtr = apply_drift(Xtr, ytr, shift_mask, v_shift, rng)
                Xva = apply_drift(Xva, yva, shift_mask, v_shift, rng)
            sd_i = train_local(global_sd, in_dim, Xtr, ytr, class_w=class_w)
            d_i = flatten_trainable(sd_i, global_sd, t_keys)
            c_i = flatten_head(sd_i, global_sd)
            fi = eval_f1(sd_i, in_dim, Xva, yva) / 100.0
            ni = float(len(ytr))
            sds.append(sd_i); deltas.append(d_i); heads.append(c_i)
            F_rep.append(fi); n_rep.append(ni)

        if r > R0:
            honest_idx = [i for i in range(NUM_CLIENTS) if i not in mal_set]
            if attack == "alie":
                H_mat = torch.stack([deltas[i] for i in honest_idx], dim=0)
                p_vec = H_mat.mean(dim=0) - Z_ALIE * H_mat.std(dim=0, unbiased=False)
            for i in mal_set:
                if attack == "signflip":
                    deltas[i] = SF_SCALE * deltas[i]
                elif attack == "alie":
                    deltas[i] = p_vec.clone()
                sds[i] = apply_delta_to_sd(global_sd, deltas[i], t_keys)
                heads[i] = flatten_head(sds[i], global_sd)
                if r > W_CAL:
                    F_rep[i] = B_ref[i]
                    n_rep[i] = 3.0 * len(clients[i][1])

        if r <= W_CAL:
            for i in range(NUM_CLIENTS):
                F_hist[i].append(F_rep[i])
            if r == W_CAL:
                for i in range(NUM_CLIENTS):
                    B_ref[i] = np.mean(F_hist[i][-W_B:])
                    n_stat[i] = n_rep[i]

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        D = torch.stack(deltas, dim=0)  # (N, P)
        C = torch.stack(heads, dim=0)   # (N, Ph)
        N = NUM_CLIENTS

        if method == "FedAvg":
            w = np.array(n_rep, dtype=np.float64)
            w = w / (w.sum() + EPS)
            global_sd = aggregate_from_deltas(global_sd, D, sds, w, t_keys)

        elif method == "Multi-Krum":
            m_sel = N - F_BOUND
            k_nn = N - F_BOUND - 2
            dists = torch.cdist(D, D, p=2) ** 2
            d_sorted = torch.sort(dists, dim=1)[0]
            scores = d_sorted[:, 1:k_nn+1].sum(dim=1).cpu().numpy()
            sel = np.argsort(scores)[:m_sel]
            w = np.zeros(N, dtype=np.float64); w[sel] = 1.0 / m_sel
            global_sd = aggregate_from_deltas(global_sd, D, sds, w, t_keys)

        elif method == "Trimmed Mean":
            # Exact coordinate-wise trim + true effective client participation weights
            order = torch.argsort(D, dim=0)
            kept_idx = order[F_BOUND:N-F_BOUND]  # (N - 2f, P)
            D_kept = torch.gather(D, 0, kept_idx)
            D_trim = D_kept.mean(dim=0)
            counts_eff = torch.bincount(kept_idx.reshape(-1), minlength=N).float()
            w = (counts_eff / counts_eff.sum()).cpu().numpy()

            new_sd = apply_delta_to_sd(global_sd, D_trim, t_keys)
            for k in global_sd.keys():
                if "running_" in k:
                    new_sd[k] = torch.stack([s[k].float() for s in sds], dim=0).median(dim=0)[0].to(global_sd[k].dtype)
                elif k.endswith("num_batches_tracked"):
                    new_sd[k] = sds[0][k].clone()
            global_sd = new_sd

        elif method == "FoolsGold":
            if fg_hist is None:
                fg_hist = D.detach().clone()
            else:
                fg_hist = fg_hist + D.detach()
            w = foolsgold_weights(fg_hist)
            global_sd = aggregate_from_deltas(global_sd, D, sds, w, t_keys)

        elif method == "RFA":
            z_med, w = rfa_weiszfeld(D, max_iters=5, nu=1e-5)
            global_sd = aggregate_from_deltas(global_sd, D, sds, w, t_keys)

        elif method == "Bucketing-Krum":
            # Karimireddy et al., ICLR 2022 (bucket size s=2 -> M=10 buckets, f_b=3)
            s_b = 2
            M_b = N // s_b
            f_b = min(3, M_b // 3)
            b_perm = rng.permutation(N)
            buckets = [b_perm[b*s_b:(b+1)*s_b] for b in range(M_b)]
            B_vecs = torch.stack([D[b_idx].mean(dim=0) for b_idx in buckets], dim=0)
            m_sel_b = M_b - f_b
            k_nn_b = max(1, M_b - f_b - 2)
            dists_b = torch.cdist(B_vecs, B_vecs, p=2) ** 2
            scores_b = torch.sort(dists_b, dim=1)[0][:, 1:k_nn_b+1].sum(dim=1).cpu().numpy()
            sel_b = np.argsort(scores_b)[:m_sel_b]
            w = np.zeros(N, dtype=np.float64)
            for b in sel_b:
                for c_idx in buckets[b]:
                    w[c_idx] += 1.0 / (m_sel_b * s_b)
            global_sd = aggregate_from_deltas(global_sd, D, sds, w, t_keys)

        elif method == "FLTrust":
            root_sd = train_local(global_sd, in_dim, X_root, y_root, class_w=None)
            g0 = flatten_trainable(root_sd, global_sd, t_keys)
            g0_norm = g0.norm() + EPS
            d_norms = D.norm(dim=1) + EPS
            cos = (D @ g0) / (d_norms * g0_norm)
            ts = torch.clamp(cos, min=0.0).cpu().numpy()
            if ts.sum() <= 1e-12:
                w = np.zeros(N)
            else:
                w = ts / ts.sum()
                scale = (g0_norm / d_norms).unsqueeze(1)
                D_scaled = D * scale
                global_sd = aggregate_from_deltas(global_sd, D_scaled, sds, w, t_keys)

        elif method == "Q-TDAW":
            n_cap = np.array([min(n_rep[i], n_stat[i]) if r > W_CAL else n_rep[i] for i in range(N)], dtype=np.float64)
            delta_f = np.array([max(0.0, B_ref[i] - F_rep[i]) if r > W_CAL else 0.0 for i in range(N)], dtype=np.float64)

            S = np.ones(N, dtype=np.float64)
            for i in range(N):
                if prev_deltas[i] is not None:
                    cos_t = torch.dot(D[i], prev_deltas[i]) / (D[i].norm() * prev_deltas[i].norm() + EPS)
                    S[i] = 0.5 * (1.0 + float(cos_t.item()))
            T = 0.5 * np.array(F_rep) + 0.3 * S + 0.2 * H

            norms = D.norm(dim=1)
            M_norm = float(norms.median().item())

            D_n = D / (norms.unsqueeze(1) + EPS)
            P_full = (D_n @ D_n.T).clamp(-1.0, 1.0)
            C_n = C / (C.norm(dim=1, keepdim=True) + EPS)
            P_cls = (C_n @ C_n.T).clamp(-1.0, 1.0)

            c_loo = np.zeros(N); d_loo = np.zeros(N)
            rho_full = np.zeros(N); rho_cls = np.zeros(N)
            for i in range(N):
                mask = [j for j in range(N) if j != i]
                m_f = D[mask].median(dim=0)[0]
                m_c = C[mask].median(dim=0)[0]
                c_loo[i] = float(torch.dot(C[i], m_c) / (C[i].norm() * m_c.norm() + EPS))
                d_loo[i] = float((D[i] - m_f).norm())
                rho_full[i] = torch.topk(P_full[i, mask], K_COL)[0].mean().item()
                rho_cls[i] = torch.topk(P_cls[i, mask], K_COL)[0].mean().item()

            m_cls = np.median(c_loo)
            s_cls = max(1.4826 * np.median(np.abs(c_loo - m_cls)), 0.15)
            z_dir = np.maximum((m_cls - c_loo) / s_cls - 1.0, 0.0) + 3.0 * np.maximum(-c_loo, 0.0)

            m_d = np.median(d_loo)
            s_d = max(1.4826 * np.median(np.abs(d_loo - m_d)), 0.20 * max(m_d, 1e-6))
            z_ene = np.maximum((d_loo - m_d) / s_d - 1.5, 0.0)

            zeta_c = np.arctanh(np.clip(rho_cls, -0.9999, 0.9999))
            zeta_f = np.arctanh(np.clip(rho_full, -0.9999, 0.9999))
            m_zc = np.median(zeta_c); low_c = zeta_c[zeta_c <= m_zc]
            s_zc = max(1.4826 * np.median(m_zc - low_c), 0.30)
            m_zf = np.median(zeta_f); low_f = zeta_f[zeta_f <= m_zf]
            s_zf = max(1.4826 * np.median(m_zf - low_f), 0.12)

            z_col = (1.8 * np.maximum((zeta_c - m_zc) / s_zc - 4.0, 0.0) +
                     (rho_full > 0.65).astype(np.float64) * np.maximum((zeta_f - m_zf) / s_zf - 3.0, 0.0))

            z_tot = z_dir + z_ene + z_col
            phi = np.clip(LAMBDA_PHI * z_tot, 0.0, math.pi)
            p_int = np.cos(0.5 * phi) ** 2
            p_anom = np.sin(0.5 * phi) ** 2

            r_rec = (p_int > 0.70).astype(np.float64) * np.maximum(T * p_int - TAU_T, 0.0)
            dtheta_raw = ETA_PHI * p_anom + ETA_D * delta_f * (1.0 - GAMMA_PROT * p_int) - ETA_R * r_rec
            theta = np.clip(theta + dtheta_raw, 0.0, 0.5 * math.pi)

            W = n_cap * (np.cos(theta) ** 2) * p_int
            D_cap = D.clone()
            if M_norm > 1e-12:
                over = norms > (KAPPA * M_norm)
                if over.any():
                    D_cap[over] = D_cap[over] * ((KAPPA * M_norm) / (norms[over].unsqueeze(1) + EPS))
            if W.sum() <= 1e-12:
                w = np.zeros(N)
            else:
                w = W / W.sum()
                global_sd = aggregate_from_deltas(global_sd, D_cap, sds, w, t_keys)
            H = BETA_H * H + (1.0 - BETA_H) * T
            prev_deltas = [D[i].detach().clone() for i in range(N)]

        torch.cuda.synchronize()
        agg_ms.append((time.perf_counter() - t0) * 1000.0)

        if r == R0:
            pre_f1 = eval_f1(global_sd, in_dim, X_test, y_test)
        elif r > R0:
            post_f1s.append(eval_f1(global_sd, in_dim, X_test, y_test))
            shift_f1s.append(eval_f1(global_sd, in_dim, X_test_shift, y_test))
            mal_ws.append(sum(w[i] for i in mal_set) * 100.0)
            hdr_ws.append(sum(w[i] for i in hdrift_set) * 100.0)

    return {
        "attack": attack, "method": method, "trial": trial_id,
        "pre_f1": pre_f1,
        "post_f1": float(np.mean(post_f1s)),
        "shift_f1": float(np.mean(shift_f1s)),
        "f1_drop": pre_f1 - float(np.mean(post_f1s)),
        "mal_w": float(np.mean(mal_ws)),
        "hdr_w": float(np.mean(hdr_ws)),
        "agg_ms": float(np.mean(agg_ms[R0:])),
    }

# =========================
# 6. Holm-Bonferroni Helper
# =========================
def holm_stars(sub_df, metric, higher_is_better=True):
    q_vals = sub_df[sub_df["method"] == "Q-TDAW"].sort_values("trial")[metric].to_numpy()
    baselines = [m for m in METHODS if m != "Q-TDAW"]
    p_raw = {}
    better = {}
    for b in baselines:
        b_vals = sub_df[sub_df["method"] == b].sort_values("trial")[metric].to_numpy()
        diff = q_vals - b_vals
        if np.allclose(diff, 0.0):
            p_raw[b] = 1.0
        else:
            _, p = stats.ttest_rel(q_vals, b_vals)
            p_raw[b] = 1.0 if np.isnan(p) else float(p)
        better[b] = (q_vals.mean() > b_vals.mean()) if higher_is_better else (q_vals.mean() < b_vals.mean())

    ordered = sorted(baselines, key=lambda m: p_raw[m])
    m_tot = len(ordered)
    sig = {}
    running_max = 0.0
    for rank, b in enumerate(ordered):
        adj = min(1.0, p_raw[b] * (m_tot - rank))
        running_max = max(running_max, adj)
        sig[b] = (running_max < 0.05) and better[b]
    return sig

def main():
    print(f"Running CICIoMT2024 v2 Benchmark (with Modern Baselines & Holm Stats) on {DEVICE}")
    X, y, in_dim = load_ciciomt2024()
    print(f"Total loaded: {len(y):,} flows, {in_dim} features")
    rows = []
    for atk in ATTACKS:
        for t_id in TRIALS:
            for m in METHODS:
                res = run_trial(X, y, in_dim, atk, m, t_id)
                rows.append(res)
                print(f"[{atk:8s} | T{t_id} | {m:14s}] Post={res['post_f1']:.2f}% Shift={res['shift_f1']:.2f}% MalW={res['mal_w']:.2f}% HDrW={res['hdr_w']:.2f}% Agg={res['agg_ms']:.1f}ms")
            pd.DataFrame(rows).to_csv(OUT_CSV, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved raw results to {OUT_CSV}")

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Cross-Dataset Generalization on CIC-IoMT-2024 Including Modern Baselines (Mean $\pm$ Std, 5 Trials, Zero Hyperparameter Retuning).}",
        r"\label{tab:ciciomt2024_5t}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.2pt}",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"\textbf{Attack} & \textbf{Method} & \textbf{Post-F1 (\%)}$\uparrow$ & \textbf{Shift-F1 (\%)}$\uparrow$ & \textbf{MalW (\%)}$\downarrow$ & \textbf{HDrW (\%)}$\uparrow$ & \textbf{Agg (ms)} \\",
        r"\midrule",
    ]
    for atk in ATTACKS:
        atk_label = "Adaptive Sign-Flip" if atk == "signflip" else "ALIE Collusion"
        sub = df[df["attack"] == atk]
        sig_post  = holm_stars(sub, "post_f1", True)
        sig_shift = holm_stars(sub, "shift_f1", True)
        sig_mal   = holm_stars(sub, "mal_w", False)
        sig_hdr   = holm_stars(sub, "hdr_w", True)

        for idx, m in enumerate(METHODS):
            sm = sub[sub["method"] == m]
            lbl = atk_label if idx == 0 else ""
            if m == "Q-TDAW":
                m_fmt = r"\textbf{Q-TDAW (Ours)}"
                s1 = s2 = s3 = s4 = ""
            else:
                m_fmt = r"FLTrust$^\dagger$" if m == "FLTrust" else m
                s1 = r"^{*}" if sig_post[m] else ""
                s2 = r"^{*}" if sig_shift[m] else ""
                s3 = r"^{*}" if sig_mal[m] else ""
                s4 = r"^{*}" if sig_hdr[m] else ""
            lines.append(
                f"{lbl} & {m_fmt} & "
                f"${sm['post_f1'].mean():.2f} \\pm {sm['post_f1'].std():.2f}{s1}$ & "
                f"${sm['shift_f1'].mean():.2f} \\pm {sm['shift_f1'].std():.2f}{s2}$ & "
                f"${sm['mal_w'].mean():.2f} \\pm {sm['mal_w'].std():.2f}{s3}$ & "
                f"${sm['hdr_w'].mean():.2f} \\pm {sm['hdr_w'].std():.2f}{s4}$ & "
                f"${sm['agg_ms'].mean():.1f}$ \\\\"
            )
        if atk == ATTACKS[0]:
            lines.append(r"\midrule")
    lines.extend([
        r"\bottomrule",
        r"\multicolumn{7}{p{0.92\textwidth}}{\footnotesize $^\dagger$~FLTrust uses a clean 320-sample server root set. $^{*}$~Q-TDAW significantly outperforms the marked baseline ($p_{\mathrm{Holm}} < 0.05$, two-sided paired $t$-test, $m=7$).}",
        r"\end{tabular}",
        r"\end{table*}"
    ])
    tex = "\n".join(lines)
    with open(OUT_TEX, "w") as f:
        f.write(tex)
    print("\n=== LaTeX Table ===\n" + tex)

if __name__ == "__main__":
    main()
