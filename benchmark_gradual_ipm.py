import os, glob, math, random, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score

BASE_DIR = "/kaggle/input/datasets/outstandard09/ciciomt2024/Dataset/WiFI_and_MQTT/train"
OUT_CSV  = "/kaggle/working/results_gradual_ipm.csv"
DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_CLIENTS, ALPHA, MIN_S = 20, 0.3, 180
MAX_PER_CLASS, NUM_CLASSES = 20000, 4
ROUNDS, W_CAL, W_B, R0 = 20, 5, 3, 10
LOCAL_EPOCHS, BATCH_SIZE, LR = 3, 256, 1e-3
NUM_DRIFT, DRIFT_NORM, JITTER_STD = 8, 3.0, 0.10
F_BOUND, SF_SCALE, IPM_EPS = 5, -2.0, 0.5
LAMBDA_PHI, ETA_PHI, ETA_D, ETA_R, GAMMA_PROT, TAU_T, KAPPA, BETA_H, K_COL, EPS = 1.0, 1.2, 1.2, 0.5, 0.85, 0.55, 1.6, 0.8, 3, 1e-12

SCENARIOS = ["gradual_sf", "ipm"]
METHODS   = ["FedAvg", "Multi-Krum", "Trimmed Mean", "Q-TDAW"]
TRIALS    = [1, 2, 3]

def load_data():
    rng = np.random.default_rng(42)
    all_csvs = sorted(glob.glob(os.path.join(BASE_DIR, "*.csv")))
    def pick(pats): return [p for p in all_csvs if any(x in os.path.basename(p) for x in pats)]
    cmap = {0: pick(["Benign_train"]), 1: pick(["MQTT-DDoS-Connect_Flood_train"]),
            2: pick(["TCP_IP-DDoS-SYN"]), 3: pick(["ARP_Spoofing_train"])}
    xs, ys, cols = [], [], None
    for c, fs in cmap.items():
        dfs = []
        for f in fs:
            df = pd.read_csv(f, low_memory=False)
            if cols is None: cols = [col for col in df.columns if col.lower() not in ("label","class","target")]
            dfs.append(df[cols])
        v = pd.concat(dfs, ignore_index=True).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(np.float32)
        if len(v) > MAX_PER_CLASS: v = v[rng.choice(len(v), MAX_PER_CLASS, replace=False)]
        xs.append(v); ys.append(np.full(len(v), c, np.int64))
    return np.concatenate(xs), np.concatenate(ys), len(cols)

def dirichlet_part(y, seed):
    rng = np.random.default_rng(seed)
    while True:
        c_idx = [[] for _ in range(NUM_CLIENTS)]
        for c in np.unique(y):
            ic = np.where(y == c)[0]; rng.shuffle(ic)
            p = rng.dirichlet(np.repeat(ALPHA, NUM_CLIENTS))
            for i, part in enumerate(np.split(ic, (np.cumsum(p)*len(ic)).astype(int)[:-1])):
                c_idx[i].extend(part.tolist())
        if all(len(ci) >= MIN_S for ci in c_idx): return [np.array(ci) for ci in c_idx]

class IDSMLP(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(),
        )
        self.head = nn.Linear(64, NUM_CLASSES)
    def forward(self, x): return self.head(self.net(x))

def t_keys_of(sd): return [k for k in sd if "num_batches_tracked" not in k and "running_" not in k]
def flat(sd, ref, ks): return torch.cat([(sd[k]-ref[k]).float().reshape(-1) for k in ks])
def flat_h(sd, ref): return torch.cat([(sd[k]-ref[k]).float().reshape(-1) for k in ref if k.startswith("head.")])
def apply_d(ref, dv, ks):
    out = {k: v.clone() for k, v in ref.items()}; pos = 0
    for k in ks:
        n = out[k].numel(); out[k] = (ref[k].float() + dv[pos:pos+n].view_as(ref[k])).to(ref[k].dtype); pos += n
    return out

def agg_w(ref, D, sds, w, ks):
    wt = torch.tensor(w, dtype=torch.float32, device=D.device)
    out = apply_d(ref, (wt.unsqueeze(1)*D).sum(0), ks)
    ti = int(np.argmax(w))
    for k in ref:
        if "running_" in k:
            acc = sum(float(wi)*si[k].float() for si, wi in zip(sds, w) if wi > 0)
            out[k] = acc.to(ref[k].dtype)
        elif k.endswith("num_batches_tracked"): out[k] = sds[ti][k].clone()
    return out

def train_l(sd, d, X, y, cw):
    m = IDSMLP(d).to(DEVICE); m.load_state_dict(sd); m.train()
    opt = torch.optim.Adam(m.parameters(), lr=LR); crit = nn.CrossEntropyLoss(weight=cw)
    for _ in range(LOCAL_EPOCHS):
        for bx, by in DataLoader(TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).long()), batch_size=BATCH_SIZE, shuffle=True):
            if bx.size(0) == 1: continue
            opt.zero_grad(); crit(m(bx.to(DEVICE)), by.to(DEVICE)).backward(); opt.step()
    return {k: v.detach().clone() for k, v in m.state_dict().items()}

@torch.no_grad()
def ev_f1(sd, d, X, y):
    m = IDSMLP(d).to(DEVICE); m.load_state_dict(sd); m.eval()
    p = [m(torch.from_numpy(X[i:i+1024]).float().to(DEVICE)).argmax(1).cpu().numpy() for i in range(0, len(X), 1024)]
    return float(f1_score(y, np.concatenate(p), average="macro") * 100.0)

def apply_drift(X, y, mask, vs, rng, scale=1.0):
    Xd = X.copy(); atk = y != 0; ben = ~atk
    vs_s = vs * scale
    if atk.any():
        es = np.zeros_like(Xd[atk]); es[:, mask] = rng.normal(0, 0.15 * scale, (atk.sum(), mask.sum()))
        Xd[atk] = Xd[atk] + vs_s + es + rng.normal(0, JITTER_STD, Xd[atk].shape)
    if ben.any():
        Xd[ben] = Xd[ben] + 0.25 * vs_s + rng.normal(0, JITTER_STD, Xd[ben].shape)
    return Xd.astype(np.float32)

def run_trial(X, y, d, scen, method, tid):
    seed = 42 + 1000 * tid
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    c_idx = dirichlet_part(y, seed)
    splits, tx, ty = [], [], []
    for ci in c_idx:
        rng.shuffle(ci); n = len(ci); n1, n2 = int(0.7*n), int(0.15*n)
        splits.append((ci[:n1], ci[n1:n1+n2], ci[n1+n2:])); tx.append(X[ci[:n1]]); ty.append(y[ci[:n1]])
    Xc, yc = np.concatenate(tx), np.concatenate(ty)
    mu, sig = Xc.mean(0), Xc.std(0) + 1e-6
    cnt = np.bincount(yc, minlength=NUM_CLASSES).astype(np.float64)
    tw = (len(yc)/(NUM_CLASSES*np.maximum(cnt,1)))**0.5
    cw = torch.tensor(np.clip(tw/tw.mean(), 0.5, 4.0), dtype=torch.float32, device=DEVICE)
    norm = lambda a: ((a-mu)/sig).astype(np.float32)
    clients = [(norm(X[a]), y[a], norm(X[b]), y[b]) for a,b,c in splits]
    Xt, yt = np.concatenate([norm(X[c]) for a,b,c in splits]), np.concatenate([y[c] for a,b,c in splits])

    ks = max(4, int(0.25*d)); sc = rng.choice(d, ks, replace=False)
    mask = np.zeros(d, bool); mask[sc] = True; u = rng.normal(size=ks); u = u/(np.linalg.norm(u)+1e-12)*DRIFT_NORM
    vs = np.zeros(d, np.float32); vs[sc] = u
    Xt_sh = apply_drift(Xt, yt, mask, vs, rng, scale=1.0)

    perm = rng.permutation(NUM_CLIENTS)
    d_set = set(perm[:NUM_DRIFT].tolist())
    m_set = set(perm[:3].tolist()) | set(perm[NUM_DRIFT:NUM_DRIFT+3].tolist())
    h_drift = d_set - m_set

    g_sd = {k: v.detach().clone() for k, v in IDSMLP(d).to(DEVICE).state_dict().items()}
    t_ks = t_keys_of(g_sd)
    theta, H = np.zeros(NUM_CLIENTS), np.ones(NUM_CLIENTS)
    prev_d, Fh = [None]*NUM_CLIENTS, [[] for _ in range(NUM_CLIENTS)]
    B, ns = np.zeros(NUM_CLIENTS), np.zeros(NUM_CLIENTS)
    pf1, sf1, mw, hw = [], [], [], []

    for r in range(1, ROUNDS+1):
        d_scale = (r - R0) / (ROUNDS - R0) if (scen == "gradual_sf" and r > R0) else (1.0 if r > R0 else 0.0)
        sds, ds, hs, Fr, nr = [], [], [], [], []
        for i in range(NUM_CLIENTS):
            Xtr, ytr, Xva, yva = clients[i]
            if r > R0 and i in d_set:
                Xtr = apply_drift(Xtr, ytr, mask, vs, rng, scale=d_scale)
                Xva = apply_drift(Xva, yva, mask, vs, rng, scale=d_scale)
            si = train_l(g_sd, d, Xtr, ytr, cw)
            sds.append(si); ds.append(flat(si, g_sd, t_ks)); hs.append(flat_h(si, g_sd))
            Fr.append(ev_f1(si, d, Xva, yva)/100.0); nr.append(float(len(ytr)))

        if r > R0:
            hi = [i for i in range(NUM_CLIENTS) if i not in m_set]
            mu_h = torch.stack([ds[i] for i in hi]).mean(0)
            for i in m_set:
                if scen == "gradual_sf":
                    ds[i] = SF_SCALE * ds[i]
                elif scen == "ipm":
                    ds[i] = -IPM_EPS * mu_h
                sds[i] = apply_d(g_sd, ds[i], t_ks); hs[i] = flat_h(sds[i], g_sd)
                if r > W_CAL: Fr[i] = B[i]; nr[i] = 3.0*len(clients[i][1])

        if r <= W_CAL:
            for i in range(NUM_CLIENTS): Fh[i].append(Fr[i])
            if r == W_CAL:
                for i in range(NUM_CLIENTS): B[i] = np.mean(Fh[i][-W_B:]); ns[i] = nr[i]

        D, C, N = torch.stack(ds), torch.stack(hs), NUM_CLIENTS
        if method == "FedAvg":
            w = np.array(nr, np.float64); w /= (w.sum() + EPS)
            g_sd = agg_w(g_sd, D, sds, w, t_ks)
        elif method == "Multi-Krum":
            m_sel, k_nn = N - F_BOUND, N - F_BOUND - 2
            dists = torch.cdist(D, D, p=2) ** 2
            scores = torch.sort(dists, dim=1)[0][:, 1:k_nn+1].sum(1).cpu().numpy()
            sel = np.argsort(scores)[:m_sel]
            w = np.zeros(N); w[sel] = 1.0 / m_sel
            g_sd = agg_w(g_sd, D, sds, w, t_ks)
        elif method == "Trimmed Mean":
            order = torch.argsort(D, dim=0)
            kept = order[F_BOUND:N-F_BOUND]
            D_trim = torch.gather(D, 0, kept).mean(0)
            cnt_e = torch.bincount(kept.reshape(-1), minlength=N).float()
            w = (cnt_e / cnt_e.sum()).cpu().numpy()
            new_sd = apply_d(g_sd, D_trim, t_ks)
            for k in g_sd:
                if "running_" in k: new_sd[k] = torch.stack([s[k].float() for s in sds]).median(0)[0].to(g_sd[k].dtype)
                elif k.endswith("num_batches_tracked"): new_sd[k] = sds[0][k].clone()
            g_sd = new_sd
        elif method == "Q-TDAW":
            ncap = np.array([min(nr[i], ns[i]) if r > W_CAL else nr[i] for i in range(N)])
            df = np.array([max(0.0, B[i]-Fr[i]) if r > W_CAL else 0.0 for i in range(N)])
            S = np.array([0.5*(1.0 + float((torch.dot(D[i], prev_d[i])/(D[i].norm()*prev_d[i].norm()+EPS)).item())) if prev_d[i] is not None else 1.0 for i in range(N)])
            T = 0.5*np.array(Fr) + 0.3*S + 0.2*H
            norms = D.norm(dim=1); Mn = float(norms.median().item())
            Pf = ((D/(norms.unsqueeze(1)+EPS)) @ (D/(norms.unsqueeze(1)+EPS)).T).clamp(-1,1)
            Pc = ((C/(C.norm(dim=1,keepdim=True)+EPS)) @ (C/(C.norm(dim=1,keepdim=True)+EPS)).T).clamp(-1,1)
            cl, dl, rf, rc = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
            for i in range(N):
                mk = [j for j in range(N) if j != i]
                mf, mc = D[mk].median(0)[0], C[mk].median(0)[0]
                cl[i] = float(torch.dot(C[i], mc)/(C[i].norm()*mc.norm()+EPS))
                dl[i] = float((D[i]-mf).norm())
                rf[i], rc[i] = torch.topk(Pf[i,mk], K_COL)[0].mean().item(), torch.topk(Pc[i,mk], K_COL)[0].mean().item()
            mcl = np.median(cl); scl = max(1.4826*np.median(np.abs(cl-mcl)), 0.15)
            zd = np.maximum((mcl-cl)/scl - 1.0, 0) + 3.0*np.maximum(-cl, 0)
            md = np.median(dl); sd_ = max(1.4826*np.median(np.abs(dl-md)), 0.20*max(md, 1e-6))
            ze = np.maximum((dl-md)/sd_ - 1.5, 0)
            zc_, zf_ = np.arctanh(np.clip(rc,-0.9999,0.9999)), np.arctanh(np.clip(rf,-0.9999,0.9999))
            mzc, mzf = np.median(zc_), np.median(zf_)
            szc = max(1.4826*np.median(mzc - zc_[zc_ <= mzc]), 0.30)
            szf = max(1.4826*np.median(mzf - zf_[zf_ <= mzf]), 0.12)
            zc = 1.8*np.maximum((zc_-mzc)/szc - 4.0, 0) + (rf > 0.65)*np.maximum((zf_-mzf)/szf - 3.0, 0)
            phi = np.clip(LAMBDA_PHI*(zd+ze+zc), 0, math.pi)
            pi_, pa = np.cos(0.5*phi)**2, np.sin(0.5*phi)**2
            rec = (pi_ > 0.70)*np.maximum(T*pi_ - TAU_T, 0)
            theta = np.clip(theta + ETA_PHI*pa + ETA_D*df*(1-GAMMA_PROT*pi_) - ETA_R*rec, 0, 0.5*math.pi)
            W = ncap*(np.cos(theta)**2)*pi_
            Dc = D.clone()
            if Mn > 1e-12:
                ov = norms > KAPPA*Mn
                if ov.any(): Dc[ov] = Dc[ov]*((KAPPA*Mn)/(norms[ov].unsqueeze(1)+EPS))
            w = W/W.sum() if W.sum() > 1e-12 else np.zeros(N)
            if W.sum() > 1e-12: g_sd = agg_w(g_sd, Dc, sds, w, t_ks)
            H = BETA_H*H + (1-BETA_H)*T; prev_d = [D[i].detach().clone() for i in range(N)]

        if r > R0:
            pf1.append(ev_f1(g_sd, d, Xt, yt)); sf1.append(ev_f1(g_sd, d, Xt_sh, yt))
            mw.append(sum(w[i] for i in m_set)*100.0); hw.append(sum(w[i] for i in h_drift)*100.0)

    return {"scenario": scen, "method": method, "trial": tid,
            "post_f1": float(np.mean(pf1)), "shift_f1": float(np.mean(sf1)),
            "mal_w": float(np.mean(mw)), "hdr_w": float(np.mean(hw))}

def main():
    X, y, d = load_data()
    rows = []
    for s in SCENARIOS:
        for t in TRIALS:
            for m in METHODS:
                res = run_trial(X, y, d, s, m, t); rows.append(res)
                print(f"[{s:10s} | T{t} | {m:12s}] Post={res['post_f1']:.2f}% Shift={res['shift_f1']:.2f}% MalW={res['mal_w']:.2f}% HDrW={res['hdr_w']:.2f}%")
            pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    df = pd.DataFrame(rows)
    print("\n=== Summary ===")
    print(df.groupby(["scenario", "method"])[["post_f1","shift_f1","mal_w","hdr_w"]].agg(["mean","std"]).round(2))

if __name__ == "__main__":
    main()
