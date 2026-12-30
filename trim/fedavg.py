"""Step 4b. Federated training with FedAvg: each hospital is one client; only model weights leave a hospital.

1. Federated standardisation (once): every client sends n_k, S_k = sum x, Q_k = sum x^2; the server
   returns the global mean and SD, so no client ever shares its features.
2. FedAvg rounds: the server sends the global logistic-regression weights; each client runs one local epoch
   of SGD on its own slices; the server averages the returned weights, weighted by n_k / n.
3. The round (and weight decay) with the best validation AUC is kept; predictions are averaged over seeds.
The 4 clients are simulated on one machine. One model = 3,841 float32 numbers, about 15 KB per round.
"""
import numpy as np
from sklearn.metrics import roc_auc_score
import config as cfg
from trim.probe import tumour_scores


def federated_standardisation(clients):
    n = sum(len(X) for X, _ in clients)
    S = sum(X.sum(0) for X, _ in clients); Q = sum((X.astype(np.float64) ** 2).sum(0) for X, _ in clients)
    mu = S / n; sd = np.sqrt(np.maximum(Q / n - mu ** 2, 1e-12))
    return mu.astype(np.float32), sd.astype(np.float32)


def local_epoch(w, b, X, y, rng, wd):
    """One epoch of mini-batch SGD on class-balanced logistic loss (runs inside a hospital)."""
    pos = max(y.mean(), 1e-6); cw = np.where(y == 1, 0.5 / pos, 0.5 / max(1 - pos, 1e-6))
    order = rng.permutation(len(y))
    for s in range(0, len(y), cfg.FL_BATCH):
        i = order[s:s + cfg.FL_BATCH]
        z = X[i] @ w + b; p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        g = cw[i] * (p - y[i])
        w = w - cfg.FL_LR * (X[i].T @ g / len(i) + wd * w)
        b = b - cfg.FL_LR * g.mean()
    return w, b


def fit_predict(X, sl, tumors, tr, va, te):
    """Same interface as probe.fit_predict; clients = hospitals of the training tumours."""
    lab = tumors.set_index("tumor_id").label
    cen = tumors.set_index("tumor_id").center
    y = sl.tumor_id.map(lab).values.astype(np.float32)
    m_tr, m_va, m_te = sl.tumor_id.isin(tr).values, sl.tumor_id.isin(va).values, sl.tumor_id.isin(te).values
    site = sl.tumor_id.map(cen).values
    raw = [(X[m_tr & (site == c)], y[m_tr & (site == c)]) for c in sorted(set(site[m_tr]))]
    mu, sd = federated_standardisation(raw)
    clients = [((Xc - mu) / sd, yc) for Xc, yc in raw]
    Xva, Xte = (X[m_va] - mu) / sd, (X[m_te] - mu) / sd
    n = np.array([len(yc) for _, yc in clients], float); share = n / n.sum()
    pte, pva, info = [], [], []
    for seed in cfg.FL_SEEDS:
        best = (-1, None)
        for wd in cfg.FL_WEIGHT_DECAY:
            rng = np.random.default_rng(seed); w = np.zeros(X.shape[1], np.float32); b = 0.0
            for r in range(cfg.FL_ROUNDS):
                upd = [local_epoch(w.copy(), b, Xc, yc, rng, wd) for Xc, yc in clients]   # on each client
                w = sum(s * u[0] for s, u in zip(share, upd)); b = sum(s * u[1] for s, u in zip(share, upd))   # FedAvg
                pv = tumour_scores(sl[m_va], 1 / (1 + np.exp(-(Xva @ w + b))))
                a = roc_auc_score(lab[pv.index], pv.values)
                if a > best[0]:
                    best = (a, (w.copy(), b, wd, r + 1))
        w, b, wd, r = best[1]
        pte.append(tumour_scores(sl[m_te], 1 / (1 + np.exp(-(Xte @ w + b)))))
        pva.append(tumour_scores(sl[m_va], 1 / (1 + np.exp(-(Xva @ w + b)))))
        info.append(dict(seed=seed, weight_decay=wd, round=r, val_auc=best[0]))
    return sum(pte) / len(pte), sum(pva) / len(pva), dict(runs=info)
