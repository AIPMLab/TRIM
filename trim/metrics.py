"""Evaluation: AUC with patient-level bootstrap CI, paired DeLong test, threshold metrics."""
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, balanced_accuracy_score, f1_score, recall_score
import config as cfg


def bootstrap_ci(y, p, groups, n=cfg.N_BOOT, seed=42):
    """95% CI of the AUC; patients (not tumours) are resampled, so multi-tumour patients stay together."""
    rng = np.random.default_rng(seed); g = np.asarray(groups); u = np.unique(g)
    idx = {k: np.where(g == k)[0] for k in u}; a = []
    for _ in range(n):
        i = np.concatenate([idx[k] for k in rng.choice(u, len(u))])
        if 0 < y[i].sum() < len(i): a.append(roc_auc_score(y[i], p[i]))
    return tuple(np.percentile(a, [2.5, 97.5]))


def _midrank(x):
    j = np.argsort(x); z = x[j]; n = len(x); t = np.zeros(n); i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]: k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1; i = k
    out = np.empty(n); out[j] = t; return out


def delong(y, p1, p2):
    """Two-sided p-value of the paired DeLong test for AUC(p1) vs AUC(p2)."""
    y = np.asarray(y).astype(bool); P = np.vstack([p1, p2]); m, n = y.sum(), (~y).sum()
    X, Y = P[:, y], P[:, ~y]
    tx = np.array([_midrank(r) for r in X]); ty = np.array([_midrank(r) for r in Y]); tz = np.array([_midrank(r) for r in P[:, np.r_[np.where(y)[0], np.where(~y)[0]]]])
    auc = tz[:, :m].sum(1) / (m * n) - (m + 1) / (2 * n)
    v10 = (tz[:, :m] - tx) / n; v01 = 1 - (tz[:, m:] - ty) / m
    s = np.cov(v10) / m + np.cov(v01) / n
    z = (auc[0] - auc[1]) / np.sqrt(max(s[0, 0] + s[1, 1] - 2 * s[0, 1], 1e-12))
    return float(2 * stats.norm.sf(abs(z)))


def youden(y, p):
    fpr, tpr, th = roc_curve(y, p); return th[np.argmax(tpr - fpr)]


def threshold_metrics(y, pred):
    return dict(accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred), f1=f1_score(y, pred),
                sensitivity=recall_score(y, pred), specificity=recall_score(y, pred, pos_label=0))
