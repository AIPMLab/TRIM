"""Step 4a. Centralised training: class-balanced L2 logistic regression on the 3,840-d slice descriptor."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import config as cfg


def tumour_scores(slices, p):
    """Tumour score = mean of its slice probabilities."""
    return pd.DataFrame({"tumor_id": slices.tumor_id.values, "p": p}).groupby("tumor_id", sort=False).p.mean()


def fit_predict(X, sl, tumors, tr, va, te):
    """Train on `tr`, choose C on tumour-level validation AUC (strict >, no refit), predict `te`."""
    y = sl.tumor_id.map(tumors.set_index("tumor_id").label).values
    m_tr, m_va, m_te = sl.tumor_id.isin(tr).values, sl.tumor_id.isin(va).values, sl.tumor_id.isin(te).values
    sc = StandardScaler().fit(X[m_tr])
    Xtr, Xva, Xte = sc.transform(X[m_tr]), sc.transform(X[m_va]), sc.transform(X[m_te])
    yva = tumors.set_index("tumor_id").label
    best = (-1, None, None)
    for C in cfg.C_GRID:
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(Xtr, y[m_tr])
        pv = tumour_scores(sl[m_va], clf.predict_proba(Xva)[:, 1])
        a = roc_auc_score(yva[pv.index], pv.values)
        if a > best[0]:
            best = (a, C, clf)
    a, C, clf = best
    pt = tumour_scores(sl[m_te], clf.predict_proba(Xte)[:, 1])
    pv = tumour_scores(sl[m_va], clf.predict_proba(Xva)[:, 1])
    return pt, pv, dict(C=C, val_auc=a)
