"""Step 5. Late fusion with tumour size -> TRIM = TMGPool + size."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

SIZE = ["log_vol", "log_bbox"]
logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))


def _lr(Xtr, ytr):
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(class_weight="balanced", max_iter=1000).fit(sc.transform(Xtr), ytr)
    return lambda X: m.predict_proba(sc.transform(X))[:, 1]


def size_model(tumors, tr, pred_ids):
    """Size-only baseline (log volume, log bounding box), trained on the training tumours of a split."""
    t = tumors.set_index("tumor_id")
    f = _lr(t.loc[tr, SIZE].values, t.loc[tr, "label"].values)
    return pd.Series(f(t.loc[pred_ids, SIZE].values), index=pred_ids)


def trim_features(df):
    return np.c_[logit(df.p_img.values), df[SIZE].values]


def crossfit(df, group="fold"):
    """5-fold CV: TRIM for fold k is fitted on the out-of-fold image scores of the other folds (no leakage)."""
    out = pd.Series(np.nan, index=df.index)
    for k in df[group].unique():
        tr, te = df[group] != k, df[group] == k
        out[te] = _lr(trim_features(df[tr]), df.label[tr].values)(trim_features(df[te]))
    return out


def fit_on_validation(val_df, test_df):
    """LOCO: TRIM is fitted on the validation tumours of the training hospitals, applied to the unseen hospital."""
    return _lr(trim_features(val_df), val_df.label.values)(trim_features(test_df))
