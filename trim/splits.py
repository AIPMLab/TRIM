"""Patient-level splits: 5-fold CV (stratified by centre x label) and leave-one-centre-out (LOCO)."""
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
import config as cfg


def make_folds(tumors, out=cfg.SPLITS):
    """All tumours of a patient fall in the same fold. Test = fold k, validation = fold k+1, train = rest."""
    pid = tumors.center.astype(str) + "/" + tumors.patient_id.astype(str)
    strata = tumors.center.astype(str) + "_" + tumors.label.astype(str)
    sgk = StratifiedGroupKFold(n_splits=cfg.N_FOLDS, shuffle=True, random_state=cfg.SEED)
    fold = pd.Series(-1, index=tumors.index)
    for k, (_, te) in enumerate(sgk.split(tumors, strata, groups=pid)):
        fold.iloc[te] = k
    f = pd.DataFrame({"tumor_id": tumors.tumor_id, "patient": pid, "fold": fold.values})
    out.parent.mkdir(parents=True, exist_ok=True); f.to_csv(out, index=False)
    return f


def cv_splits(tumors):
    """Yields (name, train_ids, val_ids, test_ids) for the 5 CV folds."""
    for k in range(cfg.N_FOLDS):
        v = (k + 1) % cfg.N_FOLDS
        yield (f"fold{k}", tumors.tumor_id[(tumors.fold != k) & (tumors.fold != v)],
               tumors.tumor_id[tumors.fold == v], tumors.tumor_id[tumors.fold == k])


def loco_splits(tumors):
    """Yields (name, train, val, test): test = one whole hospital; validation = fold-0 patients of the other hospitals."""
    for c in sorted(tumors.center.unique()):
        rest = tumors[tumors.center != c]
        yield (f"loco_{c}", rest.tumor_id[rest.fold != 0], rest.tumor_id[rest.fold == 0], tumors.tumor_id[tumors.center == c])
