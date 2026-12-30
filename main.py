"""TRIM pipeline entry point.

    python main.py preprocess                 # step 1: data/cases.csv -> processed/
    python main.py extract                    # steps 2-3: frozen DINOv2-B + mask-guided pooling -> features/
    python main.py train --mode central --scheme cv      # steps 4-6: train, fuse with size, test
    python main.py train --mode fedavg  --scheme loco
    python main.py all                        # everything, both modes and both schemes
"""
import argparse, json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import config as cfg
from trim import preprocess, encoder, splits, probe, fedavg, fusion, metrics
from trim.pooling import block


def load_data(descriptor):
    tumors = pd.read_csv(cfg.PROCESSED / "tumors.csv")
    folds = pd.read_csv(cfg.SPLITS) if cfg.SPLITS.exists() else splits.make_folds(tumors)
    fc = "fold" if "fold" in folds.columns else [c for c in folds.columns if "fold" in c][0]
    key = "tumor_id" if "tumor_id" in folds.columns else "patient_id"      # split file per tumour or per patient
    f = folds[[key, fc]].drop_duplicates(key).rename(columns={fc: "fold"})
    tumors = tumors.merge(f, on=key)
    tumors["patient"] = tumors.center.astype(str) + "/" + tumors.patient_id.astype(str)
    idx = preprocess.select_slices(pd.read_csv(cfg.PROCESSED / "fov100" / "slices_index.csv"))
    F, row = encoder.load()
    X = block(F[[row[f"{t}|{s}"] for t, s in zip(idx.tumor_id, idx.slice_idx)]],
              cfg.PRIMARY if descriptor == "tmgpool" else ["cls", "global"])
    print(f"{len(tumors)} tumours, {len(idx)} slices, descriptor {X.shape[1]}-d ({descriptor})")
    return tumors, idx, X


def train(mode, scheme, descriptor="tmgpool"):
    tumors, sl, X = load_data(descriptor)
    learner = probe.fit_predict if mode == "central" else fedavg.fit_predict
    gen = splits.cv_splits(tumors) if scheme == "cv" else splits.loco_splits(tumors)
    t = tumors.set_index("tumor_id"); test_rows, val_rows, info = [], [], {}
    for name, tr, va, te in gen:
        pt, pv, inf = learner(X, sl, tumors, tr, va, te)
        st, sv = fusion.size_model(tumors, tr, pt.index), fusion.size_model(tumors, tr, pv.index)
        test_rows.append(pd.DataFrame({"tumor_id": pt.index, "split": name, "p_img": pt.values, "p_size": st.values}))
        val_rows.append(pd.DataFrame({"tumor_id": pv.index, "split": name, "p_img": pv.values, "p_size": sv.values}))
        info[name] = inf; print(name, inf)
    cols = ["center", "patient", "label", "fold", "log_vol", "log_bbox"]
    df = pd.concat(test_rows).merge(tumors[["tumor_id"] + cols], on="tumor_id").reset_index(drop=True)
    vdf = pd.concat(val_rows).merge(tumors[["tumor_id"] + cols], on="tumor_id").reset_index(drop=True)
    if scheme == "cv":
        df["p_trim"] = fusion.crossfit(df, "fold")                   # TRIM = TMGPool + size
    else:
        df["p_trim"] = np.nan
        for name in df.split.unique():
            m = df.split == name
            df.loc[m, "p_trim"] = fusion.fit_on_validation(vdf[vdf.split == name], df[m])
    out = cfg.RESULTS / f"{mode}_{scheme}_{descriptor}"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "predictions.csv", index=False)
    rep = evaluate(df, scheme); rep["runs"] = info
    json.dump(rep, open(out / "metrics.json", "w"), indent=2, default=float)
    print(json.dumps({k: v for k, v in rep.items() if k != "runs"}, indent=2, default=float)); print("saved ->", out)


def evaluate(df, scheme):
    y = df.label.values; rep = {}
    names = {"p_img": "TMGPool (image only)", "p_size": "Size only", "p_trim": "TRIM (TMGPool + size)"}
    grp = "fold" if scheme == "cv" else "center"
    for c, nm in names.items():
        p = df[c].values; lo, hi = metrics.bootstrap_ci(y, p, df.patient.values)
        pred = np.zeros(len(df), int)                                  # Youden threshold from the other folds / hospitals
        for k in df[grp].unique():
            m = (df[grp] == k).values; pred[m] = (p[m] >= metrics.youden(y[~m], p[~m])).astype(int)
        r = dict(auc=roc_auc_score(y, p), ci95=[lo, hi], **metrics.threshold_metrics(y, pred))
        if scheme == "loco":
            r["auc_per_centre"] = {k: roc_auc_score(g.label, g[c]) for k, g in df.groupby("center")}
        rep[nm] = r
    rep["DeLong p, TRIM vs Size only"] = metrics.delong(y, df.p_trim.values, df.p_size.values)
    rep["DeLong p, TRIM vs TMGPool"] = metrics.delong(y, df.p_trim.values, df.p_img.values)
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["preprocess", "extract", "train", "all"])
    ap.add_argument("--mode", choices=["central", "fedavg"], default="central")
    ap.add_argument("--scheme", choices=["cv", "loco"], default="cv")
    ap.add_argument("--descriptor", choices=["tmgpool", "global"], default="tmgpool",
                    help="tmgpool = CLS + 4 mask regions (3,840-d); global = CLS + mean of all patches (baseline)")
    a = ap.parse_args()
    if a.step in ("preprocess", "all"): preprocess.run()
    if a.step in ("extract", "all"): encoder.run()
    if a.step == "train": train(a.mode, a.scheme, a.descriptor)
    if a.step == "all":
        for mode in ("central", "fedavg"):
            for scheme in ("cv", "loco"): train(mode, scheme)
