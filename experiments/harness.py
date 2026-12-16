"""Shared experiment harness: TRAINING DATA ONLY. The test set is never loaded here.

Usage (from any agent script):
    import sys; sys.path.insert(0, '/private/tmp/claude-501/s/915195363699/scratchpad')
    from harness import load_train, raw_train, FOLDS, evaluate, log_result
"""
import json, time, os
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project folder (experiments/..)
SCRATCH = "/private/tmp/claude-501/s/915195363699/scratchpad"
RESULTS = os.path.join(SCRATCH, "results.jsonl")


def load_train():
    """Current engineered training features (48 cols), target, patient groups. Index = raw CSV row index."""
    X = pd.read_pickle(f"{PROJ}/processed_data/X_train.pkl")
    y = pd.read_pickle(f"{PROJ}/processed_data/y_train.pkl")
    g = pd.read_pickle(f"{PROJ}/processed_data/groups_train.pkl")
    return X, y, g


def raw_train():
    """Raw diabetic_data.csv rows restricted to the TRAINING index ('?' -> NaN).
    Drops readmitted (target source) so it can't leak into features."""
    X, _, _ = load_train()
    raw = pd.read_csv(f"{PROJ}/hospital_readmission_dataset/diabetic_data.csv", na_values="?", low_memory=False)
    # FIX (cleaning agent): X's index is the row index AFTER notebook 01 drops expired/hospice rows and
    # calls reset_index(drop=True) -- not the raw CSV row index. Reproduce that step before aligning.
    raw = raw[~raw["discharge_disposition_id"].isin([11, 13, 14, 19, 20, 21])].reset_index(drop=True)
    raw = raw.loc[X.index]
    _, _, g = load_train()
    assert (raw["patient_nbr"].values == g.values).all(), "raw_train misaligned with X"
    raw = raw.drop(columns=["readmitted"])
    return raw


def folds(X, y, g, n=5):
    """Fixed patient-grouped, stratified folds (random_state=42). Same for every agent."""
    sgkf = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=42)
    return list(sgkf.split(X, y, g))


def evaluate(fit_predict, X, y, g, n=5):
    """fit_predict(X_tr, y_tr, X_va) -> probability/score for X_va. Fit EVERYTHING learned inside it.
    Returns dict with mean/sd AUC, PR-AUC, and out-of-fold predictions."""
    oof = np.zeros(len(y)); aucs, aps = [], []
    t = time.time()
    for tr, va in folds(X, y, g, n):
        p = np.asarray(fit_predict(X.iloc[tr], y.iloc[tr], X.iloc[va]))
        oof[va] = p
        aucs.append(roc_auc_score(y.iloc[va], p)); aps.append(average_precision_score(y.iloc[va], p))
    return dict(auc=float(np.mean(aucs)), auc_sd=float(np.std(aucs)),
                pr_auc=float(np.mean(aps)), pr_auc_sd=float(np.std(aps)),
                oof_auc=float(roc_auc_score(y, oof)), secs=round(time.time() - t, 1), oof=oof)


def log_result(agent, name, res, notes=""):
    """Append one experiment to the shared results log (and save OOF preds for later ensembling)."""
    os.makedirs(f"{SCRATCH}/oof", exist_ok=True)
    safe = "".join(c if c.isalnum() else "_" for c in f"{agent}__{name}")[:120]
    np.save(f"{SCRATCH}/oof/{safe}.npy", res["oof"])
    row = {k: v for k, v in res.items() if k != "oof"}
    row.update(agent=agent, name=name, notes=notes, oof_file=f"oof/{safe}.npy")
    with open(RESULTS, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"[{agent}] {name}: AUC {res['auc']:.4f}±{res['auc_sd']:.4f}  PR-AUC {res['pr_auc']:.4f}  ({res['secs']}s)")
