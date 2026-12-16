"""Shared helpers for the model-selection agent. Everything learned is fitted on the training fold only."""
import sys, time, json, os
sys.path.insert(0, '/private/tmp/claude-501/s/915195363699/scratchpad')
import numpy as np, pandas as pd
from harness import load_train, folds, evaluate, log_result
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.metrics import roc_auc_score, average_precision_score

AGENT = 'models'
OUT = '/private/tmp/claude-501/s/915195363699/scratchpad/agent_models'
NJ = int(os.environ.get("NJ", 4))
AGE_ORDER = ['[0-10)', '[10-20)', '[20-30)', '[30-40)', '[40-50)',
             '[50-60)', '[60-70)', '[70-80)', '[80-90)', '[90-100)']
DROP = ['diabetesMed']  # exact duplicate of n_diabetes_meds > 0 (same as project pipeline)


def load():
    X, y, g = load_train()
    X = X.drop(columns=DROP)
    X['age'] = X['age'].map({a: i for i, a in enumerate(AGE_ORDER)}).astype(float)
    return X, y.astype(int), g


def cat_cols(X):
    return [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]


def prep_cat(Xtr, Xva, min_freq=0.01, as_category=True):
    """Fill blanks with 'Unknown', group categories rarer than min_freq (counted on the TRAIN fold) as
    '__rare__', map unseen validation categories to '__rare__'. Returns copies."""
    Xtr, Xva = Xtr.copy(), Xva.copy()
    for c in cat_cols(Xtr):
        tr = Xtr[c].astype(object).where(Xtr[c].notna(), 'Unknown').astype(str)
        va = Xva[c].astype(object).where(Xva[c].notna(), 'Unknown').astype(str)
        freq = tr.value_counts(normalize=True)
        keep = set(freq[freq >= min_freq].index) if min_freq > 0 else set(freq.index)
        tr = tr.where(tr.isin(keep), '__rare__'); va = va.where(va.isin(keep), '__rare__')
        if as_category:
            cats = sorted(set(tr.unique()) | {'__rare__'})
            Xtr[c] = pd.Categorical(tr, categories=cats); Xva[c] = pd.Categorical(va, categories=cats)
        else:
            Xtr[c] = tr; Xva[c] = va
    return Xtr, Xva


def inner_split(Xtr, ytr, frac=0.15, seed=42):
    """Early-stopping split carved out of the TRAINING fold (never the validation fold).
    Grouping by patient isn't possible here (groups aren't passed to fit_predict), so we re-derive groups
    from the global groups series via the index."""
    g = GROUPS.loc[Xtr.index].values
    gss = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
    a, b = next(gss.split(Xtr, ytr, g))
    return a, b


GROUPS = None


def set_groups(g):
    global GROUPS
    GROUPS = g


def inner_folds(X, y, g, n=3, seed=7):
    """Tuning folds: different seed from the reported 5-fold split."""
    return list(StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed).split(X, y, g))


def run(name, fp, X, y, g, notes=''):
    res = evaluate(fp, X, y, g)
    log_result(AGENT, name, res, notes)
    row = {k: v for k, v in res.items() if k != 'oof'}
    row['name'] = name; row['notes'] = notes
    with open(f'{OUT}/my_results.jsonl', 'a') as f:
        f.write(json.dumps(row) + '\n')
    return res
