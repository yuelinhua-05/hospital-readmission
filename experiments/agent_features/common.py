"""Shared bits for the feature-engineering agent.
NOTE: harness.raw_train() is misaligned (X index is the reset index AFTER dropping
expired/hospice rows, not the raw CSV row index). raw_aligned() reproduces notebook 01's
row filter + reset_index so rows line up with load_train()."""
import sys
sys.path.insert(0, '/private/tmp/claude-501/s/915195363699/scratchpad')
import numpy as np, pandas as pd
from harness import load_train, folds, evaluate, log_result, PROJ
from xgboost import XGBClassifier

EXPIRED_HOSPICE = [11, 13, 14, 19, 20, 21]


def raw_aligned():
    X, y, g = load_train()
    raw = pd.read_csv(f"{PROJ}/hospital_readmission_dataset/diabetic_data.csv",
                      na_values=['?'], keep_default_na=False, low_memory=False)
    raw = raw[~raw['discharge_disposition_id'].isin(EXPIRED_HOSPICE)].reset_index(drop=True)
    raw = raw.loc[X.index].drop(columns=['readmitted'])
    assert (raw['patient_nbr'].values == g.values).all()
    assert (raw['time_in_hospital'].values == X['time_in_hospital'].values).all()
    return raw


def to_cat(X_tr, X_va):
    """object/str -> pandas category with categories fitted on the train fold."""
    X_tr = X_tr.copy(); X_va = X_va.copy()
    for c in X_tr.columns:
        if X_tr[c].dtype == object or str(X_tr[c].dtype) in ('str', 'string', 'category'):
            a = X_tr[c].astype(object).fillna('Unknown').astype(str)
            b = X_va[c].astype(object).fillna('Unknown').astype(str)
            cats = pd.Index(sorted(a.unique()))
            X_tr[c] = pd.Categorical(a, categories=cats)
            X_va[c] = pd.Categorical(b, categories=cats)
    return X_tr, X_va


XGB_PARAMS = dict(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8,
                  colsample_bytree=0.8, tree_method='hist', enable_categorical=True,
                  random_state=42, n_jobs=4, eval_metric='auc')


def make_fp(drop=(), infold=None):
    """Baseline XGB fit_predict. infold(X_tr, y_tr, X_va) -> (X_tr, X_va) for learned transforms."""
    def fp(X_tr, y_tr, X_va):
        X_tr = X_tr.drop(columns=list(drop), errors='ignore'); X_va = X_va.drop(columns=list(drop), errors='ignore')
        if infold is not None:
            X_tr, X_va = infold(X_tr, y_tr, X_va)
        X_tr, X_va = to_cat(X_tr, X_va)
        spw = (y_tr == 0).sum() / (y_tr == 1).sum()
        m = XGBClassifier(scale_pos_weight=spw, **XGB_PARAMS)
        m.fit(X_tr, y_tr)
        return m.predict_proba(X_va)[:, 1]
    return fp


def run(name, X, y, g, notes='', **kw):
    res = evaluate(make_fp(**kw), X, y, g)
    log_result('features', name, res, notes)
    return res


from sklearn.metrics import roc_auc_score, average_precision_score
def per_fold(oof, X, y, g):
    a, p = [], []
    for tr, va in folds(X, y, g):
        a.append(roc_auc_score(y.iloc[va], oof[va])); p.append(average_precision_score(y.iloc[va], oof[va]))
    return np.array(a), np.array(p)
