"""In-fold (learned) transformers. Everything here is fitted on the training fold only."""
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold


class TargetEncoder:
    """Smoothed target-mean encoding for high-cardinality categoricals.
    Training rows get OUT-OF-FOLD encodings (inner GroupKFold by patient) so a row never
    sees its own label; validation/test rows get encodings fitted on the whole training fold.
    Original columns are dropped (or kept, keep=True)."""

    def __init__(self, cols, groups, m=50, n_inner=5, keep=False, suffix='_te'):
        self.cols, self.groups, self.m, self.n_inner, self.keep, self.suffix = cols, groups, m, n_inner, keep, suffix

    def _stats(self, x, y):
        prior = y.mean()
        st = pd.DataFrame({'x': x.values, 'y': y.values}).groupby('x')['y'].agg(['sum', 'count'])
        return (st['sum'] + self.m * prior) / (st['count'] + self.m), prior

    def fit_transform(self, X_tr, y_tr, X_va):
        X_tr = X_tr.copy(); X_va = X_va.copy()
        grp = self.groups.loc[X_tr.index].values
        for c in self.cols:
            xt = X_tr[c].astype(object).fillna('Missing')
            xv = X_va[c].astype(object).fillna('Missing')
            enc_tr = np.zeros(len(X_tr))
            for itr, iva in GroupKFold(self.n_inner).split(X_tr, y_tr, grp):
                mp, prior = self._stats(xt.iloc[itr], y_tr.iloc[itr])
                enc_tr[iva] = xt.iloc[iva].map(mp).astype(float).fillna(prior).values
            mp, prior = self._stats(xt, y_tr)
            X_tr[c + self.suffix] = enc_tr
            X_va[c + self.suffix] = xv.map(mp).astype(float).fillna(prior).values
            if not self.keep:
                X_tr = X_tr.drop(columns=c); X_va = X_va.drop(columns=c)
        return X_tr, X_va


class RareGrouper:
    """Replace categories seen < min_count times in the training fold with 'Rare'."""

    def __init__(self, cols, min_count=50):
        self.cols, self.min_count = cols, min_count

    def fit_transform(self, X_tr, y_tr, X_va):
        X_tr = X_tr.copy(); X_va = X_va.copy()
        for c in self.cols:
            xt = X_tr[c].astype(object).fillna('Missing'); xv = X_va[c].astype(object).fillna('Missing')
            vc = xt.value_counts(); keep = set(vc[vc >= self.min_count].index)
            X_tr[c] = xt.where(xt.isin(keep), 'Rare'); X_va[c] = xv.where(xv.isin(keep), 'Rare')
        return X_tr, X_va


def chain(*steps):
    def f(X_tr, y_tr, X_va):
        for s in steps:
            X_tr, X_va = s.fit_transform(X_tr, y_tr, X_va)
        return X_tr, X_va
    return f
