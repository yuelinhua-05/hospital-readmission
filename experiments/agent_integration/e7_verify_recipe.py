"""Smoke test: final_recipe.fit_final on outer fold 0 must reproduce the CV numbers (TRAINING data only)."""
from common import *
X60, y, g = load60(); tr, va = folds(X60, y, g)[0]
m = fit_final(X60.iloc[tr], y.iloc[tr], g.iloc[tr].values)
p = m.predict(X60.iloc[va]); print('fold0 final xgb AUC', round(roc_auc_score(y.iloc[va], p), 4), 'trees', m.n_trees)
fp = load_final_params(); fp['final'] = 'ensemble'
e = fit_final(X60.iloc[tr], y.iloc[tr], g.iloc[tr].values, params=fp)
pe = e.predict(X60.iloc[va]); print('fold0 ensemble AUC', round(roc_auc_score(y.iloc[va], pe), 4))
