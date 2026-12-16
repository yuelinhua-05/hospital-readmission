from common import *
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
import sys

X, y, g = load(); set_groups(g)
SPW = (y == 0).sum() / (y == 1).sum()
which = sys.argv[1:] or ['xgb', 'cb', 'hgb']


def xgb_fp(params, spw=None, es=False):
    def fp(Xtr, ytr, Xva):
        Xtr, Xva = prep_cat(Xtr, Xva)
        kw = dict(tree_method='hist', enable_categorical=True, n_jobs=NJ, random_state=42, eval_metric='auc')
        kw.update(params)
        if spw: kw['scale_pos_weight'] = spw
        if es:
            a, b = inner_split(Xtr, ytr)
            m = XGBClassifier(early_stopping_rounds=100, **kw)
            m.fit(Xtr.iloc[a], ytr.iloc[a], eval_set=[(Xtr.iloc[b], ytr.iloc[b])], verbose=False)
        else:
            m = XGBClassifier(**kw); m.fit(Xtr, ytr)
        return m.predict_proba(Xva)[:, 1]
    return fp


if 'xgb' in which:
    d = dict(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8)
    run('xgb_default_spw', xgb_fp(d, SPW), X, y, g, 'project default params, scale_pos_weight')
    run('xgb_default_nospw', xgb_fp(d), X, y, g, 'project default params, no weight')
    t = dict(colsample_bytree=0.8778, gamma=1.144, learning_rate=0.01693, max_depth=5, min_child_weight=3,
             n_estimators=285, reg_lambda=8.80, subsample=0.8497)
    run('xgb_projtuned_spw', xgb_fp(t, SPW), X, y, g, 'project tuned params (02 notebook), spw')
    run('xgb_projtuned_nospw', xgb_fp(t), X, y, g, 'project tuned params, no weight')

if 'cb' in which:
    def cb_fp(params, es=True):
        def fp(Xtr, ytr, Xva):
            Xtr, Xva = prep_cat(Xtr, Xva, min_freq=0, as_category=False)
            cc = cat_cols(Xtr)
            kw = dict(iterations=3000, learning_rate=0.05, depth=6, eval_metric='AUC', random_seed=42,
                      thread_count=NJ, verbose=False, cat_features=cc)
            kw.update(params)
            m = CatBoostClassifier(**kw)
            a, b = inner_split(Xtr, ytr)
            m.fit(Xtr.iloc[a], ytr.iloc[a], eval_set=(Xtr.iloc[b], ytr.iloc[b]), early_stopping_rounds=200)
            print('  cb best iter', m.get_best_iteration(), flush=True)
            return m.predict_proba(Xva)[:, 1]
        return fp
    run('catboost_default_es', cb_fp({}), X, y, g, 'depth6 lr0.05 ES on inner 15% group split; no class weights')

if 'hgb' in which:
    def hgb_fp(params):
        def fp(Xtr, ytr, Xva):
            Xtr, Xva = prep_cat(Xtr, Xva)
            kw = dict(categorical_features='from_dtype', max_iter=1000, learning_rate=0.05,
                      early_stopping=True, validation_fraction=0.15, n_iter_no_change=50,
                      scoring='roc_auc', random_state=42)
            kw.update(params)
            m = HistGradientBoostingClassifier(**kw); m.fit(Xtr, ytr)
            return m.predict_proba(Xva)[:, 1]
        return fp
    run('hgb_default_es', hgb_fp({}), X, y, g, 'HGB native cats, internal ES (row-level 15%)')
    run('hgb_l2_leaf', hgb_fp(dict(max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=1.0,
                                   learning_rate=0.03)), X, y, g, 'HGB more regularized')
