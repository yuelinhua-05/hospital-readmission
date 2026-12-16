"""Refinements of the tuned models: (a) refit on the FULL training fold with n_estimators = 1.15 x the
early-stopping iteration found on the inner split (no rows wasted), (b) average 5 seeds."""
from common import *
import warnings
warnings.filterwarnings('ignore')
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

X, y, g = load(); set_groups(g)
SPW = (y == 0).sum() / (y == 1).sum()
which = sys.argv[1:] or ['xgb']
if __name__ != '__main__': which = []


def xgb_refit(p, seeds=(42,), spw_mode=None):
    p = dict(p); mf = p.pop('min_freq', 0.01); w = spw_mode or p.pop('spw_mode', 'none'); p.pop('spw_mode', None)
    spw = {'none': 1.0, 'sqrt': np.sqrt(SPW), 'full': SPW}[w]

    def fp(Xtr, ytr, Xva):
        Xtr, Xva = prep_cat(Xtr, Xva, min_freq=mf)
        a, b = inner_split(Xtr, ytr)
        kw = dict(tree_method='hist', enable_categorical=True, n_jobs=NJ, eval_metric='auc', scale_pos_weight=spw, **p)
        m = XGBClassifier(n_estimators=5000, early_stopping_rounds=150, random_state=42, **kw)
        m.fit(Xtr.iloc[a], ytr.iloc[a], eval_set=[(Xtr.iloc[b], ytr.iloc[b])], verbose=False)
        n = int((m.best_iteration + 1) * 1.15)
        ps = [XGBClassifier(n_estimators=n, random_state=s, **kw).fit(Xtr, ytr).predict_proba(Xva)[:, 1] for s in seeds]
        return np.mean(ps, 0)
    return fp


if 'xgb' in which:
    bp = json.load(open(f'{OUT}/xgb_best.json'))
    run('xgb_optuna_sqrt_refit', xgb_refit(bp, spw_mode='sqrt'), X, y, g, 'tuned params, spw=sqrt, refit on full fold with 1.15x ES iters')
    run('xgb_optuna_sqrt_refit_5seed', xgb_refit(bp, seeds=(42, 1, 2, 3, 4), spw_mode='sqrt'), X, y, g, 'same, averaged over 5 seeds')

if 'cb' in which:
    import s3_cb_optuna as C
    bp = json.load(open(f'{OUT}/cb_best.json'))
    w = sys.argv[sys.argv.index('cb') + 1] if len(sys.argv) > sys.argv.index('cb') + 1 else bp['auto_class_weights']
    p = C.to_params(dict(bp, auto_class_weights=w), 0.04)

    def fp(Xtr, ytr, Xva, seeds=(42,)):
        Xtr, Xva = prep_cat(Xtr, Xva, min_freq=0, as_category=False)
        cc = cat_cols(Xtr); a, b = inner_split(Xtr, ytr)
        kw = dict(eval_metric='AUC', thread_count=NJ, verbose=False, cat_features=cc, **p)
        m = CatBoostClassifier(iterations=4000, random_seed=42, **kw)
        m.fit(Xtr.iloc[a], ytr.iloc[a], eval_set=(Xtr.iloc[b], ytr.iloc[b]), early_stopping_rounds=200)
        n = int((m.get_best_iteration() + 1) * 1.15)
        return np.mean([CatBoostClassifier(iterations=n, random_seed=s, **kw).fit(Xtr, ytr).predict_proba(Xva)[:, 1]
                        for s in seeds], 0)
    run(f'catboost_optuna_{w}_refit', fp, X, y, g, f'tuned CatBoost, class weights={w}, lr .04, refit full fold 1.15x ES iters')
