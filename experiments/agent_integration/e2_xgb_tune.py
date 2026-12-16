"""Optuna re-tune of XGBoost on 60 features. Objective = mean AUC over 3 patient-grouped inner folds
(seed 7) of the data passed in (a TRAINING fold for the nested run, or all training data for final params).
Usage: e2_xgb_tune.py nested <outer_fold_idx> | e2_xgb_tune.py full"""
from common import *
import optuna
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedGroupKFold
optuna.logging.set_verbosity(optuna.logging.WARNING)
NT = int(os.environ.get('NT', 32)); NJ = int(os.environ.get('NJ', 4))
MF = float(os.environ.get('MF', 0.002))
X60, y, g = load60()
r = (y == 0).sum() / (y == 1).sum()

def tune(X, yy, gg, tag):
    yy = yy.values; gg = gg.values
    inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=7).split(X, yy, gg))
    preps = []
    for tr, va in inner:
        Xc = base_clean(X.iloc[tr]); pr = CategoryPrep(MF).fit(Xc)
        preps.append((pr.transform(Xc), pr.transform(base_clean(X.iloc[va]))))
    def obj(t):
        p = dict(learning_rate=t.suggest_float('learning_rate', 0.01, 0.06, log=True),
                 max_depth=t.suggest_int('max_depth', 3, 8),
                 min_child_weight=t.suggest_float('min_child_weight', 1, 150, log=True),
                 gamma=t.suggest_float('gamma', 0, 10),
                 subsample=t.suggest_float('subsample', 0.5, 1.0),
                 colsample_bytree=t.suggest_float('colsample_bytree', 0.3, 1.0),
                 colsample_bynode=t.suggest_float('colsample_bynode', 0.5, 1.0),
                 reg_alpha=t.suggest_float('reg_alpha', 1e-3, 10, log=True),
                 reg_lambda=t.suggest_float('reg_lambda', 0.1, 50, log=True),
                 max_cat_to_onehot=t.suggest_int('max_cat_to_onehot', 1, 16),
                 max_cat_threshold=t.suggest_int('max_cat_threshold', 4, 64))
        aucs = []
        for (tr, va), (Xa, Xb) in zip(inner, preps):
            m = XGBClassifier(n_estimators=3000, early_stopping_rounds=100, tree_method='hist', enable_categorical=True,
                              n_jobs=NJ, eval_metric='auc', scale_pos_weight=np.sqrt(r), random_state=42, **p)
            m.fit(Xa, yy[tr], eval_set=[(Xb, yy[va])], verbose=False)
            aucs.append(m.best_score)
        return float(np.mean(aucs))
    st = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
    st.enqueue_trial(XGB_PARAMS)   # current tuned (48-feature) params as trial 0
    st.optimize(obj, n_trials=NT)
    print(tag, 'trial0', round(st.trials[0].value, 4), 'best', round(st.best_value, 4), st.best_params, flush=True)
    return st.best_params, st.best_value, st.trials[0].value

mode = sys.argv[1]
if mode == 'full':
    bp, bv, v0 = tune(X60, y, g, 'full')
    json.dump(dict(params=bp, inner_auc=bv, trial0_inner_auc=v0, min_freq=MF), open(f'{OUT}/xgb60_tuned_full.json', 'w'), indent=1)
else:
    k = int(sys.argv[2]); tr, va = folds(X60, y, g)[k]
    bp, bv, v0 = tune(X60.iloc[tr], y.iloc[tr], g.iloc[tr], f'outer{k}')
    json.dump(dict(params=bp, inner_auc=bv, trial0_inner_auc=v0), open(f'{OUT}/xgb60_nested_{k}.json', 'w'), indent=1)
