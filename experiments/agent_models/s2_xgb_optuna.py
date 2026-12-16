"""Optuna tuning of XGBoost on 3 inner grouped folds (seed 7, NOT the reported folds), n_estimators by
early stopping on a patient-grouped 15% split carved from each training fold. Best config then scored once
on the fixed 5 folds (slightly optimistic because tuning saw the same rows, though with different folds)."""
from common import *
import optuna, warnings
from xgboost import XGBClassifier
warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

X, y, g = load(); set_groups(g)
SPW = (y == 0).sum() / (y == 1).sum()
N_TRIALS = int(sys.argv[1]) if len(sys.argv) > 1 else 60
IF = inner_folds(X, y, g, 3, seed=7)
# pre-compute categorical prep per inner fold (depends on min_freq; fixed 0.01 for speed except when tuned)


def fit_xgb(Xtr, ytr, Xva, p, return_iter=False):
    p = dict(p); mf = p.pop('min_freq', 0.01); w = p.pop('spw_mode', 'none')
    Xtr, Xva = prep_cat(Xtr, Xva, min_freq=mf)
    spw = {'none': 1.0, 'sqrt': np.sqrt(SPW), 'full': SPW}[w]
    a, b = inner_split(Xtr, ytr)
    m = XGBClassifier(n_estimators=5000, tree_method='hist', enable_categorical=True, n_jobs=NJ,
                      random_state=42, eval_metric='auc', early_stopping_rounds=150, scale_pos_weight=spw, **p)
    m.fit(Xtr.iloc[a], ytr.iloc[a], eval_set=[(Xtr.iloc[b], ytr.iloc[b])], verbose=False)
    pr = m.predict_proba(Xva)[:, 1]
    return (pr, m.best_iteration) if return_iter else pr


def objective(trial):
    p = dict(
        learning_rate=trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        max_depth=trial.suggest_int('max_depth', 2, 8),
        min_child_weight=trial.suggest_float('min_child_weight', 1, 200, log=True),
        gamma=trial.suggest_float('gamma', 0, 10),
        subsample=trial.suggest_float('subsample', 0.5, 1.0),
        colsample_bytree=trial.suggest_float('colsample_bytree', 0.3, 1.0),
        colsample_bynode=trial.suggest_float('colsample_bynode', 0.5, 1.0),
        reg_alpha=trial.suggest_float('reg_alpha', 1e-3, 20, log=True),
        reg_lambda=trial.suggest_float('reg_lambda', 1e-2, 100, log=True),
        max_cat_to_onehot=trial.suggest_int('max_cat_to_onehot', 1, 16),
        max_cat_threshold=trial.suggest_int('max_cat_threshold', 4, 64, log=True),
        min_freq=trial.suggest_categorical('min_freq', [0.0, 0.002, 0.01]),
        spw_mode=trial.suggest_categorical('spw_mode', ['none', 'sqrt', 'full']),
    )
    aucs, its = [], []
    for tr, va in IF:
        pr, it = fit_xgb(X.iloc[tr], y.iloc[tr], X.iloc[va], p, True)
        aucs.append(roc_auc_score(y.iloc[va], pr)); its.append(it)
    trial.set_user_attr('iters', its)
    return float(np.mean(aucs))


if __name__ == '__main__':
    t0 = time.time()
    st = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42),
                             study_name='xgb', storage=f'sqlite:///{OUT}/optuna.db', load_if_exists=True)
    st.enqueue_trial(dict(learning_rate=0.0169, max_depth=5, min_child_weight=3, gamma=1.14, subsample=0.85,
                          colsample_bytree=0.88, colsample_bynode=1.0, reg_alpha=0.001, reg_lambda=8.8,
                          max_cat_to_onehot=4, max_cat_threshold=64, min_freq=0.01, spw_mode='full'))
    st.optimize(objective, n_trials=N_TRIALS)
    print('tuning secs', round(time.time() - t0), 'best inner AUC', round(st.best_value, 4))
    print(st.best_params, st.best_trial.user_attrs)
    bp = st.best_params
    run('xgb_optuna', lambda a, b, c: fit_xgb(a, b, c, bp), X, y, g,
        f'Optuna {N_TRIALS} trials on 3 inner folds (seed7); ES inner; {json.dumps(bp)}')
    # class-weight ablation at the best params
    for w in ['none', 'sqrt', 'full']:
        if w == bp['spw_mode']: continue
        q = dict(bp, spw_mode=w)
        run(f'xgb_optuna_spw_{w}', lambda a, b, c: fit_xgb(a, b, c, q), X, y, g, f'best params, spw_mode={w}')
    # top-5 trials summary
    df = st.trials_dataframe().sort_values('value', ascending=False).head(8)
    print(df[['number', 'value'] + [c for c in df.columns if c.startswith('params_')]].to_string())
    json.dump(bp, open(f'{OUT}/xgb_best.json', 'w'), indent=1)
