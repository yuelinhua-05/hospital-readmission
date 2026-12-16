"""CatBoost (native categoricals). Optuna on 3 inner grouped folds (seed 7) at a fast learning rate (0.08),
iterations by early stopping on a patient-grouped split of the training fold. Best config re-scored on the
fixed 5 folds at lr 0.04 (more trees)."""
from common import *
import optuna, warnings
from catboost import CatBoostClassifier
warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

X, y, g = load(); set_groups(g)
N_TRIALS = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 20
IF = inner_folds(X, y, g, 3, seed=7)


def fit_cb(Xtr, ytr, Xva, p, return_iter=False):
    p = dict(p)
    Xtr, Xva = prep_cat(Xtr, Xva, min_freq=0, as_category=False)
    cc = cat_cols(Xtr)
    a, b = inner_split(Xtr, ytr)
    kw = dict(iterations=4000, eval_metric='AUC', random_seed=42, thread_count=NJ, verbose=False,
              cat_features=cc, od_type='Iter')
    kw.update(p)
    m = CatBoostClassifier(**kw)
    m.fit(Xtr.iloc[a], ytr.iloc[a], eval_set=(Xtr.iloc[b], ytr.iloc[b]), early_stopping_rounds=200)
    pr = m.predict_proba(Xva)[:, 1]
    return (pr, m.get_best_iteration()) if return_iter else pr


def objective(trial):
    p = dict(
        learning_rate=0.08,
        depth=trial.suggest_int('depth', 3, 8),
        l2_leaf_reg=trial.suggest_float('l2_leaf_reg', 1, 50, log=True),
        random_strength=trial.suggest_float('random_strength', 0.1, 10, log=True),
        bagging_temperature=trial.suggest_float('bagging_temperature', 0, 2),
        rsm=trial.suggest_float('rsm', 0.3, 1.0),
        min_data_in_leaf=trial.suggest_int('min_data_in_leaf', 1, 200, log=True),
        one_hot_max_size=trial.suggest_categorical('one_hot_max_size', [2, 4, 10]),
        border_count=trial.suggest_categorical('border_count', [128, 254]),
        auto_class_weights=trial.suggest_categorical('auto_class_weights', ['None', 'SqrtBalanced', 'Balanced']),
    )
    if p['auto_class_weights'] == 'None': p.pop('auto_class_weights')
    p['grow_policy'] = 'Depthwise' if p['min_data_in_leaf'] > 1 else 'SymmetricTree'
    if p['grow_policy'] == 'SymmetricTree': p.pop('min_data_in_leaf')
    aucs, its = [], []
    for tr, va in IF:
        pr, it = fit_cb(X.iloc[tr], y.iloc[tr], X.iloc[va], p, True)
        aucs.append(roc_auc_score(y.iloc[va], pr)); its.append(it)
    trial.set_user_attr('iters', its)
    print(trial.number, round(np.mean(aucs), 4), trial.params, its, flush=True)
    return float(np.mean(aucs))


def to_params(bp, lr):
    p = dict(bp, learning_rate=lr)
    if p.get('auto_class_weights') == 'None': p.pop('auto_class_weights')
    p['grow_policy'] = 'Depthwise' if p['min_data_in_leaf'] > 1 else 'SymmetricTree'
    if p['grow_policy'] == 'SymmetricTree': p.pop('min_data_in_leaf')
    return p


if __name__ == '__main__':
    t0 = time.time()
    st = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42),
                             study_name='cb', storage=f'sqlite:///{OUT}/optuna.db', load_if_exists=True)
    # default CatBoost as trial 0 (SymmetricTree, depth 6, l2 3)
    st.enqueue_trial(dict(depth=6, l2_leaf_reg=3, random_strength=1, bagging_temperature=1, rsm=1.0,
                          min_data_in_leaf=1, one_hot_max_size=2, border_count=254, auto_class_weights='None'))
    st.optimize(objective, n_trials=N_TRIALS)
    print('tuning secs', round(time.time() - t0), 'best inner AUC', round(st.best_value, 4))
    bp = st.best_params; print(bp)
    json.dump(bp, open(f'{OUT}/cb_best.json', 'w'), indent=1)
    p = to_params(bp, 0.04)
    run('catboost_optuna', lambda a, b, c: fit_cb(a, b, c, p), X, y, g,
        f'Optuna {N_TRIALS} trials (lr .08) on 3 inner folds; final lr .04 ES; {json.dumps(bp)}')
    for w in ['None', 'SqrtBalanced', 'Balanced']:
        if w == bp['auto_class_weights']: continue
        q = to_params(dict(bp, auto_class_weights=w), 0.04)
        run(f'catboost_optuna_cw_{w}', lambda a, b, c: fit_cb(a, b, c, q), X, y, g, f'best params, auto_class_weights={w}')
