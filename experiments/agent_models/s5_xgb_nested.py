"""Nested CV check for XGBoost tuning: for each of the 5 fixed outer folds, run a fresh Optuna search
(N trials) on 3 grouped inner folds of the OUTER TRAINING rows only, then fit the winner and score the outer
validation fold. This gives an unbiased estimate of 'tuned XGBoost' to compare with the non-nested number."""
from common import *
import optuna, warnings
warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)
import s2_xgb_optuna as S

X, y, g = S.X, S.y, S.g
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
picked = []


def fp(Xtr, ytr, Xva):
    gtr = g.loc[Xtr.index]
    S.X, S.y = Xtr, ytr
    S.IF = inner_folds(Xtr, ytr, gtr, 3, seed=7)
    st = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
    st.optimize(S.objective, n_trials=N)
    picked.append(st.best_params); print('outer fold picked', round(st.best_value, 4), st.best_params, flush=True)
    return S.fit_xgb(Xtr, ytr, Xva, st.best_params)


run('xgb_optuna_nested', fp, X, y, g, f'NESTED: Optuna {N} trials per outer fold on inner folds of outer-train only')
json.dump(picked, open(f'{OUT}/xgb_nested_picks.json', 'w'), indent=1)
