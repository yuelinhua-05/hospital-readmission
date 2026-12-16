"""Honest estimate of the full recipe: nested Optuna (20 trials/outer fold, inner folds of outer-train only),
then the winner is refit on the whole outer-train fold with 1.15x early-stopping iterations."""
from common import *
import optuna, warnings
warnings.filterwarnings('ignore'); optuna.logging.set_verbosity(optuna.logging.WARNING)
import s2_xgb_optuna as S
from s6_refine import xgb_refit
X, y, g = S.X, S.y, S.g
def fp(Xtr, ytr, Xva):
    S.X, S.y = Xtr, ytr
    S.IF = inner_folds(Xtr, ytr, g.loc[Xtr.index], 3, seed=7)
    st = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
    st.optimize(S.objective, n_trials=20)
    print('picked', round(st.best_value, 4), st.best_params, flush=True)
    return xgb_refit(st.best_params)(Xtr, ytr, Xva)
run('xgb_optuna_nested_refit', fp, X, y, g, 'NESTED Optuna 20 trials/outer fold + full-fold refit (honest estimate of recipe)')
