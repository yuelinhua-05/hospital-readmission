from s6_refine import *
bp = json.load(open(f'{OUT}/xgb_best.json'))
run('xgb_optuna_refit_spw_full', xgb_refit(bp, spw_mode='full'), X, y, g, 'tuned params, spw=full, refit full fold')
run('xgb_optuna_refit_spw_none', xgb_refit(bp, spw_mode='none'), X, y, g, 'tuned params, spw=none, refit full fold')
proj = dict(colsample_bytree=0.8778, gamma=1.144, learning_rate=0.01693, max_depth=5, min_child_weight=3,
            reg_lambda=8.80, subsample=0.8497, min_freq=0.01)
run('xgb_projparams_refit_sqrt', xgb_refit(proj, spw_mode='sqrt'), X, y, g, 'PROJECT tuned params + ES-chosen n_trees + full-fold refit, spw=sqrt')
