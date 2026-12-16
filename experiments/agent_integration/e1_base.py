from common import *
X60, y, g = load60()
X48 = X60.drop(columns=HISTORY_FEATURES)
G = g
def xgbfp(**kw):
    return lambda a, b, c: fit_xgb(a, b, G.loc[a.index].values, **kw).predict(c)
def cbfp(**kw):
    return lambda a, b, c: fit_cb(a, b, G.loc[a.index].values, **kw).predict(c)
def lrfp(**kw):
    return lambda a, b, c: fit_lr(a, b, **kw).predict(c)
which = sys.argv[1]
if which == 'xgb':
    run('xgb48_tuned_rare0', xgbfp(min_freq=0.0), X48, y, g, '48 feats, models tuned params, sqrt spw, refit, rare 0')
    run('xgb48_tuned_rare002', xgbfp(min_freq=0.002), X48, y, g, '48 feats, tuned, rare 0.2%')
    run('xgb60_tuned_rare0', xgbfp(min_freq=0.0), X60, y, g, '60 feats, tuned, rare 0')
    run('xgb60_tuned_rare002', xgbfp(min_freq=0.002), X60, y, g, '60 feats, tuned, rare 0.2%')
if which == 'cb':
    run('cb48_default', cbfp(), X48, y, g, '48 feats CatBoost defaults lr .04 refit')
    run('cb60_default', cbfp(), X60, y, g, '60 feats CatBoost defaults lr .04 refit')
    run('cb60_depth8', cbfp(params=dict(CB_PARAMS, depth=8)), X60, y, g, '60 feats CatBoost depth 8')
if which == 'lr':
    for C in [0.03, 0.1, 0.3]:
        run(f'lr60_C{C}', lrfp(C=C), X60, y, g, f'60 feats LR raw+log, C={C}, no weight')
    run('lr48_C0.1', lrfp(C=0.1), X48, y, g, '48 feats LR raw+log C=0.1')
