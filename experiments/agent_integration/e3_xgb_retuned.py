from common import *
X60, y, g = load60()
bp = json.load(open(f'{OUT}/xgb60_tuned_full.json'))['params']
run('xgb60_retuned_full_OPTIMISTIC', lambda a, b, c: fit_xgb(a, b, g.loc[a.index].values, params=bp, min_freq=0.0).predict(c),
    X60, y, g, 'params re-tuned on ALL training rows (overlaps outer val folds -> optimistic)')
