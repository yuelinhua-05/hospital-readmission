"""Nested estimate: outer fold k uses params tuned ONLY on outer-training fold k (xgb60_nested_k.json)."""
from common import *
X60, y, g = load60()
F = folds(X60, y, g); oof = np.zeros(len(y)); A, Pr = [], []
for k, (tr, va) in enumerate(F):
    bp = json.load(open(f'{OUT}/xgb60_nested_{k}.json'))['params']
    m = fit_xgb(X60.iloc[tr], y.iloc[tr], g.iloc[tr].values, params=bp, spw_mode='sqrt', min_freq=0.0)
    oof[va] = m.predict(X60.iloc[va]); A.append(roc_auc_score(y.iloc[va], oof[va])); Pr.append(average_precision_score(y.iloc[va], oof[va]))
    print(k, round(A[-1], 4), m.n_trees, flush=True)
res = dict(oof=oof, auc=float(np.mean(A)), auc_sd=float(np.std(A)), pr_auc=float(np.mean(Pr)), pr_auc_sd=float(np.std(Pr)),
           oof_auc=float(roc_auc_score(y, oof)), secs=0)
log_result('integration', 'xgb60_nested_retune', res, 'nested: Optuna 32 trials per outer training fold')
d = paired(oof, y, g)
line = (f"xgb60_nested_retune: AUC {d['auc']:.4f}±{d['auc_sd']:.4f} PR {d['pr']:.4f} | dAUC {d['dauc']:+.4f}±{d['dauc_sd']:.4f} "
        f"dPR {d['dpr']:+.4f}±{d['dpr_sd']:.4f} won {d['won']}/5")
print(line); open(f'{OUT}/summary.txt', 'a').write(line + '  # nested retune (honest)\n')
