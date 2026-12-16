"""Ensembles from OOF predictions. Fixed-weight blends (no learning) are honest as-is.
Learned weights / stacker use cross-fitting over the 5 outer folds: for fold k they are fitted on the OOF
rows of the other 4 folds and applied to fold k (slight optimism remains: those OOF predictions came from
base models whose training data included fold k's rows, but fold k's labels never touch the blend weights)."""
from common import *
from sklearn.linear_model import LogisticRegression
from scipy.special import logit
X60, y, g = load60()
F = folds(X60, y, g)
names = sys.argv[1:]  # oof basenames, e.g. integration__xgb60_tuned_rare0
P = {n: np.load(f'{S}/oof/{n}.npy') for n in names}
short = {n: n.split('__')[1] for n in names}
rk = lambda p: pd.Series(p).rank(pct=True).values

def rank_in_fold(p):
    out = np.zeros_like(p)
    for tr, va in F: out[va] = rk(p[va])
    return out

def save(name, oof, notes):
    res = dict(oof=oof); a, pr = perfold(oof, y, g)
    res.update(auc=float(a.mean()), auc_sd=float(a.std()), pr_auc=float(pr.mean()), pr_auc_sd=float(pr.std()),
               oof_auc=float(roc_auc_score(y, oof)), secs=0)
    log_result('integration', name, res, notes)
    d = paired(oof, y, g)
    line = (f"{name}: AUC {d['auc']:.4f}±{d['auc_sd']:.4f} PR {d['pr']:.4f} | dAUC {d['dauc']:+.4f}±{d['dauc_sd']:.4f} "
            f"dPR {d['dpr']:+.4f}±{d['dpr_sd']:.4f} won {d['won']}/5")
    print(line, flush=True)
    with open(f'{OUT}/summary.txt', 'a') as f: f.write(line + '  # ' + notes + '\n')
    return oof

def vs(oof, base):
    a, p = perfold(oof, y, g); b, q = perfold(base, y, g)
    return f"vs {base_name}: dAUC {np.mean(a-b):+.4f}±{np.std(a-b):.4f} dPR {np.mean(p-q):+.4f} won {(a>b).sum()}/5"

tag = '+'.join(short[n] for n in names)
base_name = short[names[0]]; base = P[names[0]]
M = np.vstack([P[n] for n in names])
R = np.vstack([rank_in_fold(P[n]) for n in names])
o = save(f'avg[{tag}]', M.mean(0), 'simple probability average, equal weights'); print('  ', vs(o, base))
o = save(f'rankavg[{tag}]', R.mean(0), 'within-fold rank average, equal weights'); print('  ', vs(o, base))
# cross-fitted stacker: LR on logit(p) of members
Z = logit(np.clip(M.T, 1e-6, 1 - 1e-6)); st = np.zeros(len(y)); W = []
for tr, va in F:
    m = LogisticRegression(C=1.0, max_iter=1000).fit(Z[tr], y.values[tr]); st[va] = m.predict_proba(Z[va])[:, 1]; W.append(m.coef_[0])
o = save(f'stackLR_xfit[{tag}]', st, 'cross-fitted logistic stacker on logit OOF preds'); print('  ', vs(o, base))
print('   stacker coefs per fold:', np.round(W, 3).tolist())
if len(names) == 2:
    # cross-fitted weight grid for a 2-model prob blend
    ws = np.linspace(0, 1, 21); bl = np.zeros(len(y)); chosen = []
    for tr, va in F:
        sc = [roc_auc_score(y.values[tr], w * M[0, tr] + (1 - w) * M[1, tr]) for w in ws]
        w = ws[int(np.argmax(sc))]; chosen.append(w); bl[va] = w * M[0, va] + (1 - w) * M[1, va]
    o = save(f'wblend_xfit[{tag}]', bl, f'cross-fitted weight for first model, chosen {chosen}'); print('  ', vs(o, base))
