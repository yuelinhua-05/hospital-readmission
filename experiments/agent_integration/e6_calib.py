"""Calibration / threshold / risk bands from OOF predictions (TRAINING data only).
Calibrators and thresholds are cross-fitted: fitted on 4 folds' OOF, applied to the 5th."""
from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, f1_score, precision_score, recall_score
from scipy.special import logit
X60, y, g = load60(); F = folds(X60, y, g); Y = y.values
names = sys.argv[1:]
def platt(ptr, ytr):
    m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(np.clip(ptr, 1e-6, 1-1e-6))[:, None], ytr)
    return lambda p: m.predict_proba(logit(np.clip(p, 1e-6, 1-1e-6))[:, None])[:, 1]
def iso(ptr, ytr):
    m = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(ptr, ytr); return m.predict
def f1max_thr(p, yy):
    ts = np.quantile(p, np.linspace(0.5, 0.99, 200))
    f = [f1_score(yy, p >= t) for t in ts]; return ts[int(np.argmax(f))]
def ece(p, yy, n=10):
    b = pd.qcut(p, n, labels=False, duplicates='drop'); d = pd.DataFrame(dict(p=p, y=yy, b=b)).groupby('b').mean()
    return float(np.average(np.abs(d.p - d.y), weights=pd.Series(b).value_counts().sort_index()))
for n in names:
    P = np.load(f'{S}/oof/{n}.npy')
    cal = {'raw': P.copy(), 'platt': np.zeros_like(P), 'isotonic': np.zeros_like(P)}
    for tr, va in F:
        cal['platt'][va] = platt(P[tr], Y[tr])(P[va]); cal['isotonic'][va] = iso(P[tr], Y[tr])(P[va])
    print(f'\n=== {n} ===  base rate {Y.mean():.4f}')
    for k, p in cal.items():
        print(f'  {k:9s} Brier {brier_score_loss(Y, p):.5f}  ECE(10 bins) {ece(p, Y):.4f}  mean pred {p.mean():.4f}  AUC {roc_auc_score(Y, p):.4f}')
    # F1-max threshold: chosen on 4 folds (on platt-calibrated scale), applied to 5th
    pc = cal['platt']; pred = np.zeros(len(Y), bool); ths = []
    for tr, va in F:
        t = f1max_thr(pc[tr], Y[tr]); ths.append(t); pred[va] = pc[va] >= t
    print(f'  F1-max threshold (platt scale) per fold {np.round(ths, 3).tolist()}; on all OOF: {f1max_thr(pc, Y):.3f}')
    print(f'  cross-fitted: F1 {f1_score(Y, pred):.4f} precision {precision_score(Y, pred):.4f} recall {recall_score(Y, pred):.4f} flagged {pred.mean():.3f}')
    for k in ['platt', 'isotonic']:
        p = cal[k]; band = np.where(p < 0.08, 'low <8%', np.where(p < 0.15, 'medium 8-15%', 'high >=15%'))
        t = pd.DataFrame(dict(b=band, y=Y)).groupby('b').agg(n=('y', 'size'), rate=('y', 'mean'), pos=('y', 'sum'))
        t['share_pts'] = t.n / len(Y); t['share_readmits'] = t.pos / Y.sum()
        print(f'  bands on {k}-calibrated probs:'); print(t[['share_pts', 'rate', 'share_readmits']].round(3).to_string())
    for k in ['raw']:
        p = cal[k]; band = np.where(p < 0.08, 'low', np.where(p < 0.15, 'med', 'high'))
        print('  (raw uncalibrated scores band shares:', pd.Series(band).value_counts(normalize=True).round(3).to_dict(), ')')
