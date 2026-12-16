"""Paired per-fold AUC differences vs the current project model (xgb_projtuned_spw), same 5 folds."""
from common import *
X, y, g = load(); F = folds(X, y, g)
rows = [json.loads(l) for l in open(f'{OUT}/my_results.jsonl')]
def fa(name):
    o = np.load(f'/private/tmp/claude-501/s/915195363699/scratchpad/oof/models__{name}.npy')
    return np.array([roc_auc_score(y.iloc[va], o[va]) for _, va in F])
ref = fa('xgb_projtuned_spw')
for r in sorted(rows, key=lambda r: -r['auc']):
    d = fa(r['name']) - ref
    print(f"{r['name']:34s} {r['auc']:.4f}  diff {d.mean():+.4f} sd {d.std():.4f}  folds>ref {int((d>0).sum())}/5")
