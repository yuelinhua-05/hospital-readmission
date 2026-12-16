"""Paired per-fold deltas vs the reference run, from saved OOF predictions."""
import sys; sys.path.insert(0,'/private/tmp/claude-501/s/915195363699/scratchpad')
import numpy as np, pandas as pd, json
from harness import load_train, folds
from sklearn.metrics import roc_auc_score, average_precision_score
X,y,g = load_train(); F = folds(X,y,g)
rows=[json.loads(l) for l in open('/private/tmp/claude-501/s/915195363699/scratchpad/results.jsonl') if '"cleaning"' in l]
def per_fold(f):
    o=np.load('/private/tmp/claude-501/s/915195363699/scratchpad/'+f)
    return np.array([roc_auc_score(y.iloc[v],o[v]) for _,v in F]), np.array([average_precision_score(y.iloc[v],o[v]) for _,v in F])
ref={'xgb':'baseline_xgb_ref','lr':'baseline_lr_ref','tuned':'tuned_xgb_ref'}
byname={r['name']:r for r in rows}
pf={n:per_fold(r['oof_file']) for n,r in byname.items()}
out=[]
for n,r in byname.items():
    base = ref['tuned'] if 'tuned' in n else (ref['lr'] if '_lr' in n or n.startswith('baseline_lr') else ref['xgb'])
    if base not in pf: continue
    da = pf[n][0]-pf[base][0]; dp = pf[n][1]-pf[base][1]
    out.append(dict(name=n, auc=r['auc'], auc_sd=r['auc_sd'], pr_auc=r['pr_auc'], ref=base,
                    d_auc=da.mean(), d_auc_sd=da.std(), folds_better=int((da>0).sum()), d_pr=dp.mean(), notes=r['notes']))
d=pd.DataFrame(out).round(4); pd.set_option('display.width',250); pd.set_option('display.max_colwidth',60)
print(d.to_string(index=False)); d.to_csv('paired_deltas.csv', index=False)
