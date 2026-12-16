import sys, json, os, warnings
warnings.filterwarnings('ignore')
S = '/private/tmp/claude-501/s/915195363699/scratchpad'
sys.path.insert(0, S); sys.path.insert(0, f'{S}/agent_integration')
import numpy as np, pandas as pd
from harness import load_train, raw_train, folds, evaluate, log_result
from sklearn.metrics import roc_auc_score, average_precision_score
from final_recipe import *

OUT = f'{S}/agent_integration'
REF = np.load(f'{S}/oof/models__xgb_projtuned_spw.npy')


def load60():
    X, y, g = load_train()
    X60 = add_history_features(raw_train(), X)
    return X60, y.astype(int), g


def perfold(oof, y, g):
    X = pd.DataFrame(index=y.index)
    a, p = [], []
    for tr, va in folds(X, y, g):
        a.append(roc_auc_score(y.iloc[va], oof[va])); p.append(average_precision_score(y.iloc[va], oof[va]))
    return np.array(a), np.array(p)


def paired(oof, y, g, ref=REF):
    a, p = perfold(oof, y, g); ra, rp = perfold(ref, y, g)
    da, dp = a - ra, p - rp
    return dict(auc=a.mean(), auc_sd=a.std(), pr=p.mean(), dauc=da.mean(), dauc_sd=da.std(), dpr=dp.mean(),
                dpr_sd=dp.std(), won=int((da > 0).sum()))


def run(name, fp, X, y, g, notes=''):
    res = evaluate(fp, X, y, g)
    log_result('integration', name, res, notes)
    d = paired(res['oof'], y, g)
    line = (f"{name}: AUC {d['auc']:.4f}±{d['auc_sd']:.4f} PR {d['pr']:.4f} | dAUC {d['dauc']:+.4f}±{d['dauc_sd']:.4f} "
            f"dPR {d['dpr']:+.4f}±{d['dpr_sd']:.4f} won {d['won']}/5")
    print(line, flush=True)
    with open(f'{OUT}/summary.txt', 'a') as f: f.write(line + '  # ' + notes + '\n')
    return res
