from common import *
from sklearn.metrics import roc_auc_score, average_precision_score
X,y,g = load_train(); raw = raw_train()
raw = raw.loc[X.index]
# first encounter per patient (by encounter_id order) within the training set
first = raw.groupby('patient_nbr')['encounter_id'].transform('min') == raw['encounter_id']
# unusual admission / discharge codes
adm_type = raw['admission_type_id'].astype(int); adm_src = raw['admission_source_id'].astype(int); dis = raw['discharge_disposition_id'].astype(int)
newborn = adm_type.eq(4) | adm_src.isin([11,12,13,14,23,24])   # newborn / neonatal sources
transfer_hosp = dis.isin([2,  # discharged to another short-term hospital
                          9,  # admitted as inpatient to this hospital
                          10, 27, 28, 29, 30])  # transfers to other facility types
unmapped = adm_type.isin([5,6,8]) & adm_src.isin([9,15,17,20,21]) # both admission fields unknown
print('rows', len(X), 'first-enc', first.sum(), 'newborn', newborn.sum(), 'transfer-to-hospital', transfer_hosp.sum(), 'unmapped admin', unmapped.sum())
for name,m in [('first',first),('newborn',newborn),('transfer',transfer_hosp),('unmapped',unmapped)]:
    print(name, 'target rate in group', round(y[m].mean(),4), 'outside', round(y[~m].mean(),4))

fp_ref = xgb_native_fp()
def score(oof, mask):
    a=[];p=[]
    for tr,va in folds(X,y,g):
        v=va[mask.values[va]]
        a.append(roc_auc_score(y.iloc[v], oof[v])); p.append(average_precision_score(y.iloc[v], oof[v]))
    return np.mean(a), np.std(a), np.mean(p)

def oof_with_train_mask(tmask):
    oof=np.zeros(len(y))
    for tr,va in folds(X,y,g):
        t = tr[tmask.values[tr]]
        oof[va]=fp_ref(X.iloc[t], y.iloc[t], X.iloc[va])
    return oof
allmask = pd.Series(True,index=X.index)
oof_all = oof_with_train_mask(allmask)
rows=[]
for name, tmask, emasks in [
    ('train=all', allmask, None),
    ('train=first-encounter only', first, None),
    ('train=excl transfers-to-hospital', ~transfer_hosp, None),
    ('train=excl newborn/neonatal', ~newborn, None),
]:
    oof = oof_all if name=='train=all' else oof_with_train_mask(tmask)
    for ename, em in [('eval all rows', allmask), ('eval first-encounter rows', first), ('eval non-transfer rows', ~transfer_hosp)]:
        r = score(oof, em); rows.append((name, ename)+tuple(round(v,4) for v in r))
        print(rows[-1], flush=True)
pd.DataFrame(rows, columns=['train','eval','auc','auc_sd','pr_auc']).to_csv('e7_rows.csv', index=False)
