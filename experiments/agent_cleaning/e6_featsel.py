from common import *
X,y,g = load_train()
# In-fold feature selection: fit ref XGB on an inner part of the training fold, rank by gain, keep top-k; then refit.
def sel_fp(k=None, method='gain', corr=None):
    def extra(Xtr, ytr, Xva):
        cols = list(Xtr.columns)
        if corr is not None:
            num = Xtr.select_dtypes('number')
            cm = num.corr(method='spearman').abs()
            drop=set()
            for i,a in enumerate(cm.columns):
                for b in cm.columns[i+1:]:
                    if a not in drop and b not in drop and cm.loc[a,b] > corr: drop.add(b)
            cols=[c for c in cols if c not in drop]
        if k is not None:
            m = XGBClassifier(**XGB_PARAMS, enable_categorical=True, scale_pos_weight=pos_weight(ytr))
            m.fit(Xtr[cols], ytr)
            imp = pd.Series(m.get_booster().get_score(importance_type=method)).reindex(cols).fillna(0)
            cols = list(imp.sort_values(ascending=False).index[:k])
        return Xtr[cols], Xva[cols]
    return xgb_native_fp(extra=extra)
for k in [15, 25, 35]:
    run(f'fs_xgb_top{k}_gain', sel_fp(k), X,y,g, f'XGB keep top {k} by in-fold gain')
run('fs_xgb_corr0.9', sel_fp(corr=0.9), X,y,g, 'XGB drop numeric cols with |spearman|>0.9 (in-fold)')
run('fs_xgb_corr0.8', sel_fp(corr=0.8), X,y,g, 'XGB drop numeric cols with |spearman|>0.8 (in-fold)')
# drop the low-value medication columns (fixed rule, informational)
MEDS = ['repaglinide','nateglinide','glimepiride','glipizide','glyburide','pioglitazone','rosiglitazone','acarbose','glyburide-metformin','metformin']
run('fs_xgb_drop_indiv_meds', xgb_native_fp(drop=tuple(['diabetesMed']+MEDS)), X,y,g, 'XGB drop 10 individual non-insulin med columns (summary counts kept)')
run('fs_lr_drop_indiv_meds', lr_fp(lambda: lr_preprocess(cats=[c for c in CATEGORICAL_COLS if c not in MEDS])), X,y,g, 'LR drop 10 individual med columns')
# L1 LR as an embedded selector
from sklearn.linear_model import LogisticRegression
def l1_fp(C):
    def fp(Xtr,ytr,Xva):
        cats=CATEGORICAL_COLS
        m = Pipeline([('pre', lr_preprocess()), ('lr', LogisticRegression(penalty='l1', solver='liblinear', C=C, class_weight='balanced', random_state=42, max_iter=2000))])
        m.fit(Xtr.astype({c:object for c in cats}), ytr)
        fp.nz = int((m.named_steps['lr'].coef_!=0).sum())
        return m.predict_proba(Xva.astype({c:object for c in cats}))[:,1]
    return fp
for C in [0.01, 0.03]:
    f=l1_fp(C); r=run(f'fs_lr_l1_C{C}', f, X,y,g, f'LR L1 C={C}'); print('nonzero coefs (last fold):', f.nz)
