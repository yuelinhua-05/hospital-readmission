from common import *
from sklearn.preprocessing import TargetEncoder
X,y,g = load_train()
CATS = CATEGORICAL_COLS

def prep_base(Xtr, Xva, rare=0.01):
    Xtr = Xtr.drop(columns=['diabetesMed']); Xva = Xva.drop(columns=['diabetesMed'])
    cc = CatCleaner(rare=rare).fit(Xtr); A=cc.transform(Xtr); B=cc.transform(Xva)
    A['age']=age_num(A['age']); B['age']=age_num(B['age'])
    return A, B

def enc_fp(kind, rare=0.01, weight=True):
    def fp(Xtr,ytr,Xva):
        A,B = prep_base(Xtr,Xva,rare)
        if kind=='onehot':
            oh = OneHotEncoder(handle_unknown='ignore', sparse_output=False).fit(A[CATS])
            A = pd.concat([A.drop(columns=CATS).reset_index(drop=True), pd.DataFrame(oh.transform(A[CATS]))],axis=1)
            B = pd.concat([B.drop(columns=CATS).reset_index(drop=True), pd.DataFrame(oh.transform(B[CATS]))],axis=1)
            A.columns=B.columns=[str(c) for c in A.columns]
        elif kind=='ordinal':
            oe = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=np.nan).fit(A[CATS])
            A[CATS]=oe.transform(A[CATS]); B[CATS]=oe.transform(B[CATS])
        elif kind=='count':
            for c in CATS:
                vc = A[c].value_counts(); A[c]=A[c].map(vc).astype(float); B[c]=B[c].map(vc).astype(float)
        elif kind in ('target','target+native'):
            # sklearn TargetEncoder uses internal cross-fitting on the training fold (no in-sample leakage)
            te = TargetEncoder(target_type='binary', cv=5, shuffle=True, random_state=42)
            hi = ['medical_specialty','payer_code','discharge_disposition_id','admission_source_id','admission_type_id','diag_1_group','dm_complication'] if kind=='target+native' else CATS
            Ate = te.fit_transform(A[hi], ytr); Bte = te.transform(B[hi])
            if kind=='target':
                A[hi]=Ate; B[hi]=Bte
            else:
                for i,c in enumerate(hi): A[c+'_te']=Ate[:,i]; B[c+'_te']=Bte[:,i]
                A,B = to_category(A,B,CATS)
        m = XGBClassifier(**XGB_PARAMS, enable_categorical=(kind=='target+native'),
                          scale_pos_weight=pos_weight(ytr) if weight else 1.0)
        m.fit(A,ytr); return m.predict_proba(B)[:,1]
    return fp
for k in ['onehot','ordinal','count','target','target+native']:
    run(f'enc_xgb_{k}', enc_fp(k), X,y,g, f'XGB categorical encoding = {k}')
# also native categoricals with smaller max_cat_to_onehot / partition-based tuning
run('enc_xgb_native_maxcat_onehot8', xgb_native_fp(params=dict(max_cat_to_onehot=8)), X,y,g, 'native, one-hot split for cats with <8 levels')
run('enc_xgb_native_maxcatthresh16', xgb_native_fp(params=dict(max_cat_threshold=16)), X,y,g, 'native, max_cat_threshold=16 (regularise partition splits)')
