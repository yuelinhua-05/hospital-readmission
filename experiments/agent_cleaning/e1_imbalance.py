from common import *
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTENC, RandomOverSampler
from imblearn.ensemble import BalancedRandomForestClassifier, BalancedBaggingClassifier
X,y,g = load_train()

# XGB: no weight vs weights (baseline) vs sqrt weight
def sqrtw(Xtr,ytr,Xva): return Xtr,Xva
run('imb_xgb_sqrtweight', xgb_native_fp(weight=False, params=dict(scale_pos_weight=np.sqrt(7.78))), X,y,g, 'XGB spw=sqrt(7.8)')

# Undersampling/oversampling inside training fold only (hook resamples Xtr)
def make_resample_fp(kind, ratio=1.0, weight=False):
    def fp(Xtr, ytr, Xva):
        if kind == 'under':
            rs = RandomUnderSampler(sampling_strategy=ratio, random_state=42)
        else:
            rs = RandomOverSampler(sampling_strategy=ratio, random_state=42)
        idx, _ = rs.fit_resample(np.arange(len(ytr)).reshape(-1,1), ytr)
        idx = idx.ravel()
        return xgb_native_fp(weight=weight)(Xtr.iloc[idx], ytr.iloc[idx], Xva)
    return fp
run('imb_xgb_undersample_1to1', make_resample_fp('under',1.0), X,y,g, 'XGB random undersample train fold to 1:1, no weight')
run('imb_xgb_undersample_1to3', make_resample_fp('under',1/3), X,y,g, 'XGB undersample to 1:3, no weight')
run('imb_xgb_oversample', make_resample_fp('over',1.0), X,y,g, 'XGB random oversample 1:1, no weight')

# Bagged undersampling: 5 XGBs each on a different balanced undersample (EasyEnsemble style)
def bag_under(Xtr,ytr,Xva):
    ps=[]
    for s in range(5):
        idx,_ = RandomUnderSampler(random_state=s).fit_resample(np.arange(len(ytr)).reshape(-1,1), ytr)
        ps.append(xgb_native_fp(weight=False)(Xtr.iloc[idx.ravel()], ytr.iloc[idx.ravel()], Xva))
    return np.mean(ps,0)
run('imb_xgb_bagged_undersample5', bag_under, X,y,g, '5x XGB on balanced undersamples averaged')

# SMOTE-NC on training fold (on cleaned/encoded features), then XGB
def smote_fp(Xtr,ytr,Xva):
    cc = CatCleaner().fit(Xtr.drop(columns=['diabetesMed']))
    A = cc.transform(Xtr.drop(columns=['diabetesMed'])); B = cc.transform(Xva.drop(columns=['diabetesMed']))
    A['age']=age_num(A['age']); B['age']=age_num(B['age'])
    cats=[c for c in CATEGORICAL_COLS]
    oe = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1).fit(A[cats].astype(str))
    A[cats]=oe.transform(A[cats].astype(str)); B[cats]=oe.transform(B[cats].astype(str))
    sm = SMOTENC(categorical_features=[A.columns.get_loc(c) for c in cats], sampling_strategy=0.5, random_state=42, k_neighbors=5)
    As, ys = sm.fit_resample(A, ytr)
    for c in cats:
        As[c]=pd.Categorical(As[c].astype(int), categories=range(len(oe.categories_[cats.index(c)])))
        B[c]=pd.Categorical(B[c].astype(int), categories=range(len(oe.categories_[cats.index(c)])))
    m = XGBClassifier(**XGB_PARAMS, enable_categorical=True); m.fit(As, ys)
    return m.predict_proba(B)[:,1]
run('imb_xgb_smotenc_0.5', smote_fp, X,y,g, 'SMOTE-NC minority to 50% of majority, train fold only, no weight')

# Balanced RF / BalancedBagging on one-hot (ordinal) features
def brf_fp(Xtr,ytr,Xva):
    cc = CatCleaner().fit(Xtr); A=cc.transform(Xtr); B=cc.transform(Xva)
    A['age']=age_num(A['age']); B['age']=age_num(B['age'])
    cats=CATEGORICAL_COLS+['diabetesMed']
    oe = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1).fit(A[cats].astype(str))
    A[cats]=oe.transform(A[cats].astype(str)); B[cats]=oe.transform(B[cats].astype(str))
    m = BalancedRandomForestClassifier(n_estimators=500, min_samples_leaf=5, max_features='sqrt',
          sampling_strategy='all', replacement=True, bootstrap=False, n_jobs=4, random_state=42)
    m.fit(A,ytr); return m.predict_proba(B)[:,1]
run('imb_balanced_rf', brf_fp, X,y,g, 'imblearn BalancedRandomForest 500 trees, ordinal cats')

# LR variants
run('imb_lr_noweight', lr_fp(weight=False), X,y,g, 'LR no class weight')
def lr_under(Xtr,ytr,Xva):
    idx,_ = RandomUnderSampler(random_state=42).fit_resample(np.arange(len(ytr)).reshape(-1,1), ytr)
    return lr_fp(weight=False)(Xtr.iloc[idx.ravel()], ytr.iloc[idx.ravel()], Xva)
run('imb_lr_undersample', lr_under, X,y,g, 'LR undersample 1:1')
