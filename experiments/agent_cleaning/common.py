"""Shared building blocks for the cleaning experiments. Everything learned is fitted inside fit_predict."""
import sys
sys.path.insert(0, '/private/tmp/claude-501/s/915195363699/scratchpad')
import numpy as np, pandas as pd
from harness import load_train, raw_train, folds, evaluate, log_result
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

SKEWED_COLS = ['number_outpatient', 'number_emergency', 'number_inpatient',
               'total_prior_visits', 'labs_per_day', 'meds_per_day']
NUMERIC_COLS = ['time_in_hospital', 'num_lab_procedures', 'num_procedures', 'num_medications',
                'number_diagnoses', 'charlson', 'lace', 'n_diabetes_meds', 'n_dose_changes',
                'age_70plus', 'age_80plus', 'diabetes_primary', 'has_heart_failure',
                'has_ckd', 'has_copd', 'on_insulin', 'insulin_up']
AGE_ORDER = ['[0-10)', '[10-20)', '[20-30)', '[30-40)', '[40-50)',
             '[50-60)', '[60-70)', '[70-80)', '[80-90)', '[90-100)']
CATEGORICAL_COLS = ['race', 'gender', 'change', 'A1Cresult', 'max_glu_serum',
                    'diag_1_group', 'dm_complication', 'admission_type_id',
                    'discharge_disposition_id', 'admission_source_id',
                    'medical_specialty', 'payer_code',
                    'metformin', 'repaglinide', 'nateglinide', 'glimepiride', 'glipizide',
                    'glyburide', 'pioglitazone', 'rosiglitazone', 'acarbose', 'insulin',
                    'glyburide-metformin']
LR_EXTRA_DROP = ['total_prior_visits', 'on_insulin', 'insulin_up']
LR_NUM = [c for c in NUMERIC_COLS if c not in LR_EXTRA_DROP]
LR_SKEW = [c for c in SKEWED_COLS if c not in LR_EXTRA_DROP]
XGB_NUM = SKEWED_COLS + NUMERIC_COLS

XGB_PARAMS = dict(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8,
                  colsample_bytree=0.8, tree_method='hist', eval_metric='auc',
                  n_jobs=4, random_state=42)


def pos_weight(y):
    return float((y == 0).sum() / (y == 1).sum())


def age_num(s):
    return s.map({a: i for i, a in enumerate(AGE_ORDER)}).astype(float)


# ---------- category clean-up fitted on the training fold ----------
class CatCleaner:
    """missing: 'unknown' (fill 'Unknown'), 'nan' (leave missing), 'unknown+flag' (adds is-missing flags)
    rare: share threshold below which a category becomes 'Rare' (0 = keep all)."""
    def __init__(self, cols=CATEGORICAL_COLS, missing='unknown', rare=0.01):
        self.cols, self.missing, self.rare = cols, missing, rare

    def fit(self, X):
        self.keep_ = {}
        for c in self.cols:
            s = self._fill(X[c])
            vc = s.value_counts(normalize=True)
            self.keep_[c] = set(vc.index[vc >= self.rare]) if self.rare > 0 else set(vc.index)
        return self

    def _fill(self, s):
        s = s.astype(object)
        return s.fillna('Unknown') if self.missing.startswith('unknown') else s

    def transform(self, X):
        X = X.copy()
        for c in self.cols:
            s = self._fill(X[c])
            mask = s.notna() & ~s.isin(self.keep_[c])
            s = s.where(~mask, 'Rare')
            X[c] = s
        if self.missing == 'unknown+flag':
            for c in ['race', 'medical_specialty', 'payer_code']:
                X[c + '_missing'] = (X[c] == 'Unknown').astype(int)
        return X


def to_category(Xtr, Xva, cols):
    """Make pandas categoricals with categories from the training fold only (unseen -> NaN)."""
    Xtr, Xva = Xtr.copy(), Xva.copy()
    for c in cols:
        cats = sorted(Xtr[c].dropna().unique().tolist(), key=str)
        Xtr[c] = pd.Categorical(Xtr[c], categories=cats)
        Xva[c] = pd.Categorical(Xva[c], categories=cats)
    return Xtr, Xva


def xgb_native_fp(missing='unknown', rare=0.01, weight=True, drop=('diabetesMed',), params=None,
                  extra=None):
    """Reference XGBoost with native categoricals. extra: optional fn(Xtr,ytr,Xva)->(Xtr,Xva) hook."""
    p = dict(XGB_PARAMS, **(params or {}))

    def fp(Xtr, ytr, Xva):
        Xtr = Xtr.drop(columns=list(drop), errors='ignore'); Xva = Xva.drop(columns=list(drop), errors='ignore')
        cc = CatCleaner([c for c in CATEGORICAL_COLS if c in Xtr], missing, rare).fit(Xtr)
        Xtr, Xva = cc.transform(Xtr), cc.transform(Xva)
        Xtr['age'] = age_num(Xtr['age']); Xva['age'] = age_num(Xva['age'])
        Xtr, Xva = to_category(Xtr, Xva, [c for c in CATEGORICAL_COLS if c in Xtr])
        if extra is not None:
            Xtr, Xva = extra(Xtr, ytr, Xva)
        q = dict(p); q.setdefault('scale_pos_weight', pos_weight(ytr) if weight else 1.0)
        m = XGBClassifier(**q, enable_categorical=True)
        m.fit(Xtr, ytr)
        return m.predict_proba(Xva)[:, 1]
    return fp


def lr_preprocess(skew_tf='log', min_freq=0.01, num_cols=None, skew_cols=None, cats=None):
    num_cols = LR_NUM if num_cols is None else num_cols
    skew_cols = LR_SKEW if skew_cols is None else skew_cols
    cats = CATEGORICAL_COLS if cats is None else cats
    if skew_tf == 'log':
        skew = Pipeline([('log', FunctionTransformer(np.log1p)), ('scale', StandardScaler())])
    else:
        skew = skew_tf
    oh = Pipeline([('fill', SimpleImputer(strategy='constant', fill_value='Unknown')),
                   ('oh', OneHotEncoder(min_frequency=min_freq if min_freq else None,
                                        handle_unknown='infrequent_if_exist' if min_freq else 'ignore',
                                        drop='if_binary', sparse_output=False))])
    age = Pipeline([('ord', OrdinalEncoder(categories=[AGE_ORDER])), ('scale', StandardScaler())])
    return ColumnTransformer([('skewed', skew, skew_cols), ('numeric', StandardScaler(), num_cols),
                              ('age', age, ['age']), ('categories', oh, cats)])


def lr_fp(pre_factory=lambda: lr_preprocess(), C=1.0, weight=True):
    def fp(Xtr, ytr, Xva):
        m = Pipeline([('pre', pre_factory()),
                      ('lr', LogisticRegression(C=C, class_weight='balanced' if weight else None,
                                                max_iter=3000, random_state=42))])
        m.fit(Xtr.astype({c: object for c in CATEGORICAL_COLS}), ytr)
        return m.predict_proba(Xva.astype({c: object for c in CATEGORICAL_COLS}))[:, 1]
    return fp


BASE = {}


def run(name, fp, X, y, g, notes='', model=''):
    res = evaluate(fp, X, y, g)
    log_result('cleaning', name, res, notes)
    with open('/private/tmp/claude-501/s/915195363699/scratchpad/agent_cleaning/summary.tsv', 'a') as f:
        f.write(f"{name}\t{res['auc']:.4f}\t{res['auc_sd']:.4f}\t{res['pr_auc']:.4f}\t{res['pr_auc_sd']:.4f}\t{res['oof_auc']:.4f}\t{notes}\n")
    return res
