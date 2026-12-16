"""Recommended preprocessing (cleaning agent), sklearn-compatible.

Use:
    from best_preprocessing import make_xgb_pipeline, make_lr_pipeline
    model = make_xgb_pipeline()            # Pipeline(prep -> XGBClassifier)
    model.fit(X_train, y_train); model.predict_proba(X_new)[:, 1]

Everything learned (kept categories, category lists, scalers) is fitted in .fit() only, so the
pipeline can be dropped straight into cross_validate / GridSearchCV with grouped folds.

Recipe (XGBoost):
  1. Drop diabetesMed (exact duplicate of n_diabetes_meds > 0).
  2. Missing race / medical_specialty / payer_code -> 'Unknown' (native NaN and missing flags tested: same AUC).
  3. Rare categories: levels seen in < 0.2% of TRAINING rows -> 'Rare' (was 1%; 1% merged useful
     discharge / admission-source / specialty codes). Unseen levels at predict time -> 'Rare'.
  4. Age band -> ordered number 0-9.
  5. Categories -> pandas Categorical with the training-fold category list (XGBoost native handling).
  6. No resampling. Class weighting: see USE_CLASS_WEIGHT below (no weight was better on ranking
     metrics; keep weight only if the downstream threshold/calibration code relies on it).

Recipe (logistic regression):
  same 1-4, then one-hot (min_frequency 0.2%), standard scaling. Skewed visit counts are given to
  the model BOTH raw (scaled) and log1p (scaled): the risk keeps rising for very frequent users,
  which a log alone flattens.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression

AGE_ORDER = ['[0-10)', '[10-20)', '[20-30)', '[30-40)', '[40-50)',
             '[50-60)', '[60-70)', '[70-80)', '[80-90)', '[90-100)']
CATEGORICAL_COLS = ['race', 'gender', 'change', 'A1Cresult', 'max_glu_serum',
                    'diag_1_group', 'dm_complication', 'admission_type_id',
                    'discharge_disposition_id', 'admission_source_id',
                    'medical_specialty', 'payer_code',
                    'metformin', 'repaglinide', 'nateglinide', 'glimepiride', 'glipizide',
                    'glyburide', 'pioglitazone', 'rosiglitazone', 'acarbose', 'insulin',
                    'glyburide-metformin']
SKEWED_COLS = ['number_outpatient', 'number_emergency', 'number_inpatient',
               'total_prior_visits', 'labs_per_day', 'meds_per_day']
NUMERIC_COLS = ['time_in_hospital', 'num_lab_procedures', 'num_procedures', 'num_medications',
                'number_diagnoses', 'charlson', 'lace', 'n_diabetes_meds', 'n_dose_changes',
                'age_70plus', 'age_80plus', 'diabetes_primary', 'has_heart_failure',
                'has_ckd', 'has_copd', 'on_insulin', 'insulin_up']
DROP_COLS = ['diabetesMed']
LR_EXTRA_DROP = ['total_prior_visits', 'on_insulin', 'insulin_up']

RARE_THRESHOLD = 0.002
USE_CLASS_WEIGHT = False


class CategoryCleaner(BaseEstimator, TransformerMixin):
    """Fill missing categories with 'Unknown', merge levels rarer than `rare` (share of training rows)
    into 'Rare', code age as 0-9, and (if as_category) return pandas Categoricals whose category list
    comes from the training data only."""

    def __init__(self, cat_cols=tuple(CATEGORICAL_COLS), rare=RARE_THRESHOLD, drop=tuple(DROP_COLS),
                 as_category=True):
        self.cat_cols, self.rare, self.drop, self.as_category = cat_cols, rare, drop, as_category

    def _clean(self, X):
        X = X.drop(columns=[c for c in self.drop if c in X.columns]).copy()
        for c in self.cat_cols:
            X[c] = X[c].astype(object).fillna('Unknown').astype(str)
        if 'age' in X.columns:
            X['age'] = X['age'].map({a: i for i, a in enumerate(AGE_ORDER)}).astype(float)
        return X

    def fit(self, X, y=None):
        X = self._clean(X)
        self.keep_, self.categories_ = {}, {}
        for c in self.cat_cols:
            share = X[c].value_counts(normalize=True)
            self.keep_[c] = set(share.index[share >= self.rare])
            self.categories_[c] = sorted(self.keep_[c] | {'Rare'})
        self.feature_names_out_ = list(X.columns)
        return self

    def transform(self, X):
        X = self._clean(X)
        for c in self.cat_cols:
            s = X[c].where(X[c].isin(self.keep_[c]), 'Rare')
            X[c] = pd.Categorical(s, categories=self.categories_[c]) if self.as_category else s
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_out_)


def make_xgb_pipeline(class_weight=USE_CLASS_WEIGHT, pos_weight=7.78, **xgb_params):
    from xgboost import XGBClassifier
    params = dict(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8,
                  colsample_bytree=0.8, tree_method='hist', eval_metric='auc',
                  n_jobs=4, random_state=42)
    params.update(xgb_params)
    params['scale_pos_weight'] = pos_weight if class_weight else 1.0
    return Pipeline([('prep', CategoryCleaner()),
                     ('model', XGBClassifier(enable_categorical=True, **params))])


def make_lr_pipeline(C=1.0, class_weight='balanced'):
    lr_num = [c for c in NUMERIC_COLS if c not in LR_EXTRA_DROP]
    lr_skew = [c for c in SKEWED_COLS if c not in LR_EXTRA_DROP]
    ct = ColumnTransformer([
        ('raw_scaled', StandardScaler(), lr_skew + lr_num + ['age']),
        ('log_scaled', Pipeline([('log', FunctionTransformer(np.log1p)), ('s', StandardScaler())]), lr_skew),
        ('onehot', OneHotEncoder(handle_unknown='ignore', drop='if_binary', sparse_output=False),
         list(CATEGORICAL_COLS)),
    ])
    return Pipeline([('clean', CategoryCleaner(as_category=False)), ('encode', ct),
                     ('model', LogisticRegression(C=C, class_weight=class_weight, max_iter=3000,
                                                  random_state=42))])
