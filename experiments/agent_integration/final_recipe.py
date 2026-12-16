"""Final recipe (integration agent): self-contained, TRAINING-DATA-ONLY code.

Pipeline
  1. add_history_features(raw, X48)  -> 60 cols: 48 project features + 12 patient-history features computed
     from the same patient's STRICTLY EARLIER encounters (fixed row-wise rules, safe pre-split).
     encounter_id is used only for ordering, never as a feature (no eid gap, no log_eid).
  2. base_clean(X)                    -> drop diabetesMed (duplicate of n_diabetes_meds > 0), age band -> 0..9.
  3. CategoryPrep (fitted on train)   -> missing -> 'Unknown', levels < min_freq of TRAIN rows -> 'Rare',
                                         pandas Categorical with the training category list (unseen -> 'Rare').
  4. Models (all learned on train only; early stopping on a patient-grouped 15% inner split of the
     TRAINING data, then refit on all training rows with 1.15 x best iteration):
        fit_xgb  - XGBoost hist, native categoricals, scale_pos_weight = sqrt(neg/pos)
        fit_cb   - CatBoost defaults, lr 0.04, no class weights
        fit_lr   - logistic regression (interpretable comparison)
     Ensemble = mean of per-model RANKS (or probabilities) -> see final_params.json for the chosen blend.

Usage
    from final_recipe import *
    X60 = add_history_features(raw_rows, X48)          # raw rows aligned with X48, WITHOUT `readmitted`
    model = fit_final(X60, y, groups)                  # groups = patient_nbr
    p = model.predict(X60_new)                         # score in [0,1] (calibrate separately)
"""
import json, os
import numpy as np, pandas as pd
from sklearn.model_selection import GroupShuffleSplit

HERE = os.path.dirname(os.path.abspath(__file__))
AGE_ORDER = ['[0-10)', '[10-20)', '[20-30)', '[30-40)', '[40-50)',
             '[50-60)', '[60-70)', '[70-80)', '[80-90)', '[90-100)']
DROP = ['diabetesMed']
HISTORY_FEATURES = ['n_prior_enc', 'prev_los', 'prior_los_sum', 'prior_emerg_adm', 'prev_nmed_delta',
                    'prev_ninp_delta', 'prev_charlson', 'charlson_delta', 'prev_disp', 'same_d1_as_prev',
                    'd1_seen_before', 'prev_insulin']

# ------------------------------------------------------------------ 1. features (fixed rules, pre-split OK)

def _icd3(s):
    s = s.astype('string')
    out = s.str.split('.').str[0]
    out = out.where(~s.str.startswith('E', na=False), s.str[:4])
    return out.astype(object).where(s.notna(), 'Missing')


def add_history_features(raw, X48):
    """raw: diabetic_data rows aligned with X48 (same index), WITHOUT `readmitted`. All encounters of a
    patient must be passed together. Uses only the same patient's strictly earlier encounters."""
    assert 'readmitted' not in raw.columns, 'drop the target source first'
    assert raw.index.equals(X48.index)
    d = pd.DataFrame({
        'pid': raw['patient_nbr'].values, 'eid': raw['encounter_id'].values,
        'los': raw['time_in_hospital'].values, 'nmed': raw['num_medications'].values,
        'ninp': raw['number_inpatient'].values,
        'emerg_adm': (raw['admission_type_id'] == 1).astype(int).values,
        'd1': _icd3(raw['diag_1']).values, 'charl': X48['charlson'].values,
        'disp': raw['discharge_disposition_id'].astype(str).values,
        'ins': (raw['insulin'] != 'No').astype(int).values,
    }, index=raw.index).sort_values(['pid', 'eid'])
    gp = d.groupby('pid', sort=False)
    prev = gp.shift(1)
    o = pd.DataFrame(index=d.index)
    o['n_prior_enc'] = gp.cumcount()
    o['prev_los'] = prev['los']
    o['prior_los_sum'] = gp['los'].cumsum() - d['los']
    o['prior_emerg_adm'] = gp['emerg_adm'].cumsum() - d['emerg_adm']
    o['prev_nmed_delta'] = d['nmed'] - prev['nmed']
    o['prev_ninp_delta'] = d['ninp'] - prev['ninp']
    o['prev_charlson'] = prev['charl']
    o['charlson_delta'] = d['charl'] - prev['charl']
    o['prev_disp'] = prev['disp'].astype(object).fillna('None')
    o['same_d1_as_prev'] = (d['d1'] == prev['d1']).astype(float).where(prev['d1'].notna())
    seen, hist = [], {}
    for pid, code in zip(d['pid'].values, d['d1'].values):
        s = hist.setdefault(pid, set()); seen.append(int(code in s)); s.add(code)
    o['d1_seen_before'] = seen
    o['prev_insulin'] = prev['ins']
    return X48.join(o.loc[raw.index])


def base_clean(X):
    X = X.drop(columns=[c for c in DROP if c in X.columns]).copy()
    if X['age'].dtype == object or str(X['age'].dtype) in ('str', 'string', 'category'):
        X['age'] = X['age'].astype(str).map({a: i for i, a in enumerate(AGE_ORDER)}).astype(float)
    return X


def cat_cols(X):
    return [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]

# ------------------------------------------------------------------ 2. in-fold category handling

class CategoryPrep:
    """Fitted on TRAINING rows only. as_category=False returns plain strings (CatBoost / one-hot)."""
    def __init__(self, min_freq=0.002, as_category=True):
        self.min_freq, self.as_category = min_freq, as_category

    @staticmethod
    def _s(x):
        return x.astype(object).where(x.notna(), 'Unknown').astype(str)

    def fit(self, X):
        self.cols_ = cat_cols(X); self.keep_ = {}; self.cats_ = {}
        for c in self.cols_:
            f = self._s(X[c]).value_counts(normalize=True)
            self.keep_[c] = set(f.index[f >= self.min_freq]) if self.min_freq > 0 else set(f.index)
            self.cats_[c] = sorted(self.keep_[c] | {'Rare'})
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.cols_:
            s = self._s(X[c]); s = s.where(s.isin(self.keep_[c]), 'Rare')
            X[c] = pd.Categorical(s, categories=self.cats_[c]) if self.as_category else s
        return X


def _inner_split(y, groups, frac=0.15, seed=42):
    return next(GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed).split(np.zeros(len(y)), y, groups))

# ------------------------------------------------------------------ 3. models

XGB_PARAMS = dict(learning_rate=0.01650596217688864, max_depth=6, min_child_weight=16.812424148480556,
                  gamma=3.9177645693713363, subsample=0.7893493313732137, colsample_bytree=0.4431320937220154,
                  colsample_bynode=0.9590700529249991, reg_alpha=0.5164836694378643, reg_lambda=12.69266306208235,
                  max_cat_to_onehot=14, max_cat_threshold=41)
CB_PARAMS = dict(depth=6, l2_leaf_reg=3, random_strength=1, bagging_temperature=1, rsm=1.0, one_hot_max_size=2,
                 border_count=254, grow_policy='SymmetricTree', learning_rate=0.04)


class _Fitted:
    def __init__(self, prep, models, kind):
        self.prep, self.models, self.kind = prep, models, kind

    def predict(self, X):
        Xp = self.prep.transform(base_clean(X))
        return np.mean([m.predict_proba(Xp)[:, 1] for m in self.models], 0)


def fit_xgb(X, y, groups, params=None, spw_mode='sqrt', min_freq=0.002, seeds=(42,), n_jobs=8, refit_mult=1.15):
    from xgboost import XGBClassifier
    p = dict(XGB_PARAMS if params is None else params)
    y = np.asarray(y).astype(int)
    r = (y == 0).sum() / (y == 1).sum()
    spw = {'none': 1.0, 'sqrt': np.sqrt(r), 'full': r}[spw_mode]
    Xc = base_clean(X); prep = CategoryPrep(min_freq).fit(Xc); Xp = prep.transform(Xc)
    a, b = _inner_split(y, np.asarray(groups))
    kw = dict(tree_method='hist', enable_categorical=True, n_jobs=n_jobs, eval_metric='auc', scale_pos_weight=spw, **p)
    es = XGBClassifier(n_estimators=5000, early_stopping_rounds=150, random_state=42, **kw)
    es.fit(Xp.iloc[a], y[a], eval_set=[(Xp.iloc[b], y[b])], verbose=False)
    n = int((es.best_iteration + 1) * refit_mult)
    ms = [XGBClassifier(n_estimators=n, random_state=s, **kw).fit(Xp, y) for s in seeds]
    f = _Fitted(prep, ms, 'xgb'); f.n_trees = n
    return f


def fit_cb(X, y, groups, params=None, min_freq=0.0, seeds=(42,), n_jobs=8, refit_mult=1.15):
    from catboost import CatBoostClassifier
    p = dict(CB_PARAMS if params is None else params)
    y = np.asarray(y).astype(int)
    Xc = base_clean(X); prep = CategoryPrep(min_freq, as_category=False).fit(Xc); Xp = prep.transform(Xc)
    a, b = _inner_split(y, np.asarray(groups))
    kw = dict(eval_metric='AUC', thread_count=n_jobs, verbose=False, cat_features=prep.cols_, allow_writing_files=False, **p)
    es = CatBoostClassifier(iterations=5000, random_seed=42, **kw)
    es.fit(Xp.iloc[a], y[a], eval_set=(Xp.iloc[b], y[b]), early_stopping_rounds=200)
    n = int((es.get_best_iteration() + 1) * refit_mult)
    ms = [CatBoostClassifier(iterations=n, random_seed=s, **kw).fit(Xp, y) for s in seeds]
    f = _Fitted(prep, ms, 'cb'); f.n_trees = n
    return f


# LR: cleaning agent's recipe (raw + log1p copies of skewed counts, one-hot min_frequency 0.2%, scaling)
LR_SKEWED = ['number_outpatient', 'number_emergency', 'number_inpatient', 'labs_per_day', 'meds_per_day',
             'n_prior_enc', 'prior_los_sum', 'prior_emerg_adm']
LR_DROP = ['total_prior_visits', 'on_insulin', 'insulin_up']


class _LRModel:
    def __init__(self, prep, pipe):
        self.prep, self.pipe = prep, pipe

    @staticmethod
    def _num(X):
        X = X.drop(columns=[c for c in LR_DROP if c in X.columns]).copy()
        # first encounter: no previous visit -> history deltas/prev values set to 0 (fixed rule);
        # n_prior_enc == 0 tells the model these are "no history" zeros
        for c in ['prev_los', 'prev_nmed_delta', 'prev_ninp_delta', 'prev_charlson', 'charlson_delta',
                  'same_d1_as_prev', 'prev_insulin']:
            if c in X.columns: X[c] = X[c].fillna(0)
        return X

    def predict(self, X):
        return self.pipe.predict_proba(self._num(self.prep.transform(base_clean(X))))[:, 1]


def fit_lr(X, y, groups=None, C=0.1, class_weight=None):
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
    from sklearn.linear_model import LogisticRegression
    Xc = base_clean(X); prep = CategoryPrep(0.002, as_category=False).fit(Xc)
    Xp = _LRModel._num(prep.transform(Xc))
    cats = [c for c in prep.cols_ if c in Xp.columns]
    nums = [c for c in Xp.columns if c not in cats]
    skew = [c for c in LR_SKEWED if c in nums]
    ct = ColumnTransformer([
        ('raw', StandardScaler(), nums),
        ('log', Pipeline([('l', FunctionTransformer(np.log1p)), ('s', StandardScaler())]), skew),
        ('oh', OneHotEncoder(handle_unknown='ignore', drop='if_binary', sparse_output=False), cats)])
    pipe = Pipeline([('ct', ct), ('lr', LogisticRegression(C=C, class_weight=class_weight, max_iter=5000))])
    pipe.fit(Xp, np.asarray(y).astype(int))
    return _LRModel(prep, pipe)

# ------------------------------------------------------------------ 4. ensemble + final

def _rank(p):
    return pd.Series(p).rank(pct=True).values


class Ensemble:
    """Weighted mean of member scores. method='prob' averages probabilities (keeps a probability scale,
    preferred for calibration); 'rank' averages within-batch percentile ranks."""
    def __init__(self, members, weights, method='prob'):
        self.members, self.weights, self.method = members, np.asarray(weights, float), method

    def predict(self, X):
        ps = [m.predict(X) for m in self.members]
        if self.method == 'rank': ps = [_rank(p) for p in ps]
        return np.average(np.vstack(ps), axis=0, weights=self.weights)


def load_final_params():
    return json.load(open(os.path.join(HERE, 'final_params.json')))


def fit_final(X60, y, groups, params=None):
    """Fit the recommended final model (see final_params.json)."""
    fp = params or load_final_params()
    xgb = fit_xgb(X60, y, groups, params=fp['xgboost']['params'], spw_mode=fp['xgboost']['spw_mode'],
                  min_freq=fp['xgboost']['min_freq'])
    if fp['final'] == 'xgb':
        return xgb
    cb = fit_cb(X60, y, groups, params=fp['catboost']['params'], min_freq=fp['catboost']['min_freq'])
    return Ensemble([xgb, cb], fp['ensemble']['weights'], fp['ensemble']['method'])

# ------------------------------------------------------------------ 5. calibration (fit on cross-fitted OOF scores)

def cross_fit_oof(X60, y, groups, fit_fn=None, n_splits=5, seed=42):
    """Patient-grouped OOF scores on TRAINING data, used to fit the calibrator / threshold / bands."""
    from sklearn.model_selection import StratifiedGroupKFold
    fit_fn = fit_fn or (lambda a, b, c: fit_final(a, b, c))
    y = pd.Series(np.asarray(y).astype(int), index=X60.index); groups = np.asarray(groups)
    oof = np.zeros(len(y))
    for tr, va in StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(X60, y, groups):
        oof[va] = fit_fn(X60.iloc[tr], y.iloc[tr], groups[tr]).predict(X60.iloc[va])
    return oof


class Platt:
    def fit(self, scores, y):
        from sklearn.linear_model import LogisticRegression
        z = np.log(np.clip(scores, 1e-6, 1 - 1e-6) / (1 - np.clip(scores, 1e-6, 1 - 1e-6)))
        self.m = LogisticRegression(C=1e6, max_iter=1000).fit(z[:, None], np.asarray(y).astype(int)); return self

    def predict(self, scores):
        z = np.log(np.clip(scores, 1e-6, 1 - 1e-6) / (1 - np.clip(scores, 1e-6, 1 - 1e-6)))
        return self.m.predict_proba(z[:, None])[:, 1]


def risk_band(p, cuts=(0.08, 0.15)):
    return np.where(p < cuts[0], 'low', np.where(p < cuts[1], 'medium', 'high'))
