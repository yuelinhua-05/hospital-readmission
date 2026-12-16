from common import *
from sklearn.preprocessing import PowerTransformer, QuantileTransformer, SplineTransformer, KBinsDiscretizer
from sklearn.base import BaseEstimator, TransformerMixin
X,y,g = load_train()

class QuantileCapper(BaseEstimator, TransformerMixin):
    """Cap each column at train-fold quantiles (outlier capping fitted in-fold)."""
    def __init__(self, lo=0.0, hi=0.99): self.lo, self.hi = lo, hi
    def fit(self, X, y=None):
        X = np.asarray(X, float); self.l_ = np.quantile(X, self.lo, 0); self.h_ = np.quantile(X, self.hi, 0); return self
    def transform(self, X): return np.clip(np.asarray(X, float), self.l_, self.h_)

ALLNUM = LR_SKEW + LR_NUM
BIN = ['age_70plus','age_80plus','diabetes_primary','has_heart_failure','has_ckd','has_copd']
CONT = [c for c in ALLNUM if c not in BIN]

def pre(kind):
    def f():
        from sklearn.compose import ColumnTransformer
        oh = Pipeline([('fill', SimpleImputer(strategy='constant', fill_value='Unknown')),
                       ('oh', OneHotEncoder(min_frequency=0.01, handle_unknown='infrequent_if_exist', drop='if_binary', sparse_output=False))])
        age = Pipeline([('ord', OrdinalEncoder(categories=[AGE_ORDER])), ('scale', StandardScaler())])
        if kind=='yeojohnson': cont = PowerTransformer(method='yeo-johnson')
        elif kind=='quantile': cont = Pipeline([('q', QuantileTransformer(output_distribution='normal', n_quantiles=200, random_state=42))])
        elif kind=='spline': cont = Pipeline([('cap', QuantileCapper(0.0,0.995)), ('sp', SplineTransformer(n_knots=5, degree=3, knots='quantile')), ('s', StandardScaler())])
        elif kind=='bins': cont = KBinsDiscretizer(n_bins=8, encode='onehot-dense', strategy='quantile', quantile_method='averaged_inverted_cdf')
        elif kind=='cap99_log': cont = Pipeline([('cap', QuantileCapper(0.0,0.99)), ('log', FunctionTransformer(np.log1p)), ('s', StandardScaler())])
        elif kind=='cap99_raw': cont = Pipeline([('cap', QuantileCapper(0.0,0.99)), ('s', StandardScaler())])
        elif kind=='raw': cont = StandardScaler()
        return ColumnTransformer([('cont', cont, CONT), ('bin', 'passthrough', BIN), ('age', age, ['age']), ('cat', oh, CATEGORICAL_COLS)])
    return f
for k in ['raw','cap99_raw','cap99_log','yeojohnson','quantile','spline','bins']:
    run(f'num_lr_{k}', lr_fp(pre(k)), X,y,g, f'LR numeric handling={k} (applied to all continuous cols)')
# spline + age as category
