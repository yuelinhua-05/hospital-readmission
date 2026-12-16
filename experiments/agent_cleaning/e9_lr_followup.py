from common import *
from sklearn.preprocessing import SplineTransformer
BIN = ['age_70plus','age_80plus','diabetes_primary','has_heart_failure','has_ckd','has_copd']
CONT = [c for c in LR_SKEW + LR_NUM if c not in BIN]
X,y,g = load_train()
def pre(kind, mf=0.01):
    def f():
        oh = Pipeline([('fill', SimpleImputer(strategy='constant', fill_value='Unknown')),
                       ('oh', OneHotEncoder(min_frequency=mf if mf else None, handle_unknown='infrequent_if_exist' if mf else 'ignore', drop='if_binary', sparse_output=False))])
        age = Pipeline([('ord', OrdinalEncoder(categories=[AGE_ORDER])), ('scale', StandardScaler())])
        logp = Pipeline([('log', FunctionTransformer(np.log1p)), ('s', StandardScaler())])
        parts = [('bin', 'passthrough', BIN), ('age', age, ['age']), ('cat', oh, CATEGORICAL_COLS)]
        if kind=='raw+log':
            parts += [('raw', StandardScaler(), CONT), ('log', logp, LR_SKEW)]
        elif kind=='raw_skew_only':   # README layout but no log on the skewed counts
            parts += [('raw', StandardScaler(), CONT)]
        elif kind=='spline_nocap':
            parts += [('sp', Pipeline([('sp', SplineTransformer(n_knots=5, degree=3, knots='quantile', extrapolation='linear')), ('s', StandardScaler())]), CONT)]
        return ColumnTransformer(parts)
    return f
run('num_lr_raw+log', lr_fp(pre('raw+log')), X,y,g, 'LR: skewed counts both raw-scaled and log-scaled')
run('num_lr_spline_nocap', lr_fp(pre('spline_nocap')), X,y,g, 'LR: quantile-knot splines, linear extrapolation, no cap')
run('num_lr_raw_rare0.002', lr_fp(pre('raw_skew_only', 0.002)), X,y,g, 'LR: raw scaled numerics + rare 0.2%')
run('num_lr_raw+log_rare0.002', lr_fp(pre('raw+log', 0.002)), X,y,g, 'LR: raw+log + rare 0.2%')
