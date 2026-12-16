"""Logistic regression (better preprocessing), RandomForest, ExtraTrees, MLP. Small hyperparameter grids are
chosen on 3 inner grouped folds (seed 7), then scored once on the fixed 5 folds."""
from common import *
import warnings
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (OneHotEncoder, StandardScaler, FunctionTransformer, SplineTransformer,
                                   OrdinalEncoder, PolynomialFeatures)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
warnings.filterwarnings('ignore')

X, y, g = load(); set_groups(g)
IF = inner_folds(X, y, g, 3, seed=7)
CAT = cat_cols(X)
SKEW = ['number_outpatient', 'number_emergency', 'number_inpatient', 'total_prior_visits',
        'labs_per_day', 'meds_per_day']
LR_DROP = ['total_prior_visits', 'on_insulin', 'insulin_up']
NUM = [c for c in X.columns if c not in CAT and c not in SKEW]
# continuous-ish columns that can bend (splines); binary flags stay linear
CONT = [c for c in NUM if X[c].nunique() > 5]
FLAGS = [c for c in NUM if X[c].nunique() <= 5]


def onehot(min_freq=0.005):
    return make_pipeline(SimpleImputer(strategy='constant', fill_value='Unknown'),
                         OneHotEncoder(min_frequency=min_freq, handle_unknown='infrequent_if_exist',
                                       drop='if_binary', sparse_output=False))


def lr_pre(splines=True, inter=False):
    sk = [c for c in SKEW if c not in LR_DROP]
    log_scale = make_pipeline(FunctionTransformer(np.log1p, feature_names_out='one-to-one'), StandardScaler())
    if splines:
        num_t = [('skew', make_pipeline(FunctionTransformer(np.log1p), SplineTransformer(n_knots=5, degree=3,
                                         knots='quantile', extrapolation='constant'), StandardScaler()), sk),
                 ('cont', make_pipeline(SplineTransformer(n_knots=5, degree=3, knots='quantile',
                                         extrapolation='constant'), StandardScaler()), CONT)]
    else:
        num_t = [('skew', log_scale, sk), ('cont', StandardScaler(), CONT)]
    tr = num_t + [('flags', StandardScaler(), [c for c in FLAGS if c not in LR_DROP]), ('cat', onehot(), CAT)]
    if inter:  # pairwise products of the key utilisation / severity numerics
        key = ['number_inpatient', 'number_emergency', 'time_in_hospital', 'number_diagnoses', 'num_medications',
               'charlson', 'age']
        tr.append(('inter', make_pipeline(FunctionTransformer(np.log1p), StandardScaler(),
                                          PolynomialFeatures(2, interaction_only=True, include_bias=False),
                                          StandardScaler()), key))
    return ColumnTransformer(tr)


def sk_fp(make):
    def fp(Xtr, ytr, Xva):
        m = make(); m.fit(Xtr, ytr); return m.predict_proba(Xva)[:, 1]
    return fp


def inner_pick(name, makers):
    """makers: dict label -> zero-arg constructor. Returns best label by inner 3-fold AUC."""
    sc = {}
    for lab, mk in makers.items():
        a = [roc_auc_score(y.iloc[va], sk_fp(mk)(X.iloc[tr], y.iloc[tr], X.iloc[va])) for tr, va in IF]
        sc[lab] = np.mean(a); print(f'  {name} {lab}: inner {sc[lab]:.4f}', flush=True)
    best = max(sc, key=sc.get); return best, sc


def tree_pre():
    return ColumnTransformer([('num', 'passthrough', [c for c in X.columns if c not in CAT]),
                              ('cat', make_pipeline(SimpleImputer(strategy='constant', fill_value='Unknown'),
                                                    OrdinalEncoder(min_frequency=0.01,
                                                                   handle_unknown='use_encoded_value',
                                                                   unknown_value=-1)), CAT)])


which = sys.argv[1:] or ['lr', 'rf', 'mlp']
if 'lr' in which:
    lr = lambda C, cw=None, spl=True, inter=False, pen='l2', l1r=None: (lambda: Pipeline([
        ('pre', lr_pre(spl, inter)),
        ('m', LogisticRegression(C=C, class_weight=cw, max_iter=3000, random_state=42,
                                 **({'solver': 'saga', 'penalty': 'elasticnet', 'l1_ratio': l1r} if pen == 'en' else {})))]))
    best, sc = inner_pick('lr_spline', {C: lr(C) for C in [0.003, 0.01, 0.03, 0.1]})
    run('lr_spline', sk_fp(lr(best)), X, y, g, f'splines(5 quantile knots) on continuous, log1p counts, one-hot >=0.5%, L2 C={best} (inner)')
    run('lr_spline_balanced', sk_fp(lr(best, 'balanced')), X, y, g, f'same, class_weight=balanced C={best}')
    run('lr_linear', sk_fp(lr(best, spl=False)), X, y, g, f'no splines (project-style) C={best}, no weights')
    b2, _ = inner_pick('lr_spline_inter', {C: lr(C, inter=True) for C in [0.01, 0.03]})
    run('lr_spline_inter', sk_fp(lr(b2, inter=True)), X, y, g, f'splines + pairwise interactions of 7 key numerics, C={b2}')
    b3, _ = inner_pick('lr_en', {(C, r): lr(C, pen='en', l1r=r) for C in [0.03, 0.1] for r in [0.5]})
    run('lr_spline_elasticnet', sk_fp(lr(b3[0], pen='en', l1r=b3[1])), X, y, g, f'elastic net saga C={b3[0]} l1_ratio={b3[1]}')

if 'rf' in which:
    rf = lambda leaf, mf, cls=RandomForestClassifier: (lambda: make_pipeline(tree_pre(), cls(
        n_estimators=500, min_samples_leaf=leaf, max_features=mf, n_jobs=NJ, random_state=42)))
    best, _ = inner_pick('rf', {(l, m): rf(l, m) for l in [10, 30] for m in [0.2, 0.4]})
    run('random_forest', sk_fp(rf(*best)), X, y, g, f'500 trees, ordinal cats, min_samples_leaf={best[0]} max_features={best[1]}')
    best, _ = inner_pick('et', {(l, m): rf(l, m, ExtraTreesClassifier) for l in [10, 30] for m in [0.3, 0.6]})
    run('extra_trees', sk_fp(rf(*best, ExtraTreesClassifier)), X, y, g, f'500 trees, min_samples_leaf={best[0]} max_features={best[1]}')

if 'mlp' in which:
    mlp = lambda a, h: (lambda: Pipeline([('pre', lr_pre(False)), ('m', MLPClassifier(
        hidden_layer_sizes=h, alpha=a, learning_rate_init=1e-3, batch_size=512, early_stopping=True,
        validation_fraction=0.15, n_iter_no_change=10, max_iter=200, random_state=42))]))
    best, _ = inner_pick('mlp', {(a, h): mlp(a, h) for a in [1e-2, 1e-1, 1.0] for h in [(64,), (128, 32)]})
    run('mlp', sk_fp(mlp(*best)), X, y, g, f'one-hot + scaled, alpha={best[0]} hidden={best[1]}, ES (row-level 15%)')
