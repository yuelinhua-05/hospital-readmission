from common import *
from best_preprocessing import make_xgb_pipeline, make_lr_pipeline
X,y,g = load_train()
TUNED = dict(colsample_bytree=0.878, gamma=1.144, learning_rate=0.0169, max_depth=5, min_child_weight=3,
             n_estimators=285, reg_lambda=8.80, subsample=0.850)
def fp_of(factory):
    def fp(Xtr,ytr,Xva):
        m=factory(); m.fit(Xtr,ytr); return m.predict_proba(Xva)[:,1]
    return fp
run('best_module_xgb_ref_params', fp_of(lambda: make_xgb_pipeline()), X,y,g, 'best_preprocessing.py, ref XGB params, no weight, rare 0.2%')
run('best_module_xgb_tuned_params', fp_of(lambda: make_xgb_pipeline(**TUNED)), X,y,g, 'best_preprocessing.py, tuned XGB params (285 trees), no weight, rare 0.2%')
run('best_module_xgb_tuned_weighted', fp_of(lambda: make_xgb_pipeline(class_weight=True, **TUNED)), X,y,g, 'best_preprocessing.py, tuned params, spw 7.8, rare 0.2%')
run('best_module_lr', fp_of(lambda: make_lr_pipeline()), X,y,g, 'best_preprocessing.py LR: raw+log counts, rare 0.2%, C=1 balanced')
