from common import *
X,y,g = load_train()
TUNED = dict(colsample_bytree=0.878, gamma=1.144, learning_rate=0.0169, max_depth=5, min_child_weight=3,
             n_estimators=285, reg_lambda=8.80, subsample=0.850)
run('tuned_xgb_ref', xgb_native_fp(params=TUNED), X,y,g, 'current tuned XGB params, current preprocessing (spw 7.8, rare 1%)')
run('tuned_xgb_noweight', xgb_native_fp(params=TUNED, weight=False), X,y,g, 'tuned params, no class weight')
run('tuned_xgb_rare0.002', xgb_native_fp(params=TUNED, rare=0.002), X,y,g, 'tuned params, rare 0.2%')
run('tuned_xgb_rare0', xgb_native_fp(params=TUNED, rare=0.0), X,y,g, 'tuned params, no rare grouping')
run('tuned_xgb_noweight_rare0.002', xgb_native_fp(params=TUNED, weight=False, rare=0.002), X,y,g, 'tuned params, no weight, rare 0.2%')
# no-weight with slower learning needs more trees: give it 600
run('tuned_xgb_noweight_rare0.002_600t', xgb_native_fp(params=dict(TUNED, n_estimators=600), weight=False, rare=0.002), X,y,g, 'tuned, no weight, rare 0.2%, 600 trees')
run('ref_xgb_noweight_rare0.002', xgb_native_fp(weight=False, rare=0.002), X,y,g, 'ref params, no weight, rare 0.2%')
