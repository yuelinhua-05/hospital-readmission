from common import *
X,y,g = load_train()
run('baseline_xgb_ref', xgb_native_fp(), X,y,g, 'XGB ref d5, native cats, Unknown fill, rare<1%, spw')
run('baseline_lr_ref', lr_fp(), X,y,g, 'LR README preprocessing C=1 balanced')
run('baseline_lr_C0.1', lr_fp(C=0.1), X,y,g, 'LR C=0.1')
