from common import *
X,y,g = load_train()
for s in [1,2,3]:
    run(f'seednoise_xgb_ref_seed{s}', xgb_native_fp(params=dict(random_state=s)), X,y,g, f'ref XGB, only random_state={s} changed (noise gauge)')
