from common import *
X,y,g = load_train()
# --- 2. Missing values (XGB) ---
run('miss_xgb_nativeNaN', xgb_native_fp(missing='nan'), X,y,g, 'XGB: leave race/specialty/payer missing as NaN (XGB learns default direction)')
run('miss_xgb_unknown_flags', xgb_native_fp(missing='unknown+flag'), X,y,g, 'XGB: Unknown + explicit is-missing flags')
# drop payer_code / medical_specialty entirely
run('miss_xgb_drop_payer', xgb_native_fp(drop=('diabetesMed','payer_code')), X,y,g, 'XGB: drop payer_code')
run('miss_xgb_drop_specialty', xgb_native_fp(drop=('diabetesMed','medical_specialty')), X,y,g, 'XGB: drop medical_specialty')
# LR: native NaN not possible; test drop specialty/payer and flags
from sklearn.impute import SimpleImputer
run('miss_lr_drop_payer', lr_fp(lambda: lr_preprocess(cats=[c for c in CATEGORICAL_COLS if c!='payer_code'])), X,y,g, 'LR: drop payer_code')
run('miss_lr_drop_specialty', lr_fp(lambda: lr_preprocess(cats=[c for c in CATEGORICAL_COLS if c!='medical_specialty'])), X,y,g, 'LR: drop medical_specialty')
# --- 3. Rare-category threshold ---
for r in [0.0, 0.002, 0.005, 0.02, 0.05]:
    run(f'rare_xgb_{r}', xgb_native_fp(rare=r), X,y,g, f'XGB rare threshold {r}')
    run(f'rare_lr_{r}', lr_fp(lambda r=r: lr_preprocess(min_freq=r)), X,y,g, f'LR one-hot min_frequency {r}')
