"""
Check that features.py gives exactly the same features as 01_data_preparation.ipynb.
Run from the project folder:  python3 app/check_features.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from features import HISTORY_COLS, MODEL_COLUMNS, build_features, history_inputs

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

raw = pd.read_csv(os.path.join(PROJECT, 'hospital_readmission_dataset/diabetic_data.csv'),
                  na_values=['?'], keep_default_na=False, low_memory=False)
raw = raw[~raw['discharge_disposition_id'].isin([11, 13, 14, 19, 20, 21])].reset_index(drop=True)

# What a doctor would enter about each encounter's earlier encounters (number of earlier admissions,
# the previous stay's raw values, ...), taken from the same patient's earlier rows. Built on all rows
# (unknown gender included), like notebook 01, before any rows are left out below.
raw = raw.join(history_inputs(raw))

# The saved data keeps notebook 01's row number (after the exclusion above), so rows line up by index
X_saved = pd.concat([pd.read_pickle(os.path.join(PROJECT, 'processed_data/X_train.pkl')),
                     pd.read_pickle(os.path.join(PROJECT, 'processed_data/X_test.pkl'))]).sort_index()

# Notebook 01 fills unknown gender at random, which the app doesn't do -> leave those rows out
known_gender = raw['gender'] != 'Unknown/Invalid'
X_new = build_features(raw[known_gender])
X_new.index = raw.index[known_gender]
X_saved = X_saved.loc[X_new.index]

print("Rows: app =", len(X_new), "| notebook =", len(X_saved))
problems = 0
for col in X_saved.columns:
    a = X_saved[col].astype(object).where(X_saved[col].notna(), None)
    b = X_new[col].astype(object).where(X_new[col].notna(), None)
    if str(X_saved[col].dtype) != str(X_new[col].dtype):
        print(f"DTYPE {col}: notebook {X_saved[col].dtype} | app {X_new[col].dtype}")
    if pd.api.types.is_float_dtype(X_saved[col]):
        same = np.allclose(X_saved[col], X_new[col], equal_nan=True)
    else:
        same = (a.values == b.values).all()
    if not same:
        problems += 1
        print("DIFFERENT:", col)
check_cols = list(X_saved.columns) == MODEL_COLUMNS
print("Column names and order match MODEL_COLUMNS" if check_cols else "DIFFERENT column names or order")
returning = X_new['n_prior_enc'] > 0
print(f"Returning-patient rows checked: {returning.sum():,} | history columns: {len(HISTORY_COLS)}")
ok = problems == 0 and check_cols
print(f"All {len(X_saved.columns)} columns identical" if ok else f"{problems} column(s) differ")
sys.exit(0 if ok else 1)
