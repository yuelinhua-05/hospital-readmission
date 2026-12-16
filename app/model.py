"""
Scoring with the final model from 02_modelling.ipynb (no Streamlit here).

Moved from app.py unchanged: calibrate(), as_percent(), risk_band(), explain().
New: load_artifacts() (was app.load_model, without the Streamlit cache: the page wraps it in
st.cache_resource), raw_scores() and calibrate_many() for many visits at once, and Scorer
(model + calibration in one object, passed to records.py).
"""
import json
import os
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(PROJECT, 'processed_data')


def load_artifacts(data_dir=DATA):
    """Model + calibration (score -> real % chance) + band cut-offs, all from notebook 02."""
    model = joblib.load(os.path.join(data_dir, 'model_xgboost.joblib'))
    with open(os.path.join(data_dir, 'calibration.json')) as f:
        calibration = json.load(f)
    return model, calibration


@dataclass(frozen=True)
class Scorer:
    """The model and its calibration, passed around together (records.py scores with it)."""
    model: object
    calibration: dict


def raw_scores(model, X):
    """Model score (not a real chance) for every row of X, in one call."""
    if len(X) == 0:
        return np.empty(0, dtype=float)
    return model.predict_proba(X)[:, 1]


def calibrate(score, calibration):
    """XGBoost score -> calibrated chance of readmission (same formula as notebooks 02 and 03)."""
    c = calibration['xgboost']
    log_odds = np.log(score / (1 - score))
    return float(1 / (1 + np.exp(-(c['intercept'] + c['slope'] * log_odds))))


def calibrate_many(scores, calibration):
    """calibrate() for many scores. Applies the same scalar formula to each score, so every value is
    bit-for-bit identical to the one-visit path (array maths can differ in the last digit)."""
    return np.array([calibrate(s, calibration) for s in np.asarray(scores, dtype=float)], dtype=float)


def as_percent(chance):
    """Whole % rounded down, so the number never crosses into the next band (14.7% -> '14%', Medium)."""
    return '< 1%' if chance < 0.01 else f'{int(chance * 100)}%'


def risk_band(chance, calibration):
    bands = calibration['risk_bands']
    if chance >= bands['high_from']:
        return 'High'
    if chance >= bands['medium_from']:
        return 'Medium'
    return 'Low'


def explain(model, X):
    """SHAP value of every feature for one patient (log-odds units), plus the score."""
    pre = model.named_steps['preprocess']
    booster = model.named_steps['model'].get_booster()
    matrix = xgb.DMatrix(pre.transform(X), feature_types=booster.feature_types,
                         enable_categorical=True)
    contribs = booster.predict(matrix, pred_contribs=True)[0]
    names = [n.split('__', 1)[1] for n in pre.get_feature_names_out()]
    shap = pd.Series(contribs[:-1], index=names)   # last value = the average starting point
    score = float(model.predict_proba(X)[0, 1])
    return shap, score
# API-READY
