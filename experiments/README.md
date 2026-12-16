# Experiments: model search (2026-12-16)

A record of the search that produced the current model. **Training data only**: the test set was never loaded. Every run used the same 5 patient-grouped, stratified folds (`random_state=42`) from `harness.py`, and everything learned was fitted inside each training fold.

| Folder | What was tested | Outcome |
|---|---|---|
| `agent_features/` | Patient history from earlier encounters, finer diagnosis codes, comorbidity flags, utilisation ratios, medication patterns, target encoding, drop-one-column tests | Patient history: +0.010 AUC (adopted). Everything else made no difference or made things worse |
| `agent_cleaning/` | Class weights vs resampling (SMOTE-NC, under/oversampling), missing-value handling, rare-category cut-offs, encodings, numeric transforms, feature selection, row inclusion | Rare grouping at 0.2% for logistic regression, a milder XGBoost class weight, and raw + log counts for logistic regression (adopted). SMOTE-NC was clearly harmful |
| `agent_models/` | XGBoost (Optuna), CatBoost, HistGradientBoosting, random forest, extra trees, MLP, spline / elastic-net logistic regression | Tuned XGBoost and CatBoost tie. The others are worse |
| `agent_integration/` | All the winners combined, XGBoost re-tuned on 60 features (also nested), ensembles, calibration, threshold, risk bands | Single tuned XGBoost adopted (nested CV AUC 0.692). XGBoost + CatBoost average +0.001 AUC: not worth the complexity |
| `results.jsonl` | One line per run: CV AUC, PR-AUC, their spread, notes | |

The scripts point to a temporary sandbox folder and an extra Python environment (CatBoost, Optuna, imbalanced-learn), so they won't run from here without changing those paths. They are kept as a record. The adopted logic lives in the notebooks.
