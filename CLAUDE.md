# CLAUDE.md: Hospital Readmission Prediction

Instructions for working on this project. Follow them for every code change.

## Project context

- **Goal:** predict 30-day readmission for diabetic patients (`readmit_30 = 1` if `readmitted == '<30'`).
- **Data:** UCI Diabetes 130-US Hospitals (`hospital_readmission_dataset/diabetic_data.csv`). Column definitions are in `data_dictionary.xlsx`.
- **Notebooks** (run in order):
  - `01_data_preparation.ipynb`: data setup, LACE, engineered features, column clean-up, train/test split; saves results to `processed_data/`
  - `02_modelling.ipynb`: preprocessing pipeline, baselines, training, tuning (training data only)
  - `03_evaluation.ipynb`: one-time test-set evaluation and interpretation
- **Documentation:** `README.md` (rules, logic and rationale) and this file (how to work).
- **Doctor-facing app:** `app/` (Streamlit). UI rules are in `app/CLAUDE.md`: follow them for any change to the page.
- **Indicators:** modified LACE index + engineered features (see README).

## Standard model-building flow

Work through these stages in order. Don't skip ahead (e.g. don't tune models before baselines exist), and put new code in the stage it belongs to.

| # | Stage | What happens | Where |
|---|---|---|---|
| 1 | Problem definition | Target, positive class, evaluation metrics | README |
| 2 | Data understanding | Column meanings, missing values, distributions, target balance | 01 (top) |
| 3 | Data setup (pre-split) | Loading, row exclusions, target creation | 01 Part 1 |
| 4 | Feature engineering (pre-split) | Row-by-row features with fixed rules only (LACE, Charlson, flags, counts, ratios) | 01 Parts 2–3 |
| 5 | Column clean-up (pre-split) | Drop IDs, target, leakage columns, unusable columns; set data types | 01 Part 4 |
| 6 | Train/test split | Grouped by `patient_nbr`, stratified on `readmit_30`, 80/20, `random_state=42` | 01 Part 5 |
| 7 | Preprocessing pipeline (post-split) | Imputation, rare-category grouping, encoding, scaling, skew handling, data-driven cut-offs: inside a scikit-learn `Pipeline` / `ColumnTransformer`, fitted on train only | 02 |
| 8 | Baselines | Majority class, LACE-only (`lace_high_risk` / `lace`), then a simple model (logistic regression) | 02 |
| 9 | Model training | Candidate models with grouped cross-validation (`StratifiedGroupKFold` on `groups_train`) | 02 |
| 10 | Tuning | Hyperparameter search inside grouped CV on the training set only | 02 |
| 11 | Imbalance and threshold | `class_weight` or resampling **within** training folds only; choose the decision threshold on validation data, not test | 02 |
| 12 | Final evaluation | Evaluate the chosen model on the test set **once**: AUC, PR-AUC, recall, precision, F1, confusion matrix, calibration. Compare with the baselines | 03 |
| 13 | Interpretation | Feature importance / SHAP, clinical sense-check of top features | 03 |
| 14 | Documentation | README updated (see rule below) | README |

## Data leakage rules (never break these)

- **Pre-split steps may only use fixed, row-by-row rules.** Anything that learns from the data (means, modes, category frequencies, scalers, encoders, chosen thresholds, feature selection) goes after the split and is fitted on the training set only.
- **Never use the test set** for imputation, encoding, scaling, resampling, feature selection, tuning or threshold choice. Touch it only in stage 12.
- **Keep patients separate.** All encounters of a patient stay on one side of the split, and cross-validation must also be grouped by `patient_nbr`.
- **Never use `readmitted`, `readmit_30` or anything derived from them as a feature.**
- Resampling (SMOTE, undersampling) is applied to training folds only, never to validation or test data.

## Working conventions

- Never edit or overwrite the raw files in `hospital_readmission_dataset/`.
- `02_modelling.ipynb` must never load the test set; only `03_evaluation.ipynb` does.
- After changing `01_data_preparation.ipynb`, re-run it so `processed_data/` is up to date before running 02/03.
- Keep `df` as the full table with every column; model features live in `X` / `X_train` / `X_test`.
- Use `random_state=42` everywhere randomness is involved.
- Give each step its own markdown heading and cell, in the existing Part structure of the right notebook.
- Add short comments that explain *why*, not only *what*.
- After any change, run the affected notebook(s) top to bottom and check that it still works and the numbers make sense (row counts, target rate, no patient overlap).
- If a step needs a judgement call (e.g. which rows to drop, which threshold to use), ask the user before deciding.

## README update rule

**When a code change affects the rules or logic, update `README.md` in the same piece of work.** That includes:
- data loading, row exclusions, imputation or filling rules
- target definition
- feature definitions, formulas, cut-offs or ICD-9 mappings
- column drops or data-type changes
- the split method
- preprocessing pipeline steps
- model choice, metrics or thresholds

Changes that don't alter the rules or logic (renaming variables, reordering cells, comments, formatting) do **not** need a README update.

When updating the README:
- Update the matching section **and** add a line to the Changelog (date + what changed).
- Use **tables**.
- Give the **rationale** for each step or feature in plain language.
- For engineered features, list the **dataset columns used**.
- Don't explain the code, and don't add a status column.
