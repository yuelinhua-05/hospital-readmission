# Hospital Readmission Prediction: Diabetes 130-US Hospitals

Predicting whether a diabetic patient is **readmitted within 30 days**, using the LACE index and engineered features as indicators.

**Data:** [UCI #296: Diabetes 130-US Hospitals (1999–2008)](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008), 101,766 encounters × 50 columns. Column definitions are in `data_dictionary.xlsx`.

---

## Notebooks

| Notebook | What it does |
|---|---|
| `01_data_preparation.ipynb` | Data setup, LACE, engineered features, column clean-up, train/test split; saves the split data to `processed_data/` |
| `02_modelling.ipynb` | Preprocessing pipeline, baselines, model training and tuning (training data only) |
| `03_evaluation.ipynb` | One-time evaluation on the test set and interpretation |

Run them in order. Re-run `01` whenever the preparation logic changes.

### Getting started

| Step | Command | Why |
|---|---|---|
| 1. Install packages | `pip install -r app/requirements.txt shap matplotlib jupyter` | The app's packages plus those the notebooks use for plots and SHAP |
| 2. Build the split data | Run `01_data_preparation.ipynb` | The train/test files (`processed_data/*.pkl`) are not in the repository because they are large; notebook 01 rebuilds them exactly (`random_state=42`) |
| 3. (Optional) Retrain and evaluate | Run `02_modelling.ipynb`, then `03_evaluation.ipynb` | The trained model, calibration and test results are already in `processed_data/`, so this is only needed after a change |
| 4. Run the app | `streamlit run app/app.py` | Opens the doctor-facing page at http://localhost:8501 |

### Project structure

| Path | Contents |
|---|---|
| `hospital_readmission_dataset/` | Raw UCI data (`diabetic_data.csv`, `IDS_mapping.csv`), never edited. Licensed CC BY 4.0 (Strack et al., 2014) |
| `data_dictionary.xlsx` | Column definitions |
| `01_…`, `02_…`, `03_….ipynb` | The modelling workflow (above) |
| `processed_data/` | Trained models, calibration, cross-validation and test results (split data rebuilt by `01`) |
| `figures/` | ROC/PR curves, calibration and SHAP plots |
| `app/` | Streamlit app, its feature rules and tests (see §10) |
| `experiments/` | Record of the model search that produced the current model |
| `.streamlit/config.toml` | App theme (band colours) |

---

## 1. Data setup

| Step | Rationale |
|---|---|
| Treat only `?` as missing; keep "None" in glucose and HbA1c results as "not tested" | "None" means the test wasn't taken, which is useful information and not missing data |
| Remove patients who died or went to hospice (2,423 rows) | They cannot be readmitted, so they would bias the model |
| Fill unknown gender (3 rows) by randomly assigning Male/Female in proportion to the known split (fixed seed) | Keeps the rows instead of dropping them, without shifting the overall gender balance |
| Target: readmitted within 30 days (yes/no) | LACE was built to predict 30-day readmission, and 30 days is the standard hospital quality measure. Only ~11% are positive, so evaluate with AUC and recall rather than accuracy |

---

## 2. LACE index (modified)

Original: van Walraven et al. (2010). Total 0–19; **≥10 = high risk**.

| Factor | Points | Rationale |
|---|---|---|
| **L**ength of stay | 1 d → 1 · 2 → 2 · 3 → 3 · 4–6 → 4 · 7–13 → 5 · ≥14 → 7 | Longer stays point to sicker patients and more complicated recovery after discharge |
| **A**cuity (emergency admission) | 3 | Unplanned admissions mean the condition wasn't controlled before the stay |
| **C**omorbidity (Charlson score) | 0 → 0 · 1 → 1 · 2 → 2 · 3 → 3 · ≥4 → 5 | More chronic conditions mean more ways for the patient to deteriorate after going home |
| **E**mergency visits (prior year) | 0 → 0 · 1 → 1 · 2 → 2 · 3 → 3 · ≥4 → 4 | Frequent emergency visits show the patient's condition is unstable and they rely on acute care |

**Deviations from the original:** emergency visits cover 12 months instead of 6; only 3 diagnoses per encounter, so comorbidity is undercounted.

### Charlson comorbidity weights (for the C factor)

| Weight | Condition | ICD-9 codes |
|---|---|---|
| 1 | Heart attack | 410, 412 |
| 1 | Heart failure | 428 |
| 1 | Peripheral vascular disease | 440, 441, 443.9 |
| 1 | Stroke / cerebrovascular disease | 430–438 |
| 1 | Dementia | 290, 294.1, 331.2 |
| 1 | Chronic lung disease | 490–505 |
| 1 | Rheumatic disease | 710, 714, 725 |
| 1 | Peptic ulcer | 531–534 |
| 1 | Mild liver disease | 570, 571, 573 |
| 1 | Diabetes without complications | 250.0–250.3, 250.8–250.9 |
| 2 | Diabetes with complications | 250.4–250.7 |
| 2 | Paralysis (hemiplegia/paraplegia) | 342, 343, 344.1 |
| 2 | Kidney disease | 403, 404, 582, 583, 585, 586, 588 |
| 2 | Cancer (excluding skin) | 140–172, 174–195, 200–208 |
| 3 | Moderate/severe liver disease | 456.0–456.2, 572.2–572.8 |
| 6 | Metastatic cancer | 196–199 |
| 6 | HIV/AIDS | 042–044 |

Each condition counts once per encounter; if both a mild and a severe version are present (e.g. diabetes, liver disease, cancer), count only the higher weight. Codes follow the Deyo/Quan ICD-9 mapping; verify against Quan et al. (2005).

---

## 3. Engineered features

| Feature | Columns used | Rationale |
|---|---|---|
| Total prior visits (outpatient + emergency + inpatient) | `number_outpatient`, `number_emergency`, `number_inpatient` | Total healthcare use in the past year; heavy users are more likely to come back |
| Primary diagnosis group (circulatory, respiratory, diabetes, etc.) | `diag_1` | Hundreds of diagnosis codes are too many to use directly; grouping keeps the clinical meaning |
| Diabetes as primary diagnosis | `diag_1` | Whether diabetes was the main reason for admission or a background condition |
| Diabetes complication type | `diag_1`, `diag_2`, `diag_3` | Complicated diabetes means more severe disease and harder management after discharge |
| Heart failure, kidney disease, COPD flags | `diag_1`, `diag_2`, `diag_3` | These three are among the conditions most strongly linked to readmission |
| Number of diabetes medications | The 23 medication columns (`metformin` … `metformin-pioglitazone`) | More diabetes drugs means more complex disease and a harder regimen to follow |
| Number of dose changes | The 23 medication columns (`metformin` … `metformin-pioglitazone`) | Dose changes during the stay show unstable blood-sugar control |
| On insulin / insulin increased | `insulin` | Insulin use and escalation mark more advanced diabetes |
| Medications and lab tests per day | `num_medications`, `num_lab_procedures`, `time_in_hospital` | Intensity of care per day, so short, intense stays are separated from long, mild ones |
| Elderly flags (70+, 80+) | `age` | Older patients are frailer and recover more slowly. Age is in 10-year bands, so 70+ is the closest cut-off to 65 |

### Patient history (earlier encounters)

Built only from the same patient's **earlier** encounters in the dataset, put in time order by `encounter_id`. Nothing from later visits is used, and no earlier visit's readmission outcome is used. `encounter_id` only sets the order; it is never a feature. On a patient's first encounter, the counts are 0, the previous discharge destination is "None", and the other "previous" values are blank. About 70% of encounters are first encounters.

| Feature | Columns used | Rationale |
|---|---|---|
| Number of earlier encounters | `patient_nbr`, `encounter_id` | Repeat diabetic admissions mark a high-use patient |
| Previous length of stay | `time_in_hospital` | A long last stay means recent serious illness |
| Total earlier days in hospital | `time_in_hospital` | Overall recent time spent in hospital |
| Earlier emergency admissions | `admission_type_id` | Repeated unplanned admissions mean the disease is unstable |
| Change in number of medications since the previous encounter | `num_medications` | A growing medication load suggests the disease is getting worse |
| Change in prior-year inpatient visits since the previous encounter | `number_inpatient` | Admissions elsewhere since the last visit show an accelerating pattern. The strongest of the history features |
| Previous Charlson score, and change since then | `diag_1`, `diag_2`, `diag_3` (via Charlson) | Comorbidity burden last time, and new conditions since |
| Previous discharge destination | `discharge_disposition_id` | Where the patient went last time (home, nursing facility, left against advice…) |
| Same primary diagnosis as the previous encounter | `diag_1` (3-digit code) | The same main problem coming back suggests it wasn't resolved |
| Primary diagnosis seen on any earlier encounter | `diag_1` (3-digit code) | A recurring main problem, even if not at the very last visit |
| On insulin at the previous encounter | `insulin` | Insulin use marks more advanced diabetes |

---

## 4. Column clean-up (before split)

| Columns removed from features | Rationale |
|---|---|
| `encounter_id`, `patient_nbr` | IDs, not patient information (`patient_nbr` kept aside for the split) |
| `readmitted`, `readmit_30` | The target itself; keeping it would leak the answer |
| `weight` | 97% missing |
| `diag_1`, `diag_2`, `diag_3` | 700+ codes each; already captured by diagnosis group, Charlson and comorbidity flags |
| 12 medication columns that are ≥ 99.9% "No" (e.g. `examide`, `citoglipton`, `troglitazone`) | Same value for almost everyone, so they can't help predict |
| `lace_L`, `lace_A`, `lace_C`, `lace_E`, `lace_high_risk` | Near-duplicates of their raw columns and the total `lace` score |

| Other change | Rationale |
|---|---|
| `admission_type_id`, `discharge_disposition_id`, `admission_source_id` treated as categories | They are labels, not amounts (code 6 isn't "more" than code 3) |

Result: 60 features (48 encounter features + 12 patient-history features).

## 5. Train/test split

| Choice | Rationale |
|---|---|
| 80% train / 20% test | Standard split; leaves 19,870 encounters to test on |
| Grouped by `patient_nbr` | All visits of one patient stay on the same side, so the model is never tested on a patient it has seen (checked: 0 overlap) |
| Stratified on the target | Train and test keep the same readmission rate (11.4% in both) |
| Fixed random seed (42) | Same split every run |

---

## 6. Preprocessing (after split, `02_modelling.ipynb`)

All steps are learned from the training folds only and re-fitted inside each cross-validation fold.

| Step | Columns | Logistic regression | XGBoost | Rationale |
|---|---|---|---|---|
| Fill missing with "Unknown" | `race`, `medical_specialty`, `payer_code` | ✅ | ✅ | Up to 49% missing; "missing" may itself carry meaning |
| Group rare categories (< 0.2% of training rows) | All categorical columns | ✅ | ❌ | Avoids near-empty columns for logistic regression. The 0.2% cut-off (was 1%) keeps small but informative discharge, admission-source and specialty codes, and scored better in every model tested. Tuned XGBoost did best with every category kept |
| One-hot encoding | Categorical columns incl. `A1Cresult`, `max_glu_serum`, medications, ID codes, previous discharge destination | ✅ | ❌ | No natural order; logistic regression needs one 0/1 column per category |
| Native category handling (categories → codes, marked as categorical) | Same categorical columns | ❌ | ✅ | XGBoost can split on categories directly, so one-hot isn't needed; fewer columns and similar categories can be grouped in one split. Unseen categories are treated as missing |
| Ordered encoding (0–9) | `age` | ✅ | ✅ | Age bands have a natural order |
| Log transform, plus a scaled raw copy | `number_outpatient`, `number_emergency`, `number_inpatient`, `labs_per_day`, `meds_per_day`, number of earlier encounters, total earlier days in hospital, earlier emergency admissions | ✅ | ❌ | Very skewed counts. The log stops a few extreme patients dominating a linear model; the raw copy keeps the extra risk of very frequent users (raised PR-AUC in testing) |
| Blank "previous encounter" values → 0 | The 7 history features about the previous encounter | ✅ | ❌ | A first encounter has no previous visit; "number of earlier encounters = 0" tells the model why the value is 0. XGBoost handles blanks itself |
| Scaling | All numeric columns | ✅ | ❌ | Puts features on the same scale for a linear model; trees don't need it |
| Drop `diabetesMed` | | ✅ | ✅ | Identical to `n_diabetes_meds > 0` |
| Drop `total_prior_visits`, `on_insulin`, `insulin_up` | | ✅ | ❌ | Repeat information already in other columns; distorts linear model weights |

## 7. Models and tuning

| Item | Choice | Rationale |
|---|---|---|
| Baselines | Majority class; LACE score only | Shows whether the models beat what is already used clinically |
| Model 1 | Logistic regression | Explainable: clear direction and size of each factor's effect |
| Model 2 | XGBoost | Usually the strongest model for table data; explained with SHAP |
| XGBoost encoding check | Native categories vs one-hot, both with default settings (CV AUC 0.685 vs 0.683) | Native is at least as good and simpler, so it is used; one-hot kept in the notebook as a comparison row |
| Class imbalance | Logistic regression: `class_weight='balanced'`. XGBoost default: `scale_pos_weight` ≈ 7.8. Tuned XGBoost: the square root of that (≈ 2.8) | Only ~11.4% positive. Testing showed the full weight doesn't improve AUC or PR-AUC; a milder weight works as well and keeps raw scores closer to real chances. Resampling (SMOTE, under- or oversampling) was tested and was equal or worse |
| Validation | 5-fold cross-validation grouped by patient, stratified on target | Fair comparison on the same folds; no patient in both training and validation |
| Metrics | ROC-AUC (main), PR-AUC | AUC measures ranking; PR-AUC focuses on finding the rare readmitted patients |
| Tuning: logistic regression | Grid search over regularisation strength `C` | The only setting that matters much |
| Tuning: XGBoost | Optuna search (35 trials, 3 patient-grouped inner folds, training data only; run in `experiments/`) over tree depth, learning rate, sampling, regularisation and category handling. Number of trees then chosen in the notebook by early stopping on a patient-grouped 15% slice of the training data, × 1.15 for the final fit on all training data (545 trees) | Smarter search than random sampling. Repeating the whole search inside each CV fold gave the same AUC (0.692), so the CV score isn't inflated by tuning |
| Final model choice | Tuned version kept only if its CV AUC beats the default settings | Tuning doesn't always help |
| Other models tested (`experiments/`) | CatBoost, HistGradientBoosting, random forest, extra trees, neural network, spline logistic regression, ensembles | None beat tuned XGBoost by a meaningful margin. CatBoost tied, and averaging it with XGBoost added only ~0.001 AUC, so the simpler single model with per-patient SHAP reasons was kept |

## 8. Decision threshold

| Item | Choice | Rationale |
|---|---|---|
| Threshold | The probability cut-off that maximises F1, chosen on out-of-fold predictions from the training set | Balances precision and recall; never chosen on the test set |

### Calibrated % and risk bands (XGBoost, `02_modelling.ipynb` Part 7)

| Item | Choice | Rationale |
|---|---|---|
| Calibration | Platt scaling: a logistic regression on the log-odds of XGBoost's out-of-fold training scores; saved as an intercept and slope in `calibration.json` | Class weights push XGBoost's scores up (average ≈ 0.24 vs 11% actually readmitted), so the raw score isn't a real chance. Calibration turns it into one without changing the order of patients, so AUC and reasons stay the same. Fitted on training data only |
| Low band | Calibrated chance < 8% | Clearly below the 11% average |
| Medium band | 8% to < 15% | Around the average |
| High band | ≥ 15% | Close to the F1 threshold above (≈ 15.6% after calibration), so the flag's tested results roughly apply to "High". Cut-offs agreed with the project owner |

---

## 9. Evaluation (test set, `03_evaluation.ipynb`)

| Step | What is done | Rationale |
|---|---|---|
| One-time test | Saved models run once on the unseen test set; nothing re-trained or re-tuned | Gives an honest estimate of performance on new patients |
| Scores | AUC and PR-AUC for LACE only, logistic regression and XGBoost, next to their CV AUC | Similar test and CV scores show the models generalise rather than memorise |
| Real-world numbers | Confusion matrix at each model's threshold (LACE: clinical cut-off ≥ 10): flagged, caught, missed, false alarms, precision, recall, F1 | Translates scores into what would happen on a ward |
| Charts | ROC and precision-recall curves for all three | Visual comparison against each other and random guessing |
| Logistic regression explanation | Odds ratios (e^weight); for number columns per one standard deviation | Direct, easy-to-read effect of each factor |
| XGBoost explanation | SHAP values calculated by XGBoost itself (`pred_contribs`), drawn with the `shap` library: importance bar chart, summary (beeswarm), one example patient (waterfall) | Shows which features matter, in which direction, and for an individual patient. `shap`'s own XGBoost reader fails with this XGBoost version, so XGBoost's built-in calculation is used |
| Agreement check | Top 10 original columns of each model compared | Factors that both models rank highly are the most trustworthy findings |
| Calibration check | XGBoost's calibrated % vs actual readmission rate in 10 equal groups, Brier score before/after calibration, calibration chart | Shows the % shown to doctors is close to reality on new patients |
| Risk bands | Patients, actual readmission rate and share of all readmissions per band (Low / Medium / High); saved as `test_band_results.csv` | Tells doctors how often each band is actually readmitted; shown in the app |
| Outputs | Result tables in `processed_data/`, charts in `figures/` | Ready for the report |

### Results (test set)

| Model | CV AUC | Test AUC | Test PR-AUC | Recall / precision at threshold |
|---|---|---|---|---|
| LACE only (≥ 10) | 0.574 | 0.572 | 0.139 | 0.13 / 0.16 |
| Logistic regression | 0.677 | 0.665 | 0.208 | 0.43 / 0.21 |
| **XGBoost (final)** | 0.692 | **0.683** | **0.236** | 0.42 / 0.23 |
| *Previous XGBoost (48 features, before 2026-12-16)* | *0.678* | *0.673* | *0.218* | *0.43 / 0.21* |

| Risk band (test set) | Share of patients | Actually readmitted | Share of all readmissions |
|---|---|---|---|
| Low (< 8%) | 41.5% | 5.8% | 21.0% |
| Medium (8–15%) | 35.7% | 11.1% | 34.9% |
| High (≥ 15%) | 22.8% | 22.0% | 44.1% |

About 0.68–0.70 AUC is close to the limit for this dataset, which has no lab values, vital signs or social factors. Bigger gains would need new kinds of data rather than more model tuning.

---

## 10. Doctor-facing app (`app/`)

Run from the project folder: `streamlit run app/app.py` (packages in `app/requirements.txt`).

| Part | What it does | Rationale |
|---|---|---|
| Input | Doctor enters the raw encounter (number boxes accept digits only, plus a decimal point for HbA1c; no value can be negative and there is no upper limit; the minimum is 1 for length of stay, total diagnoses and, if there were earlier admissions, their number and total days): age, gender, race, admission type/source, discharge destination, specialty, length of stay, counts, ICD-9 codes, prior-year visits, earlier admissions, HbA1c, glucose, diabetes medications | Doctors know clinical facts, not engineered scores; LACE, Charlson, diagnosis group and flags are calculated for them |
| Measured values | Age (years), HbA1c (%) and max serum glucose (mg/dL) are typed as numbers and converted to the dataset's bands: age → 10-year band (90+ → 90–100); HbA1c: 7% or below = Norm, above 7% up to 8% = >7, above 8% = >8; glucose: 200 or below = Norm, above 200 up to 300 = >200, above 300 = >300. A blank HbA1c or glucose = not tested (`None`). | Doctors know the measured number, not the dataset's band; converting it removes a step and avoids picking the wrong band. The model only saw bands, so the exact number adds nothing beyond its band. Bands follow the dataset documentation (Strack et al., 2014) |
| Earlier admissions | One required question, "Earlier admissions on record" (No, first admission / Yes). The details appear only when Yes is chosen, and only then are they used and required: number of earlier admissions, total days in hospital over them, how many were emergency admissions; and for the previous (most recent earlier) stay: length of stay, medications given, inpatient admissions in the year before it, discharge destination, on insulin (yes/no) and its ICD-9 codes (primary required, two more optional, collapsed). One optional question, "Primary diagnosis seen before", covers older admissions; it is answered automatically when today's primary diagnosis has the same 3-digit code as the previous stay's, and blank counts as No. "No" gives the first-admission values (0 earlier admissions, 0 days, 0 emergency admissions, not seen before, no previous discharge, the rest blank) | These are the smallest set of facts a doctor can look up in the record that the 12 history features need. The app works out the rest the same way as notebook 01: the change in medications and in past-year inpatient admissions since the previous stay, the previous Charlson score (from the previous ICD-9 codes) and its change, and whether the primary diagnosis repeats. Details stay hidden unless Yes is chosen, because most patients are on their first admission. A clear Yes/No is required, so a returning patient is never treated as a first admission by accident |
| Earlier-admission checks | Warnings (the result is still shown) when more emergency admissions than admissions are entered, when the total earlier days are fewer than the previous stay, or when a previous ICD-9 code looks invalid. Details typed before switching to "No, first admission" are hidden and ignored | Catches typing mistakes without blocking the prediction |
| Feature rules | `app/features.py` repeats the fixed rules of notebook 01 (Parts 2–4, including the patient-history rules); `app/check_features.py` confirms all 60 columns match the saved data exactly, feeding every encounter's earlier encounters from the raw data as the doctor's answers | The app must give the model exactly what it was trained on |
| Predict button | All inputs sit in one form; nothing is calculated until the doctor clicks **Predict readmission risk** | The doctor finishes entering the patient first, then gets one clear answer |
| Prediction | Final XGBoost pipeline from `02_modelling.ipynb`, turned into a % chance with the saved calibration | A real % is what doctors expect; the raw score is not one |
| Risk band | Low < 8%, Medium 8–15%, High ≥ 15% (from `calibration.json`), shown with colour, icon, words and a band scale | Gives a quick reading of the %; colour is never the only signal |
| Percentile and average | "Higher risk than X% of training patients", and the average 30-day readmission rate of the training data (read from the saved data, not typed in) | Puts the % in context, and stays correct when the data or model change |
| Reasons | Per-patient SHAP values from XGBoost itself; related columns added together (age bands, insulin, primary diagnosis; previous Charlson score + its change; "same primary diagnosis as previous stay" + "seen at any earlier admission"). For a first admission all 12 earlier-admission columns are added into one reason, "Earlier admissions on record: None (first admission)"; for a returning patient each shows on its own with the form's wording (e.g. "Previously discharged to: Skilled nursing facility (SNF)", "Inpatient admissions vs previous stay: 1 more", "Charlson score at previous stay: 2 (now 3)"); top 3 raising and top 3 lowering risk; race and insurance are left out of these top lists (they still count in the % and appear in the full factor list) | Explains the exact model that made the decision, not a different one. SHAP values add up exactly, so grouped reasons lose nothing. On a first admission the earlier-admission columns all say the same thing, so one reason avoids a list of "no previous stay" items. Calibration keeps the order of patients, so the reasons still hold. Race and insurance aren't something a doctor can act on, and listing them as a top reason looks like a clinical judgement about the patient |
| Trust note | Actual readmission rate per band on the test set (`test_band_results.csv`), and that reasons are patterns, not causes | Doctors see how much weight each band deserves |
| Excluded options | Death and hospice discharges are not offered | The model was never trained on them |
| Downloadable report | After Predict, **Download report** gives a Word file of the result: % and band with its meaning, the natural-frequency sentence, top reasons each way plus every factor that moved the estimate, the actual readmission rate per band in testing (straight after the result), and the details entered (plain language, units). Built from the same saved result as the page, in memory only | Doctors can file or print the result with the patient's notes; it can't disagree with the screen, and patient details are never stored on the server |
| Pages | Two pages in the top bar: **Patient records** (default) and **Quick check** (the one-admission form above, no file). Typed values survive switching between them | The main job is a patient whose earlier visits are on file; Quick check stays for one-off questions |
| Patient records: opening a file | The doctor uploads an Excel file of a patient's visits (one row per admission; a blank template with the expected columns can be downloaded). The file is read, checked and scored once, in memory. A file with one patient opens that patient straight away; a file with several opens a list with search by record number | Most files hold one patient's history, so the fastest path skips the list. Nothing is written to disk |
| Patient records: new visit | The patient screen opens on a **New visit** form (same fields as Quick check) with the admission date set to today and Gender, Race and Insurance copied from the last visit in the file (user's decision); every clinical field starts empty. There is no earlier-admissions question: the 12 history features come from the patient's earlier visits in the file, with the same rules as notebook 01. **Predict readmission risk** adds the visit for this session and shows its % chance, band, trust note and reasons; the form then empties for another visit | Upload + one form + one click to a result. The earlier visits are already in the file, so typing them again would be slow and error-prone. Carrying over only demographics saves typing without pre-filling any clinical value |
| Patient records: earlier visits | An **Earlier visits** tab lists every visit (newest first) with its risk, band, earlier visits used and any note, plus a small chart of risk over visits. A visit can be edited (**Save changes**) or deleted (asks first); the patient's later visits are re-scored straight away. Visits that need fixing block the new visit's Predict until fixed, because its risk uses them. Death/hospice visits are kept but never scored and never counted as earlier visits | Lets the doctor correct a wrong value in the file without leaving the app; the model was never trained on death/hospice stays (notebook 01 drops them before building the history) |
| Patient records: downloads | **Download report** (Word, as above, with the record number, visit number, admission date and earlier visits used; the record number is in the file name, user's decision). **Download updated file** (optional) gives the visits back as Excel, including those added or edited, so they are used next time | Nothing is saved by the app; the doctor keeps the file |

### Patient records (uploaded visits)

The doctor can open an Excel file of a patient's earlier visits. The app checks every row, puts each patient's visits in time order and works out the risk at every admission. Each visit's risk uses that patient's **earlier visits in the file**, through the same 12 patient-history features as notebook 01. A new visit typed in is added the same way. Nothing is saved by the app; the updated file can be downloaded.

**Template columns (Visits sheet, one row per admission)**

| Column | Required | Accepted values | Dataset column(s) | Rationale |
|---|---|---|---|---|
| Record number (MRN) | Yes | Text; leading zeros kept (a number like 4521.0 becomes "4521") | patient_nbr | Identifies the patient, so earlier visits can be found |
| Admission date | Yes | Excel date or YYYY-MM-DD text | (order only) | Puts visits in time order; no day/month guessing, so dates are never misread |
| Visit ID | No | Any text or number | encounter_id | Orders two admissions on the same day |
| Age (years) | Yes | Whole number, 0 or more | age (turned into its 10-year band) | Doctors know the age, the model uses the band |
| Gender | Yes | Female / Male | gender | The model was trained on these two only |
| Race, Insurance, Admitting specialty | No | Dataset spelling, plain label or (insurance) code; blank = unknown | race, payer_code, medical_specialty | Same meaning as blank in the dataset |
| Admission type, Admitted from, Discharged to | Yes | Code or label from the Codes sheet | admission_type_id, admission_source_id, discharge_disposition_id | Same codes as the dataset; labels are easier to fill in |
| Length of stay (days) | Yes | Whole number, 1 or more | time_in_hospital | Per-day rates divide by it |
| Medications given, Lab tests, Procedures | Yes | Whole number, 0 or more | num_medications, num_lab_procedures, num_procedures | Counts used by the model |
| Primary / Secondary / Additional diagnosis (ICD-9) | Primary only | ICD-9 code | diag_1, diag_2, diag_3 | Written in the dataset's form (no leading or trailing zeros), because Excel turns "428" into 428.0 and "008" into 8 |
| Total diagnoses | Yes | Whole number, 1 or more | number_diagnoses | A primary diagnosis is required |
| Inpatient admissions / Emergency visits / Outpatient visits, past year | Yes | Whole number, 0 or more | number_inpatient, number_emergency, number_outpatient | Typed per visit, as recorded at that admission |
| HbA1c (%), Max glucose (mg/dL) | No | Number; blank = not tested | A1Cresult, max_glu_serum (turned into their bands) | Doctors know the value, the model uses the band |
| Insulin, Metformin | Yes | Not prescribed / Steady dose / Dose increased / Dose decreased (or No/Steady/Up/Down) | insulin, metformin | Most common diabetes medicines |
| Medication changed | Yes | Yes / No | change | Same meaning as the dataset |
| 21 other diabetes medicines | No | As Insulin; blank = not prescribed | the other medicine columns | Rarely prescribed, so blank is the usual value |

Column names may differ in case, spaces and punctuation, and the raw dataset names (e.g. time_in_hospital, diag_1, patient_nbr) are also accepted. Other columns are ignored; risk or outcome columns are never read.

**Visit order and earlier visits**

| Rule | Rationale |
|---|---|
| Each patient's visits are ordered by admission date, then Visit ID (compared as numbers when all of that patient's Visit IDs are numbers), then their order in the file | Same idea as notebook 01, which orders a patient's encounters by encounter_id |
| The earlier-admission features of a visit come only from that patient's earlier visits in the file, with the notebook-01 rules | The model learnt these features from a patient's earlier encounters; the file holds those encounters |
| A visit's risk only uses visits before it | A later visit can't be known at the time of an earlier admission |
| Every add, edit or delete recomputes the whole patient | Changing one visit changes the earlier-visit features of every later visit |
| The first visit in the file counts as a first admission | The app doesn't ask for history outside the file |

**Death and hospice discharges**

| Rule | Rationale |
|---|---|
| Visits discharged to death or hospice (codes 11, 13, 14, 19, 20, 21) are kept in the file and the download, but not scored | The model wasn't trained on them: notebook 01 removes them |
| They are not counted as earlier visits for later admissions | Notebook 01 removes them before building the patient history, so later visits must not see them either |

**Upload checks**

| Level | When | What happens |
|---|---|---|
| File problem | Not an .xlsx file (an .xls must be saved as .xlsx), unreadable, no column names, a required column missing, or no data rows | Nothing is loaded; the message says what to fix |
| Row not loaded | Record number blank; admission date blank or not readable; exact copy of an earlier row | Listed with its Excel row number; the first copy of a duplicate is kept |
| Needs fixing | A required value is blank, not a number, below its minimum or not a known option; gender not Female/Male | Loaded but not scored; the patient's later visits wait, because their risk uses this visit. It can be fixed in the file or with Edit |
| Warning | Unknown race, specialty or insurance (counted as unknown); HbA1c or glucose not a number (counted as not tested); ICD-9 code that doesn't look valid; two visits on the same date; age lower than at an earlier visit; admission date in the future | Scored and listed, so the doctor can check it |
| Note | Death or hospice discharge; columns that were ignored | Kept and listed |

The check (`app/check_records.py`) proves that visits read from a file give exactly notebook 01's 60 features (columns, order, data types, values) and the same risk as typing one visit in. That holds for 99,297 scored visits, 29,331 of them returning-patient visits, including an Excel round trip of every test-set patient.

---

## Changelog

| Date | Change |
|---|---|
| 2026-12-06 | Loaded raw data; missing-value summary |
| 2026-12-08 | Created README with LACE and engineered-feature plan |
| 2026-12-08 | Fixed data loading; added pre-split cleaning, target, Charlson, LACE, diagnosis features, counts and ratios to `data_cleaning.ipynb` |
| 2026-12-08 | Unknown gender now filled randomly by the known gender distribution instead of dropped |
| 2026-12-08 | Restructured notebook into Data setup / LACE / Engineered features; added column clean-up and patient-grouped train/test split |
| 2026-12-08 | Split work into three notebooks (01 preparation, 02 modelling, 03 evaluation); 01 now saves the split data to `processed_data/` |
| 2026-12-09 | Added modelling notebook: preprocessing pipelines, LACE and majority baselines, logistic regression and XGBoost with grouped CV, tuning, F1 threshold, saved models |
| 2026-12-10 | XGBoost switched from one-hot to native category handling; one-hot version kept as a comparison |
| 2026-12-14 | Simplified `02_modelling.ipynb` for readability (no logic change); added `03_evaluation.ipynb`: test-set scores, confusion matrices, ROC/PR curves, odds ratios, SHAP, model agreement |
| 2026-12-15 | Added doctor-facing Streamlit app (`app/`): raw encounter input, XGBoost prediction at the saved threshold, per-patient SHAP reasons |
| 2026-12-15 | Added calibration (Platt scaling on out-of-fold training scores) and Low / Medium / High risk bands (8% / 15%) to `02_modelling.ipynb`; calibration and band check on the test set in `03_evaluation.ipynb`; app now uses a Predict button and shows the calibrated % with its band |
| 2026-12-15 | App: age, HbA1c and max serum glucose are entered as numbers and converted to the dataset's bands in `app/features.py`; blank HbA1c / glucose = not tested |
| 2026-12-15 | App: added a **Download report** button (Word document with the result, reasons, details entered and trust note, built in memory from the same saved result as the page); `python-docx` added to `app/requirements.txt` |
| 2026-12-15 | App: race and insurance no longer listed as top reasons (still in the % and the full factor list); report shows "How much to trust this" straight after the result; disclaimer moved to the report footer |
| 2026-12-16 | Model search with parallel experiments on training data only (features, cleaning, model families, ensembles; record in `experiments/`). Adopted: 12 patient-history features from earlier encounters in `01` (48 → 60 features); rare-category grouping at 0.2% for logistic regression and none for XGBoost (was 1% for both); raw + log copies of skewed counts for logistic regression; XGBoost re-tuned (Optuna settings, sqrt class weight, trees by grouped early stopping); calibration, F1 threshold and risk-band results re-fitted. Test AUC 0.673 → 0.683, PR-AUC 0.218 → 0.236 |
| 2026-12-16 | App: removed **Load example patient** (the app is for entering new patients); the app no longer reads test-set data |
| 2026-12-16 | README corrected to match the data: removed four engineered features that were listed but never built (frequent user flag, HbA1c tested × medication changed, polypharmacy flag, discharge destination group); test-set size and readmission rates in the split section corrected |
| 2026-12-16 | App: earlier-admission details appear only when "Yes" is chosen (no longer an always-visible collapsed panel); number boxes accept digits only (no "e", "+" or "-"; one decimal point for HbA1c) |
| 2026-12-16 | App: number boxes no longer have upper limits; values can't be negative (minimum 0, or 1 where 0 is impossible); very large values still predict (age 90+ uses the oldest age band, stays of 14+ days the top LACE length-of-stay score) |
| 2026-12-16 | Patient records: upload an Excel file of visits; each visit's risk uses the patient's earlier visits in the file (notebook-01 history rules); death/hospice visits kept but not scored or counted; upload checks in four levels; ICD-9 codes normalised to the dataset's form (also in Quick check) |
| 2026-12-16 | App: new default page **Patient records**: upload an Excel file of a patient's earlier visits, fill in the new visit, Predict; its risk uses the earlier visits (same history rules as notebook 01). Earlier visits can be edited or deleted; optional updated-file download. The one-admission form is now the **Quick check** page; ICD-9 codes are normalised to the dataset's format on both pages |
| 2026-12-17 | App (Patient records, Quick check): the same visit can't be added twice (a double-clicked Predict adds it once; an exact copy shows a one-line warning); typed values are kept when switching tabs or pages and are always the values predicted; .xls and .csv files get a "save as .xlsx" message; warnings about a visit are folded into the status line; a needs-fixing visit's edit form names the field to fix |
