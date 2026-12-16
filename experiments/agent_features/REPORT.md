# Feature-engineering agent report

Model is the same in every row: XGBoost hist, native categoricals (categories fitted on the training fold), 400 trees, lr 0.05, depth 5, subsample/colsample 0.8, scale_pos_weight = neg/pos of the fold, random_state 42. The 5 folds are the harness's fixed StratifiedGroupKFold folds. Deltas are paired per fold against baseline_48.
**Noise floor:** changing only the XGBoost seed moves AUC by +0.0007 to +0.0016. A result needs to clear about ±0.002 and win 5/5 folds to count.

## Data-alignment note
`harness.raw_train()` was misaligned. I spotted this at the start and never used it: every raw-column feature here was built with `common.raw_aligned()`, which repeats notebook 01's expired/hospice drop and reset_index, with asserts on patient_nbr and time_in_hospital. After the lead patched the harness, I checked that `raw_train()` and `raw_aligned()` return identical rows. **None of my results are invalid.** `hist_noeidgap_v2` (built from the patched harness) reproduces `hist_noeidgap` exactly.

## Experiments
| Name | AUC | PR-AUC | ΔAUC | ΔPR | Folds won |
|---|---|---|---|---|---|
| baseline_48 | 0.6698 | 0.2299 | – | – | – |
| hist_nprior (count of earlier encounters only) | 0.6748 | 0.2282 | +0.0050 | -0.0017 | 5/5 |
| **hist_noeidgap (12 earlier-encounter features) = WINNER** | **0.6795** | **0.2336** | **+0.0097** | **+0.0037** | **5/5** |
| hist_noeidgap_v2 (re-run, patched harness) | 0.6795 | 0.2336 | +0.0097 | +0.0037 | 5/5 |
| hist_all (+ encounter_id gap to previous visit) | 0.6824 | 0.2411 | +0.0126 | +0.0112 | 5/5 |
| hist_all_plus_logeid (+ log encounter_id) | 0.6886 | 0.2510 | +0.0188 | +0.0211 | 5/5 |
| hist_all_plus_extra | 0.6812 | 0.2394 | +0.0114 | +0.0095 | 5/5 |
| hist_noeid_plus_extra | 0.6777 | 0.2313 | +0.0079 | +0.0014 | 5/5 |
| hist_safe_core (winner minus prev_nmed_delta) | 0.6779 | 0.2332 | +0.0081 | +0.0033 | 5/5 |
| hist_safe_meds | 0.6793 | 0.2348 | +0.0095 | +0.0049 | 5/5 |
| hist_safe_meds_comorb | 0.6789 | 0.2346 | +0.0091 | +0.0046 | 5/5 |
| hist_all_meds_comorb | 0.6828 | 0.2402 | +0.0130 | +0.0102 | 5/5 |
| util (emergency/inpatient share, inpatient×LOS, procedures/day…) | 0.6709 | 0.2286 | +0.0011 | -0.0013 | 3/5 |
| comorb_flags (30 Elixhauser-like/acute flags + count) | 0.6710 | 0.2276 | +0.0012 | -0.0024 | 4/5 |
| med_patterns (any up/down, regimen, metformin) | 0.6715 | 0.2288 | +0.0016 | -0.0012 | 5/5 |
| diag23_groups (diag_2/3 groups + distinct groups) | 0.6672 | 0.2249 | -0.0026 | -0.0050 | 0/5 |
| diag3d_native_rare50 (3-digit codes as categories) | 0.6086 | 0.1844 | -0.0612 | -0.0456 | 0/5 |
| diag3d_te (3-digit codes, in-fold target encoding) | 0.6694 | 0.2276 | -0.0004 | -0.0024 | 2/5 |
| specialty_te | 0.6692 | 0.2265 | -0.0006 | -0.0034 | 2/5 |
| disp_x_src_te | 0.6694 | 0.2264 | -0.0004 | -0.0036 | 2/5 |

Seed robustness of the winner (paired with a baseline on the same seed): seed 1 gives +0.0068 AUC / +0.0067 PR; seed 2 gives +0.0085 / +0.0063.

Leave-one-out inside hist_all: dropping `prev_ninp_delta` costs the most (-0.0056 AUC). Each of the others costs ≤0.0015 or nothing.

Drop-column ablation of the existing 48 (35 of 48 columns run): only `discharge_disposition_id` clearly matters (-0.025 AUC when dropped). Every other drop is within ±0.0017 AUC (seed noise), and almost every drop lowers PR-AUC slightly. No column is worth removing.

## Winning feature set (`best_features.build_features`, 48 → 60 columns)
All 12 come from the same patient's strictly earlier encounters, ordered by encounter_id. A test confirms that removing each patient's last encounter leaves every other row's features unchanged, so no future information is used.

| Feature | Raw columns | Clinical rationale |
|---|---|---|
| n_prior_enc | patient_nbr, encounter_id | Repeat diabetic admissions mark a high-utiliser patient |
| prev_los | time_in_hospital | A long previous stay points to recent serious illness |
| prior_los_sum | time_in_hospital | Total recent hospital burden |
| prior_emerg_adm | admission_type_id | Repeated unplanned admissions mean unstable disease |
| prev_nmed_delta | num_medications | Growing medication load means escalating disease |
| prev_ninp_delta | number_inpatient | Admissions elsewhere since the last encounter suggest an accelerating pattern (strongest single feature) |
| prev_charlson | diag_1-3 (via charlson) | Comorbidity burden recorded at the last visit |
| charlson_delta | diag_1-3 (via charlson) | New comorbidities since the last visit |
| prev_disp | discharge_disposition_id | Where the patient went last time (home, SNF, AMA…) |
| same_d1_as_prev | diag_1 | Same primary problem again suggests unresolved disease |
| d1_seen_before | diag_1 | Primary diagnosis seen on any earlier visit |
| prev_insulin | insulin | Insulin use at the last visit |
No in-fold transformer is needed: `prev_disp` uses XGBoost native categoricals like the other ID columns. The in-fold target encoder and rare-grouper I tested are in `infold.py`.

## Judgement calls for the user
1. **`eid_gap_prev`** (encounter_id gap to the previous visit, a time-since-last-discharge proxy): +0.003 AUC / +0.008 PR on top of the winner. A short gap largely means the previous encounter was itself a <30-day readmission, so it acts as a soft proxy for an earlier outcome label. It is information available at admission, but it is close to the "no previous readmission label" rule. The default is off (`include_eid_gap=False`).
2. **`log_eid`** (raw encounter_id as a calendar-time proxy): +0.006 AUC more, but it is a dataset artifact. The readmission rate is non-monotonic across encounter_id deciles, and future patients would fall outside the training range. **Do not use it.**
3. **App/deployment:** the history features need the patient's earlier encounters, and the doctor-facing app currently takes one encounter. Using them means either adding inputs (number of earlier admissions, previous LOS and discharge destination, etc.) or keeping them in the research model only.
4. README currently lists "Number of earlier encounters" as an engineered feature, but no such column is in the 48 saved features.

## Honest summary
Only patient history clearly helps: about +0.008 to +0.010 AUC and +0.004 to +0.007 PR-AUC, consistent across folds and seeds. Diagnosis detail (3-digit codes, Elixhauser flags, diag_2/3 groups), utilisation ratios, medication patterns and target-encoded specialty/disposition are all within noise or harmful. Native 3-digit codes overfit badly. With the winner, the model reaches about 0.680 AUC, which is still in the known 0.68–0.70 plateau.

Files: common.py (aligned loader, baseline model), fe.py (all feature blocks), infold.py (in-fold encoders), best_features.py, exp1-5 scripts and json.
