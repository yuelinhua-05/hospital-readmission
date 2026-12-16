"""
Proof that patient records (records.py) give exactly notebook 01's features and the same risk as the
one-visit path. Test-only: reads the raw dataset and the saved notebook data (the app never does).
Run from the project folder:  python3 app/check_records.py      (prints PASS/FAIL; exit 1 on failure)

1. Every encounter of diabetic_data.csv (death/hospice rows KEPT) becomes a template row, written the
   ways a doctor's export might: codes for half the patients, plain labels for the other half; some ICD-9
   codes as Excel numbers (428.0) or zero-padded text ('008'); dates 30 days apart in encounter order,
   and for 500 patients all visits on the SAME date (order then comes from the Visit ID); rows shuffled.
2. Coverage: patients whose visits all pass the checks unchanged.
3. (a) all rows through records_from_frame; (b) an in-memory Excel round trip (read_upload) for every
   test-set patient + 2,000 train patients. Features == X_train / X_test (columns, order, dtypes, values).
4. Risk == calibrate_many(raw_scores(model, saved features)), and == the one-visit path for 200 visits.
5. 50 patients, random add / edit / delete / record-number change / date change: after each edit the
   records equal a fresh upload of export_excel(records).
6. read_upload(export_excel(read_upload(file))) gives the same visits; the blank template gives a
   "no data rows" file error.
7. check_features.py still passes.
"""
import io
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import records as R
from features import MED_COLS
from model import Scorer, calibrate, calibrate_many, explain, load_artifacts, raw_scores
from schema import (ADMISSION_SOURCE, ADMISSION_TYPE, DISCHARGE, EXCLUDED_DISCHARGE, MED_STATUS, OTHER_MEDS,
                    plain_payer, plain_words)

PROJECT = os.path.dirname(HERE)
DATA = os.path.join(PROJECT, 'processed_data')
EXCLUDED = list(EXCLUDED_DISCHARGE)
TYPED_A1C = {'None': None, 'Norm': 6.5, '>7': 7.5, '>8': 9.0}        # a typical value inside each band
TYPED_GLUCOSE = {'None': None, 'Norm': 150, '>200': 250, '>300': 350}
rng = np.random.default_rng(42)
failures = []


def check(ok, message):
    print(('PASS  ' if ok else 'FAIL  ') + message)
    if not ok:
        failures.append(message)


t0 = time.perf_counter()
model, calibration = load_artifacts()
scorer = Scorer(model, calibration)
X_train = pd.read_pickle(os.path.join(DATA, 'X_train.pkl'))
X_test = pd.read_pickle(os.path.join(DATA, 'X_test.pkl'))
X_saved = pd.concat([X_train, X_test]).sort_index()
SPECIALTIES = ['Unknown'] + X_train['medical_specialty'].value_counts().index.tolist()
PAYERS = ['Unknown'] + X_train['payer_code'].value_counts().index.tolist()

# ---------------------------------------------------------------------------
# 1. Template rows from the raw dataset
# ---------------------------------------------------------------------------
raw = pd.read_csv(os.path.join(PROJECT, 'hospital_readmission_dataset/diabetic_data.csv'),
                  na_values=['?'], keep_default_na=False, low_memory=False)
excluded = raw['discharge_disposition_id'].isin(EXCLUDED)
# Notebook 01's row numbers (after the death/hospice exclusion) = the saved X index
nb_index = pd.Series(np.arange((~excluded).sum()), index=raw.index[~excluded])
raw['nb_row'] = nb_index.reindex(raw.index)

patients = raw['patient_nbr'].unique()
as_labels = set(rng.choice(patients, len(patients) // 2, replace=False))
rank = raw.groupby('patient_nbr')['encounter_id'].rank(method='first').astype(int) - 1
multi = raw['patient_nbr'].map(raw['patient_nbr'].value_counts()) >= 2
same_day = set(rng.choice(raw.loc[multi, 'patient_nbr'].unique(), 500, replace=False))
labels = raw['patient_nbr'].isin(as_labels)


def text_or_none(s):
    return s.astype(object).where(s.notna(), None)


def icd_cells(s):
    """Some codes as Excel numbers (428 -> 428.0), some zero-padded text ('8' -> '008'), rest as is."""
    out = text_or_none(s)
    pick = rng.random(len(s))
    numeric = s.str.fullmatch(r'\d+(\.\d+)?', na=False)
    as_number = numeric & (pick < 0.3)
    padded = numeric & (pick >= 0.3) & (pick < 0.5) & s.str.fullmatch(r'\d{1,2}(\.\d+)?', na=False)
    out[as_number] = s[as_number].astype(float)
    out[padded] = s[padded].str.replace(r'^(\d+)', lambda m: m.group(1).zfill(3), regex=True)
    return out


def coded(s, mapping):
    return pd.Series(np.where(labels, s.map(mapping), s), index=s.index, dtype=object)


dates = pd.Timestamp('2000-01-01') + pd.to_timedelta(30 * rank, unit='D')
dates[raw['patient_nbr'].isin(same_day)] = pd.Timestamp('2000-01-01')
as_text_date = rng.random(len(raw)) < 0.5
cells = pd.DataFrame({
    'Record number (MRN)': raw['patient_nbr'].astype(str),
    'Admission date': pd.Series(np.where(as_text_date, dates.dt.strftime('%Y-%m-%d'), dates.dt.to_pydatetime()),
                                index=raw.index, dtype=object),
    'Visit ID': raw['encounter_id'],
    'Age (years)': raw['age'].str.extract(r'\[(\d+)')[0].astype(int) + 5,
    'Gender': raw['gender'],
    'Race': pd.Series(np.where(labels, raw['race'].map(plain_words, na_action='ignore'), raw['race']),
                      index=raw.index, dtype=object),
    'Insurance': pd.Series(np.where(labels, raw['payer_code'].map(plain_payer, na_action='ignore'), raw['payer_code']),
                           index=raw.index, dtype=object),
    'Admission type': coded(raw['admission_type_id'], ADMISSION_TYPE),
    'Admitted from': coded(raw['admission_source_id'], ADMISSION_SOURCE),
    'Discharged to': coded(raw['discharge_disposition_id'], {**DISCHARGE, **EXCLUDED_DISCHARGE}),
    'Admitting specialty': pd.Series(np.where(labels, raw['medical_specialty'].map(plain_words, na_action='ignore'),
                                              raw['medical_specialty']), index=raw.index, dtype=object),
    'Length of stay (days)': raw['time_in_hospital'],
    'Medications given': raw['num_medications'], 'Lab tests': raw['num_lab_procedures'],
    'Procedures': raw['num_procedures'],
    'Primary diagnosis (ICD-9)': icd_cells(raw['diag_1']),
    'Secondary diagnosis (ICD-9)': icd_cells(raw['diag_2']),
    'Additional diagnosis (ICD-9)': icd_cells(raw['diag_3']),
    'Total diagnoses': raw['number_diagnoses'],
    'Inpatient admissions, past year': raw['number_inpatient'],
    'Emergency visits, past year': raw['number_emergency'],
    'Outpatient visits, past year': raw['number_outpatient'],
    'HbA1c (%)': raw['A1Cresult'].map(TYPED_A1C).astype(object),
    'Max glucose (mg/dL)': raw['max_glu_serum'].map(TYPED_GLUCOSE).astype(object),
    'Insulin': coded(raw['insulin'], MED_STATUS), 'Metformin': coded(raw['metformin'], MED_STATUS),
    'Medication changed': pd.Series(np.where(labels, raw['change'].map({'Ch': 'Yes', 'No': 'No'}), raw['change']),
                                    index=raw.index, dtype=object),
})
for med in OTHER_MEDS:
    header = R.COLUMNS[med].header
    # Labels group: blank = not prescribed; codes group: 'No'
    cells[header] = pd.Series(np.where(labels & (raw[med] == 'No'), None, coded(raw[med], MED_STATUS)),
                              index=raw.index, dtype=object)
cells = cells.astype(object).where(cells.notna(), None)
cells = cells.sample(frac=1, random_state=42)          # shuffled: order must come from date + Visit ID
print(f'Built {len(cells):,} template rows for {len(patients):,} patients '
      f'({excluded.sum():,} death/hospice rows kept) in {time.perf_counter() - t0:.1f} s')

# ---------------------------------------------------------------------------
# 2. Coverage: patients whose visits all pass the checks unchanged
# ---------------------------------------------------------------------------
reasons = {
    'gender unknown': raw['gender'] == 'Unknown/Invalid',
    'no primary diagnosis': raw['diag_1'].isna(),
    'specialty not in training list': raw['medical_specialty'].notna() & ~raw['medical_specialty'].isin(SPECIALTIES),
    'insurance not in training list': raw['payer_code'].notna() & ~raw['payer_code'].isin(PAYERS),
}
bad_patient = pd.Series(False, index=raw['patient_nbr'].unique())
print('Patients left out of the comparison, by reason (a patient can have several):')
for why, rows in reasons.items():
    who = raw.loc[rows, 'patient_nbr'].unique()
    bad_patient[who] = True
    print(f'   {why}: {len(who):,}')
covered = set(bad_patient.index[~bad_patient])
coverage = len(covered) / len(bad_patient)
check(coverage >= 0.95, f'coverage {coverage:.1%} of patients ({len(covered):,} of {len(bad_patient):,})')


# ---------------------------------------------------------------------------
# Comparison helpers
# ---------------------------------------------------------------------------
def compare_features(rec, label):
    """rec.X for covered patients == the notebook's saved rows (matched by Visit ID -> encounter)."""
    v = rec.visits.join(rec.derived[['status']])
    cov = v[v['mrn'].astype(int).isin(covered)]
    statuses_ok = cov['status'].isin(['scored', 'not_scored']).all()
    check(statuses_ok, f'{label}: every covered visit is scored or not scored (death/hospice)')
    enc = cov['source_visit_id'].astype(int)
    nb = raw.set_index('encounter_id')['nb_row'].reindex(enc.values)
    exc = nb.isna().values
    check(((cov['status'] == 'not_scored').values == exc).all(),
          f'{label}: exactly the death/hospice visits are not scored ({exc.sum():,})')
    scored = cov[~exc]
    X_app = rec.X.loc[scored.index]
    X_nb = X_saved.loc[nb[~exc].astype(int).values]
    check(list(X_app.columns) == list(X_nb.columns), f'{label}: same 60 columns in the same order')
    dtype_diff = [c for c in X_nb.columns if str(X_app[c].dtype) != str(X_nb[c].dtype)]
    check(not dtype_diff, f'{label}: identical dtypes' + (f' (differ: {dtype_diff})' if dtype_diff else ''))
    differ = []
    for c in X_nb.columns:
        if pd.api.types.is_float_dtype(X_nb[c]):
            same = np.allclose(X_app[c].astype(float), X_nb[c], equal_nan=True)
        else:
            a = X_app[c].astype(object).where(X_app[c].notna(), None).values
            b = X_nb[c].astype(object).where(X_nb[c].notna(), None).values
            same = (a == b).all()
        if not same:
            differ.append(c)
    check(not differ, f'{label}: identical values in all columns for {len(X_app):,} scored visits'
          + (f' (differ: {differ})' if differ else ''))
    returning = int((X_app['n_prior_enc'] > 0).sum())
    print(f'      returning-patient visits compared: {returning:,}')
    return X_app, X_nb


def middle_death_patients(mrns):
    """Patients with a death/hospice visit that isn't their last."""
    sub = raw[raw['patient_nbr'].isin(mrns)].sort_values(['patient_nbr', 'encounter_id'])
    last = sub.groupby('patient_nbr')['encounter_id'].transform('max')
    return sub.loc[sub['discharge_disposition_id'].isin(EXCLUDED) & (sub['encounter_id'] != last), 'patient_nbr'].unique()


# ---------------------------------------------------------------------------
# 3a. Everything through records_from_frame
# ---------------------------------------------------------------------------
t = time.perf_counter()
rec_all = R.records_from_frame(cells.reset_index(drop=True), 'all.xlsx', scorer, SPECIALTIES, PAYERS)
print(f'records_from_frame: {len(rec_all.visits):,} visits in {time.perf_counter() - t:.1f} s')
check(len(rec_all.visits) == len(raw), 'every row loaded (none rejected)')
X_app, X_nb = compare_features(rec_all, '3a all rows')
mids = middle_death_patients(covered)
print(f'      patients with a death/hospice visit before their last visit: {len(mids):,} '
      f'(those visits are excluded from the history, as in notebook 01)')
same_day_cov = same_day & covered
check(len(same_day_cov) > 300, f'{len(same_day_cov)} same-date patients compared (order from Visit ID)')
n_same_warn = sum(p.kind == 'same_date' for p in rec_all.problems)
check(n_same_warn >= len(same_day), f'same-date warnings given ({n_same_warn:,})')

# ---------------------------------------------------------------------------
# 4. Risk: batch == saved features scored directly == one-visit path
# ---------------------------------------------------------------------------
expected = calibrate_many(raw_scores(model, X_nb), calibration)
got = rec_all.derived.loc[X_app.index, 'chance'].to_numpy()
diff = np.abs(expected - got).max()
check(diff == 0, f'risk == calibrate_many(raw_scores(model, saved features)), max abs diff {diff}')
sample = rng.choice(X_app.index, 200, replace=False)
one = np.array([calibrate(explain(model, R.visit_features(rec_all, u))[1], calibration) for u in sample])
diff1 = np.abs(one - rec_all.derived.loc[sample, 'chance'].to_numpy()).max()
check(diff1 == 0, f'risk == one-visit path (explain + calibrate) for 200 visits, max abs diff {diff1}')
bands_ok = (rec_all.derived.loc[X_app.index, 'percent'].notna()).all()
check(bands_ok, 'every scored visit has a % and band')
del rec_all

# ---------------------------------------------------------------------------
# 3b. In-memory Excel round trip: every test-set patient + 2,000 train patients
# ---------------------------------------------------------------------------
nb_patient = raw.dropna(subset=['nb_row']).set_index('nb_row')['patient_nbr']
test_patients = set(nb_patient.loc[X_test.index].unique())
train_patients = set(nb_patient.loc[X_train.index].unique())
picked = test_patients | set(rng.choice(sorted(train_patients - test_patients), 2000, replace=False))
# Death/hospice-only patients are in neither split; keep those of the picked patients' visits
sub = cells[cells['Record number (MRN)'].astype(int).isin(picked)]
t = time.perf_counter()
buf = io.BytesIO()
sub.to_excel(buf, index=False, sheet_name='Visits')
data = buf.getvalue()
t_write = time.perf_counter() - t
t = time.perf_counter()
rec_x = R.read_upload(data, 'round_trip.xlsx', scorer, SPECIALTIES, PAYERS)
print(f'Excel round trip: {len(sub):,} visits of {len(picked):,} patients '
      f'(write {t_write:.1f} s, read_upload {time.perf_counter() - t:.1f} s)')
check(len(rec_x.visits) == len(sub), 'every row loaded from the Excel file')
compare_features(rec_x, '3b Excel round trip')
check(any(int(m) in test_patients for m in rec_x.visits['mrn'].unique()), 'test-set patients included')

# ---------------------------------------------------------------------------
# 6. Export -> re-upload gives the same visits; blank template -> "no data rows"
# ---------------------------------------------------------------------------
VISIT_COLS = ['mrn', 'admission_date', 'source_visit_id'] + R.VISIT_FIELDS


def state(rec):
    """Everything that must survive an export + re-upload, in visit order (visit_uid ignored)."""
    j = rec.visits[VISIT_COLS].join(rec.derived[['visit_no', 'status', 'chance', 'n_earlier']])
    j = j.sort_values(['mrn', 'visit_no']).reset_index(drop=True)
    order = rec.visits.join(rec.derived[['visit_no']]).sort_values(['mrn', 'visit_no']).index
    X = rec.X.reindex([u for u in order if u in rec.X.index]).reset_index(drop=True)
    return j, X


def same_state(a, b):
    ja, Xa = state(a)
    jb, Xb = state(b)
    try:
        pd.testing.assert_frame_equal(ja, jb, check_exact=True)
        pd.testing.assert_frame_equal(Xa, Xb, check_exact=True)
        return True, ''
    except AssertionError as e:
        return False, str(e).splitlines()[0:3]


t = time.perf_counter()
exported = R.export_excel(rec_x)
t_export = time.perf_counter() - t
again = R.read_upload(exported, R.export_name(rec_x, pd.Timestamp.now()), scorer, SPECIALTIES, PAYERS)
ok, why = same_state(rec_x, again)
check(ok, f'read_upload(export_excel(read_upload(file))) identical visits, features, risk and status '
          f'({len(rec_x.visits):,} visits; export {t_export:.1f} s) {why or ""}')
try:
    R.read_upload(R.template_excel(SPECIALTIES, PAYERS), 'template.xlsx', scorer, SPECIALTIES, PAYERS)
    check(False, 'blank template gives a file error')
except R.UploadError as e:
    check(e.problems[0].kind == 'no_rows' and 'no data rows' in e.problems[0].message,
          f'blank template -> file error: "{e.problems[0].message}"')
del rec_x, again

# ---------------------------------------------------------------------------
# 5. Edits == fresh upload of the exported file
# ---------------------------------------------------------------------------
counts = raw.groupby('patient_nbr').size()
pool = sorted(set(counts[counts >= 4].index) & covered)
fifty = set(rng.choice(pool, 50, replace=False))
rec = R.records_from_frame(cells[cells['Record number (MRN)'].astype(int).isin(fifty)].reset_index(drop=True),
                           'fifty.xlsx', scorer, SPECIALTIES, PAYERS)
mrns = sorted(rec.visits['mrn'].unique())
kinds = ['add', 'edit_visit2', 'move_earlier', 'delete', 'change_mrn', 'change_date']
n_edits, bad = 0, []
for i, m in enumerate(mrns):
    for kind in (kinds[i % len(kinds)], kinds[(i + 3) % len(kinds)]):
        pv = R.patient_visits(rec, m)
        if not len(pv):
            continue
        uids = list(pv.index)
        if kind == 'add':
            values = R.visit_values(rec, uids[-1])
            values['admission_date'] = (pd.Timestamp(values['admission_date']) + pd.Timedelta(days=20)).date()
            values['source_visit_id'] = ''
            values['time_in_hospital'] = 3
            R.add_visit(rec, values, scorer)
        elif kind == 'edit_visit2' and len(uids) >= 2:
            values = R.visit_values(rec, uids[1])
            values['time_in_hospital'] = int(values['time_in_hospital'] or 1) + 2
            values['diag_1'] = '428' if values['diag_1'] != '428' else '250.13'
            R.update_visit(rec, uids[1], values, scorer)
        elif kind == 'move_earlier':
            values = R.visit_values(rec, uids[-1])
            values['admission_date'] = (pd.Timestamp(pv['admission_date'].iloc[0]) - pd.Timedelta(days=5)).date()
            R.update_visit(rec, uids[-1], values, scorer)
        elif kind == 'delete':
            R.delete_visit(rec, uids[len(uids) // 2], scorer)
        elif kind == 'change_mrn':
            values = R.visit_values(rec, uids[0])
            values['mrn'] = mrns[(i + 1) % len(mrns)]
            R.update_visit(rec, uids[0], values, scorer)
        elif kind == 'change_date':
            values = R.visit_values(rec, uids[1 if len(uids) > 1 else 0])
            values['admission_date'] = (pd.Timestamp(values['admission_date']) + pd.Timedelta(days=45)).date()
            R.update_visit(rec, uids[1 if len(uids) > 1 else 0], values, scorer)
        else:
            continue
        n_edits += 1
        fresh = R.read_upload(R.export_excel(rec), 'fifty_updated.xlsx', scorer, SPECIALTIES, PAYERS)
        ok, why = same_state(rec, fresh)
        if not ok:
            bad.append((kind, m, why))
check(not bad, f'{n_edits} edits (add, edit visit 2, move earlier, delete, record-number change, date change): '
               f'records == fresh upload of the exported file after every edit' + (f' {bad[:2]}' if bad else ''))
check(rec.changes == n_edits, f'change counter counts the edits ({rec.changes})')

# ---------------------------------------------------------------------------
# 7. check_features.py still passes
# ---------------------------------------------------------------------------
result = subprocess.run([sys.executable, os.path.join(HERE, 'check_features.py')], capture_output=True, text=True)
check(result.returncode == 0, 'check_features.py passes: ' + result.stdout.strip().splitlines()[-1])

print(f'\n{"ALL PASSED" if not failures else f"{len(failures)} FAILED"} in {time.perf_counter() - t0:.0f} s')
sys.exit(1 if failures else 0)
