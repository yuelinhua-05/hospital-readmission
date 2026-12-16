"""
Tests of records.py (upload checks, visit order, earlier-visit history, edits, export, speed).
Run from the project folder:  python3 app/test_records.py      (prints PASS/FAIL; exit 1 on failure)
Synthetic visits only (no dataset needed). Runs in a temporary folder and checks nothing is written to disk.
"""
import io
import os
import sys
import tempfile
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import records as R
from features import build_features
from model import Scorer, calibrate, explain, load_artifacts
from schema import (EMPTY_FORM, HISTORY_FIELDS, OTHER_MEDS, VISIT_FIELDS, age_band, a1c_band, glucose_band,
                    normalize_icd9, normalize_icd9_series)
from features import MED_COLS

failures = []


def check(ok, message):
    print(('PASS  ' if ok else 'FAIL  ') + message)
    if not ok:
        failures.append(message)


def snapshot(*folders, only=None):
    """(path, size, mtime) of every file under these folders (only=extensions), to prove nothing was written."""
    out = set()
    for folder in folders:
        for root, dirs, files in os.walk(folder):
            dirs[:] = [d for d in dirs if d not in ('__pycache__', '.git')]
            for f in files:
                if only and not f.lower().endswith(only):
                    continue
                p = os.path.join(root, f)
                st = os.stat(p)
                out.add((p, st.st_size, st.st_mtime))
    return out


DATA_FILES = ('.xlsx', '.xls', '.csv', '.docx', '.pkl', '.json', '.joblib', '.parquet', '.tmp')


def disk_state():
    """The temp working folder (everything), the data folders (everything) and any data-like file in
    the project (other code files may change while the page is being developed)."""
    return (snapshot(tmp) | snapshot(os.path.join(PROJECT, 'processed_data'),
                                     os.path.join(PROJECT, 'hospital_readmission_dataset'))
            | snapshot(PROJECT, only=DATA_FILES))


# Run in an empty temporary folder; remember what the app and data folders hold
tmp = tempfile.mkdtemp()
os.chdir(tmp)
before_disk = disk_state()

model, calibration = load_artifacts()
scorer = Scorer(model, calibration)
X_train = pd.read_pickle(os.path.join(PROJECT, 'processed_data', 'X_train.pkl'))
SPECIALTIES = ['Unknown'] + X_train['medical_specialty'].value_counts().index.tolist()
PAYERS = ['Unknown'] + X_train['payer_code'].value_counts().index.tolist()

# A typical visit, as template cells (headers as in the template)
BASE = {
    'Record number (MRN)': '004521', 'Admission date': '2025-01-05', 'Visit ID': None, 'Age (years)': 70,
    'Gender': 'Female', 'Race': 'Caucasian', 'Insurance': 'MC', 'Admission type': 'Emergency',
    'Admitted from': 'Emergency room', 'Discharged to': 'Home', 'Admitting specialty': 'InternalMedicine',
    'Length of stay (days)': 4, 'Medications given': 16, 'Lab tests': 43, 'Procedures': 1,
    'Primary diagnosis (ICD-9)': '428', 'Secondary diagnosis (ICD-9)': '250.02',
    'Additional diagnosis (ICD-9)': None, 'Total diagnoses': 8, 'Inpatient admissions, past year': 0,
    'Emergency visits, past year': 0, 'Outpatient visits, past year': 0, 'HbA1c (%)': None,
    'Max glucose (mg/dL)': None, 'Insulin': 'Steady dose', 'Metformin': 'Not prescribed',
    'Medication changed': 'No',
}


def visit(**changes):
    row = dict(BASE)
    for k, v in changes.items():
        row[R.COLUMNS[k].header if k in R.COLUMNS else k] = v
    return row


def xlsx(rows, sheet='Visits', columns=None):
    df = pd.DataFrame(rows)
    if columns is not None:
        df = df[columns]
    buf = io.BytesIO()
    df.to_excel(buf, index=False, sheet_name=sheet)
    return buf.getvalue()


def upload(rows, **kw):
    return R.read_upload(xlsx(rows, **kw), 'visits.xlsx', scorer, SPECIALTIES, PAYERS)


def upload_error(data, name='visits.xlsx'):
    try:
        R.read_upload(data, name, scorer, SPECIALTIES, PAYERS)
    except R.UploadError as e:
        return e.problems[0]
    return None


def problems(rec, level=None, kind=None):
    return [p for p in rec.problems if (level is None or p.level == level) and (kind is None or p.kind == kind)]


def dates(n, start='2024-01-01', step=30):
    return [(pd.Timestamp(start) + pd.Timedelta(days=step * i)).strftime('%Y-%m-%d') for i in range(n)]


# ---------------------------------------------------------------------------
# File-level errors: nothing loaded
# ---------------------------------------------------------------------------
p = upload_error(b'whatever', 'visits.xls')
check(p is not None and p.level == 'file' and 'save it as .xlsx' in p.message, 'file: .xls asks to save as .xlsx')
p = upload_error(b'a,b\n1,2', 'visits.csv')
check(p is not None and p.kind == 'not_xlsx', 'file: a .csv is refused with what to do')
p = upload_error(b'not really a workbook')
check(p is not None and p.kind == 'unreadable', 'file: damaged workbook -> unreadable message')
p = upload_error(xlsx([visit()], columns=[c for c in BASE if c not in ('Admission date', 'Insulin')]))
check(p is not None and p.message == 'This file is missing 2 required columns: Admission date and Insulin. '
      'Download the blank template to see the expected columns.', f'file: missing columns named ("{p and p.message}")')
p = upload_error(R.template_excel(SPECIALTIES, PAYERS))
check(p is not None and p.kind == 'no_rows' and 'no data rows' in p.message, 'file: blank template -> no data rows')
from openpyxl import Workbook
wb = Workbook(); buf = io.BytesIO(); wb.save(buf)
p = upload_error(buf.getvalue())
check(p is not None and p.kind == 'no_headers', 'file: empty workbook -> no sheet with column names')

# ---------------------------------------------------------------------------
# Template
# ---------------------------------------------------------------------------
from openpyxl import load_workbook
twb = load_workbook(io.BytesIO(R.template_excel(SPECIALTIES, PAYERS)))
check(twb.sheetnames == ['Visits', 'Codes', 'How to use'], f'template sheets: {twb.sheetnames}')
headers = [c.value for c in twb['Visits'][1]]
check(headers == [c.header for c in R.TEMPLATE_COLUMNS] and len(headers) == 48,
      f'template has the {len(headers)} template columns in order')
check(all(c.comment is not None for c in twb['Visits'][1]), 'every header has a help note')
check(len(twb['Visits'].data_validations.dataValidation) >= 30, 'coded columns have drop-downs')
check(len(list(twb['How to use'].iter_rows())) == 5, '"How to use" has 5 lines')

# ---------------------------------------------------------------------------
# Rejected rows (not loaded, listed)
# ---------------------------------------------------------------------------
rec = upload([visit(), visit(mrn=None, admission_date='2025-02-01'), visit(admission_date=None),
              visit(admission_date='03/04/2025'), visit(admission_date=45000), visit()])
check(len(rec.visits) == 1, f'rejected rows not loaded ({len(rec.visits)} loaded of 6)')
rej = problems(rec, 'rejected')
check([p.kind for p in rej] == ['no_mrn', 'bad_date', 'bad_date', 'bad_date', 'duplicate'],
      f'rejected: blank MRN, blank/unreadable dates (no day/month guessing), exact copy: {[p.kind for p in rej]}')
check(rej[0].message.startswith('Row 3: Record number is blank.'), f'rejected message: "{rej[0].message}"')
check(rej[3].message.startswith('Row 6 (record 004521): Admission date "45000" could not be read.'),
      f'Excel serial number in a text cell is not guessed: "{rej[3].message[:70]}…"')
check('Exact copy of row 2' in rej[4].message, 'duplicate names the first copy')

# ---------------------------------------------------------------------------
# Needs fixing: loaded, not scored, later visits wait
# ---------------------------------------------------------------------------
cases = {
    'blank': visit(time_in_hospital=None),
    'not_number': visit(num_medications='lots'),
    'below_min': visit(time_in_hospital=0),
    'negative': visit(num_procedures=-1),
    'not_whole': visit(number_diagnoses=2.5),
    'unknown_code': visit(admission_type_id='Teleport'),
    'gender': visit(gender='Unknown/Invalid'),
    'unknown_med': visit(insulin='Lots'),
    'unknown_other_med': visit(glipizide='Maybe'),
    'blank_diag_1': visit(diag_1=None),
    'blank_change': visit(change=None),
}
expected = {'blank': ('blank', "Row 2 (record 004521): Length of stay is blank. It's required: fix it in the file, "
                               'or open the visit and click Edit.'),
            'not_number': ('not_number', None), 'below_min': ('below_min', None), 'negative': ('below_min', None),
            'not_whole': ('not_whole', None), 'unknown_code': ('unknown_code', None), 'gender': ('gender', None),
            'unknown_med': ('unknown_code', None), 'unknown_other_med': ('unknown_code', None),
            'blank_diag_1': ('blank', None), 'blank_change': ('blank', None)}
for name, row in cases.items():
    rec = upload([row])
    nf = problems(rec, 'needs_fixing')
    kind, message = expected[name]
    status = rec.derived['status'].iloc[0]
    ok = len(rec.visits) == 1 and status == 'needs_fixing' and len(nf) == 1 and nf[0].kind == kind
    if message:
        ok = ok and nf[0].message == message
    check(ok, f'needs fixing ({name}): loaded, not scored: "{nf[0].message if nf else "-"}"')

# Later visits wait; fixing the visit scores them
rec = upload([visit(admission_date=d, **({'time_in_hospital': None} if i == 1 else {}))
              for i, d in enumerate(dates(4))])
pv = R.patient_visits(rec, '004521')
check(list(pv['status']) == ['scored', 'needs_fixing', 'waiting', 'waiting'],
      f'needs fixing makes later visits wait: {list(pv["status"])}')
check(pv['note'].iloc[1] == 'Needs fixing: Length of stay is blank' and pv['note'].iloc[2] == 'Waiting: visit 2 needs fixing',
      f'notes: "{pv["note"].iloc[1]}", "{pv["note"].iloc[2]}"')
ctx = R.new_visit_context(rec, '004521')
check(ctx['blocking_visit'] == 2 and len(ctx['blocking']) == 1 and ctx['blocking'][0].short == 'Length of stay is blank',
      'new_visit_context: earlier visit needing fixing blocks Predict')
uid2 = pv.index[1]
values = R.visit_values(rec, uid2)
values['time_in_hospital'] = 5
check(R.validate_visit(values, rec, uid2, SPECIALTIES, PAYERS) == [], 'validate_visit: fixed values pass')
rescored = R.update_visit(rec, uid2, values, scorer)
pv = R.patient_visits(rec, '004521')
check(list(pv['status']) == ['scored'] * 4 and rescored == [2, 3, 4],
      f'fixing it scores the waiting visits; re-scored visits {rescored}')
check(list(pv['n_earlier']) == [0, 1, 2, 3], 'each visit uses all earlier visits')
check(not problems(rec, 'needs_fixing'), 'the fixed problem is gone')

# ---------------------------------------------------------------------------
# Warnings: scored and listed
# ---------------------------------------------------------------------------
future = (pd.Timestamp.today() + pd.Timedelta(days=10)).strftime('%Y-%m-%d')
rec = upload([visit(race='Martian'), visit(admission_date='2025-02-01', medical_specialty='Wizardry'),
              visit(admission_date='2025-03-01', payer_code='Galactic'),
              visit(admission_date='2025-04-01', A1Cresult='high'),
              visit(admission_date='2025-05-01', diag_2='ABC1'),
              visit(admission_date='2025-06-01', age=65),
              visit(admission_date=future)])
kinds = sorted(p.kind for p in problems(rec, 'warning'))
check(kinds == sorted(['unknown_choice'] * 3 + ['not_number_lab', 'icd', 'age_drop', 'future']),
      f'warnings: unknown race/specialty/insurance, HbA1c, ICD-9, age lower, future date: {kinds}')
check((rec.derived['status'] == 'scored').all(), 'visits with warnings are still scored')
v = rec.visits.sort_values('admission_date')
check(v['race'].iloc[0] is None and v['medical_specialty'].iloc[1] is None and v['payer_code'].iloc[2] is None
      and np.isnan(v['A1Cresult'].iloc[3]), 'unknown race/specialty/insurance -> unknown; bad HbA1c -> not tested')
w = {p.kind: p.message for p in problems(rec, 'warning')}
check(w['unknown_choice'].endswith('is not recognised. It was treated as unknown.'), f'"{w["unknown_choice"]}"')
check(w['age_drop'].endswith('Age 65 is lower than at an earlier visit (70). Check the age.'), f'"{w["age_drop"]}"')
check('"ABC1" in Secondary diagnosis doesn\'t look like an ICD-9 code' in w['icd'], f'"{w["icd"]}"')

# Unknown columns and death/hospice: info
rec = upload([visit(**{'Readmitted': '<30', 'Notes': 'x'}), visit(admission_date='2025-03-01', discharge_disposition_id=11)])
info = problems(rec, 'info')
check([p.kind for p in info] == ['unknown_columns', 'death_hospice'], f'info: unknown columns, death: {[p.kind for p in info]}')
check('Readmitted' in info[0].message and 'readmitted' not in rec.visits.columns,
      'a "Readmitted" column is ignored (never read)')

# ---------------------------------------------------------------------------
# Header aliases, codes vs labels, record numbers
# ---------------------------------------------------------------------------
raw_names = {c.header: c.key for c in R.TEMPLATE_COLUMNS}
raw_names.update({'Record number (MRN)': 'patient_nbr', 'Visit ID': 'encounter_id'})
rec_t = upload([visit(admission_date=d) for d in dates(3)])
rows = [{raw_names[k]: v for k, v in visit(admission_date=d).items()} for d in dates(3)]
rec_a = upload(rows)
check(rec_a.visits.drop(columns=['file_row', 'seq']).equals(rec_t.visits.drop(columns=['file_row', 'seq'])),
      'raw dataset column names (time_in_hospital, diag_1, patient_nbr, …) accepted as headers')
rows = [{k.upper().replace(' ', '_') + ' ': v for k, v in visit(admission_date=d).items()} for d in dates(3)]
rec_c = upload(rows)
check(rec_c.visits.drop(columns=['file_row', 'seq']).equals(rec_t.visits.drop(columns=['file_row', 'seq'])),
      'header matching ignores case, spaces and punctuation')
codes = visit(admission_type_id=1, admission_source_id=7, discharge_disposition_id=1, insulin='Steady',
              metformin='No', change='No', race='Caucasian', payer_code='MC', medical_specialty='InternalMedicine')
labels = visit(admission_type_id='emergency', admission_source_id='EMERGENCY ROOM', discharge_disposition_id='Home',
               insulin='steady dose', metformin='Not prescribed', change='no', race='Caucasian',
               payer_code='Medicare', medical_specialty='Internal medicine')
a, b = upload([codes]), upload([labels])
check(a.visits.drop(columns=['file_row']).equals(b.visits.drop(columns=['file_row']))
      and a.derived['chance'].equals(b.derived['chance']), 'codes and plain labels give the same visit and risk')
rec = upload([visit(mrn='004521'), visit(mrn=4521.0, admission_date='2025-02-01'), visit(mrn=' 77 ', admission_date='2025-03-01')])
check(sorted(rec.visits['mrn']) == ['004521', '4521', '77'],
      f'record numbers: leading zeros kept, 4521.0 -> "4521", spaces trimmed: {sorted(rec.visits["mrn"])}')
check(R.summary(rec)['patients'] == 3, 'each record number is its own patient')

# ---------------------------------------------------------------------------
# ICD-9 normalisation
# ---------------------------------------------------------------------------
table = {'428': '428', 428.0: '428', 428: '428', '008': '8', '008.10': '8.1', 250.83: '250.83', '250.01': '250.01',
         ' v57.0 ': 'V57', 'V07': 'V07', 'E888.9': 'E888.9', 'e909': 'E909', '': '', None: '', np.nan: '',
         '250.1': '250.1', 250.1: '250.1', 'abc': 'ABC'}
check(all(normalize_icd9(k) == v for k, v in table.items()), 'normalize_icd9 table (Excel numbers, zero-padding, V/E codes)')
check(normalize_icd9_series(pd.Series(list(table), dtype=object)).tolist() == list(table.values()),
      'normalize_icd9_series gives the same as normalize_icd9')
rec = upload([visit(diag_1=428.0, diag_2='008', diag_3=250.83)])
check(tuple(rec.visits.iloc[0][['diag_1', 'diag_2', 'diag_3']]) == ('428', '8', '250.83'),
      'uploaded ICD-9 codes stored in the dataset format')

# ---------------------------------------------------------------------------
# Visit order: date, then Visit ID (numbers as numbers), then file order
# ---------------------------------------------------------------------------
rec = upload([visit(admission_date='2025-03-01', source_visit_id=None, time_in_hospital=9),
              visit(admission_date='2025-03-01', source_visit_id=10, time_in_hospital=3),
              visit(admission_date='2025-03-01', source_visit_id=9, time_in_hospital=2),
              visit(admission_date='2025-01-01', time_in_hospital=1)])
pv = R.patient_visits(rec, '004521')
check(list(pv['time_in_hospital']) == [1, 2, 3, 9],
      f'same-day order: Visit ID 9 before 10 (numeric), blank ID last: {list(pv["time_in_hospital"])}')
check(pv['note'].iloc[1] == 'Same admission date as visit 3' and pv['note'].iloc[2] == 'Same admission date as visit 2',
      f'same-day note names the other visit: {list(pv["note"])}')
check(len(problems(rec, 'warning', 'same_date')) == 3, 'same-day visits each get a warning')
rec = upload([visit(admission_date='2025-03-01', source_visit_id='B', time_in_hospital=2),
              visit(admission_date='2025-03-01', source_visit_id='A', time_in_hospital=1),
              visit(admission_date='2025-03-01', source_visit_id='10', time_in_hospital=3)])
check(list(R.patient_visits(rec, '004521')['time_in_hospital']) == [3, 1, 2],
      'mixed Visit IDs compared as text')
rec = upload([visit(admission_date='2025-03-01', time_in_hospital=2), visit(admission_date='2025-03-01', time_in_hospital=1)])
check(list(R.patient_visits(rec, '004521')['time_in_hospital']) == [2, 1], 'no Visit ID: file order')

# ---------------------------------------------------------------------------
# Death / hospice in the middle: kept, not scored, not an earlier visit
# ---------------------------------------------------------------------------
d = dates(3)
with_death = upload([visit(admission_date=d[0], time_in_hospital=3),
                     visit(admission_date=d[1], discharge_disposition_id='Hospice (home)', time_in_hospital=11),
                     visit(admission_date=d[2], time_in_hospital=5)])
without = upload([visit(admission_date=d[0], time_in_hospital=3), visit(admission_date=d[2], time_in_hospital=5)])
pv = R.patient_visits(with_death, '004521')
check(list(pv['status']) == ['scored', 'not_scored', 'scored'] and pv['note'].iloc[1] == 'Not scored: discharged to hospice',
      f'middle hospice visit kept, not scored: {list(pv["status"])}')
check(list(pv['n_earlier']) == [0, 1, 1], 'hospice visit not counted as an earlier visit')
last_a = with_death.X.loc[pv.index[2]]
last_b = without.X.loc[R.patient_visits(without, '004521').index[1]]
check(last_a.equals(last_b), 'features of the next visit are the same as if the hospice visit were not there')
check(len(with_death.visits) == 3 and len(R.export_excel(with_death)) > 0, 'hospice visit kept for the export')
check(pv['primary_group'].iloc[1] == 'Circulatory', 'hospice visit still shows its primary diagnosis group')

# ---------------------------------------------------------------------------
# Several patients, empty optional medicines, views
# ---------------------------------------------------------------------------
rows = []
for i, mrn in enumerate(['001', '002', '003']):
    for j, day in enumerate(dates(i + 2, start=f'202{i}-01-01')):
        rows.append(visit(mrn=mrn, admission_date=day, time_in_hospital=2 + j, number_inpatient=j))
rows[0][R.COLUMNS['glipizide'].header] = 'Dose increased'
rec = upload(rows)
s = R.summary(rec)
check(s['patients'] == 3 and s['visits'] == 9, f'several patients: {s}')
pl = R.patient_list(rec)
check(list(pl['mrn']) == ['003', '002', '001'] and list(pl['visits']) == [4, 3, 2],
      'patient list sorted by most recent admission')
check(all(len(h) == n for h, n in zip(pl['risk_history'], pl['visits'])), 'risk history has one % per scored visit')
check(list(pl.columns) == ['mrn', 'visits', 'last_admission', 'latest_chance', 'latest_percent', 'latest_band',
                           'risk_history', 'needs_attention'], 'patient_list columns')
v = rec.visits
check((v[[m for m in OTHER_MEDS if m != 'glipizide']] == 'No').all().all() and v['glipizide'].iloc[0] == 'Up',
      'blank optional medicines = not prescribed')
pv = R.patient_visits(rec, '003')
check(list(pv.columns) == ['visit_no', 'admission_date', 'time_in_hospital', 'diag_1', 'primary_group',
                           'discharge_disposition_id', 'n_earlier', 'status', 'note', 'chance', 'percent', 'band']
      and pv['primary_group'].iloc[0] == 'Circulatory', 'patient_visits columns, primary diagnosis group')

# visit_form_values: Quick check's form shape, and the Quick check path gives the same features and risk
uid = pv.index[-1]
fv = R.visit_form_values(rec, uid)
check(set(EMPTY_FORM) <= set(fv) and set(fv) - set(EMPTY_FORM) == {'mrn', 'admission_date', 'visit_no', 'n_visits'},
      'visit_form_values has every Quick check form field + mrn, admission_date, visit_no, n_visits')
check(fv['prior_admissions'] == 'Yes' and fv['n_prior_enc'] == 3 and fv['last_on_insulin'] == 'Yes'
      and fv['d1_seen_earlier'] == 'Yes' and fv['visit_no'] == 4 and fv['n_visits'] == 4,
      'earlier admissions worked out from the earlier visits')


def form_to_raw(form):
    """Quick check's form_to_raw() (app.py), applied to a values dict."""
    row = {f: form[f] for f in EMPTY_FORM}
    for f in ('race', 'payer_code', 'medical_specialty'):
        if row[f] is None or row[f] == 'Unknown':
            row[f] = np.nan
    for med in OTHER_MEDS:
        if row[med] is None:
            row[med] = 'No'
    for f in ('diag_1', 'diag_2', 'diag_3'):
        row[f] = row[f].strip().upper() or np.nan
    row['age'] = age_band(row['age'])
    row['A1Cresult'] = a1c_band(row['A1Cresult'])
    row['max_glu_serum'] = glucose_band(row['max_glu_serum'])
    row['diabetesMed'] = 'Yes' if any(row[m] != 'No' for m in MED_COLS) else 'No'
    row.pop('prior_admissions')
    if form['prior_admissions'] != 'Yes':
        row.update({f: np.nan for f in HISTORY_FIELDS}, n_prior_enc=0)
    else:
        row['last_on_insulin'] = 1 if row['last_on_insulin'] == 'Yes' else 0
        row['d1_seen_earlier'] = 1 if row['d1_seen_earlier'] == 'Yes' else 0
        for f in ('last_diag_1', 'last_diag_2', 'last_diag_3'):
            row[f] = row[f].strip().upper() or np.nan
    return pd.DataFrame([row])


same = True
for u in rec.X.index:
    Xq = build_features(form_to_raw(R.visit_form_values(rec, u)))
    chance_q = calibrate(explain(model, Xq)[1], calibration)
    same &= chance_q == rec.derived.at[u, 'chance']
check(same, 'Quick check path (visit_form_values -> form_to_raw -> one-row predict) gives the identical %')
fv1 = R.visit_form_values(rec, R.patient_visits(rec, '001').index[0])
check(fv1['prior_admissions'] == 'No' and all(fv1[f] in (None, '') for f in HISTORY_FIELDS), 'first visit: No earlier admissions')
check(R.visit_features(rec, uid).shape == (1, 60), 'visit_features is 1 x 60')
try:
    R.visit_features(rec, 10**6)
    check(False, 'visit_features raises KeyError for a visit that is not scored')
except KeyError:
    check(True, 'visit_features raises KeyError for a visit that is not scored')
vv = R.visit_values(rec, uid)
check(set(vv) == set(VISIT_FIELDS) | {'mrn', 'admission_date', 'source_visit_id'}
      and type(vv['age']) is int and vv['A1Cresult'] is None and isinstance(vv['admission_date'], __import__('datetime').date),
      'visit_values gives plain Python values')

# new_visit_context + adding visits
ctx = R.new_visit_context(rec, '003')
check(ctx['n_earlier'] == 4 and ctx['last_band'] in ('Low', 'Medium', 'High') and ctx['last_percent'].endswith('%')
      and ctx['carry'] == {'gender': 'Female', 'race': 'Caucasian', 'payer_code': 'MC'} and not ctx['blocking'],
      f'new_visit_context: {ctx["n_earlier"]} earlier, last {ctx["last_date"]} {ctx["last_percent"]} {ctx["last_band"]}, carry')
new = {**{k: vv[k] for k in VISIT_FIELDS}, 'mrn': '003', 'admission_date': pd.Timestamp('2030-01-01').date()}
new_uid, rescored = R.add_visit(rec, new, scorer)
check(rescored == [5], f'add: new visit 5 scored, nothing else changed ({rescored})')
check(rec.derived.at[new_uid, 'n_earlier'] == 4 and rec.derived.at[new_uid, 'status'] == 'scored', 'new visit uses 4 earlier visits')
second, _ = R.add_visit(rec, {**new, 'admission_date': pd.Timestamp('2030-02-01').date()}, scorer)
check(rec.derived.at[second, 'n_earlier'] == 5, 'two new visits in a row: the second uses the first')
early = {**new, 'admission_date': pd.Timestamp('2019-06-01').date()}
warn = R.validate_visit(early, rec, None, SPECIALTIES, PAYERS)
check(any(p.kind == 'earlier_than' and p.message == 'This visit is earlier than visit 1; visits after it will be re-scored.'
          for p in warn), 'adding a visit dated before others warns that later visits are re-scored')
_, rescored = R.add_visit(rec, early, scorer)
check(rescored == [1, 2, 3, 4, 5, 6, 7], f'earlier visit re-scores every later visit ({rescored})')
same_day = {**new, 'admission_date': pd.Timestamp('2030-02-01').date()}
check(any(p.message == 'Another visit of this patient is on the same date (visit 7). Visits on the same day are '
          'ordered by Visit ID.' for p in R.validate_visit(same_day, rec, None, SPECIALTIES, PAYERS)),
      'validate_visit: same-date warning names the visit')
missing = R.validate_visit({**new, 'time_in_hospital': None, 'insulin': None}, rec, None, SPECIALTIES, PAYERS)
check([p.field for p in missing if p.level == 'needs_fixing'] == ['time_in_hospital', 'insulin'],
      'validate_visit: missing required fields are needs_fixing, in form order')
v_before = rec.versions['003']
n = len(rec.visits)
check(R.delete_visit(rec, second, scorer) == [] and len(rec.visits) == n - 1 and rec.versions['003'] == v_before + 1,
      'delete the last visit: nothing else re-scored, version bumped')
for u in list(R.patient_visits(rec, '001').index):
    R.delete_visit(rec, u, scorer)
check('001' not in set(R.patient_list(rec)['mrn']) and R.summary(rec)['patients'] == 2,
      'deleting a patient\'s only visits removes the patient')
check(rec.changes == 6, f'change counter ({rec.changes})')
name = R.export_name(rec, pd.Timestamp('2026-03-12 14:05'))
check(name == 'visits_updated_2026-03-12_1405.xlsx', f'export file name: {name}')
rec.source_name = name
check(R.export_name(rec, pd.Timestamp('2026-03-13 09:00')) == 'visits_updated_2026-03-13_0900.xlsx',
      'a re-exported file doesn\'t pile up "_updated_" suffixes')
ewb = load_workbook(io.BytesIO(R.export_excel(rec)))
check(ewb.sheetnames == ['Visits', 'Codes', 'Risk', 'How to use']
      and ewb['Risk']['A1'].value == 'Worked out by the app. Ignored when the file is opened again.',
      'export: Visits, Codes, Risk (labelled read-only), How to use')

# More form checks, problems per visit, empty rows above the column names
rec = upload([visit(admission_date=d, age=80) for d in dates(2)])
form = {**R.visit_values(rec, rec.visits.index[0]), 'admission_date': None, 'mrn': ''}
kinds = [p.kind for p in R.validate_visit(form, rec, None, SPECIALTIES, PAYERS)]
check(kinds[:2] == ['blank', 'blank'], f'validate_visit: blank date and record number are needs fixing ({kinds})')
form = {**R.visit_values(rec, rec.visits.index[0]), 'admission_date': pd.Timestamp('2030-01-01').date(),
        'age': 60, 'discharge_disposition_id': 13}
kinds = sorted(p.kind for p in R.validate_visit(form, rec, None, SPECIALTIES, PAYERS))
check(kinds == ['age_drop', 'death_hospice', 'future'], f'validate_visit: age lower, hospice, future date ({kinds})')
try:
    R.add_visit(rec, {**form, 'mrn': ''}, scorer)
    check(False, 'add_visit refuses a visit without a record number')
except ValueError:
    check(True, 'add_visit refuses a visit without a record number')
uid, _ = R.add_visit(rec, {**form, 'discharge_disposition_id': 1, 'age': 60}, scorer)
vp = R.visit_problems(rec, uid)
check(any(p.kind == 'age_drop' and p.message.startswith('Visit 3 (record 004521): Age 60') for p in vp),
      'problems of an app-added visit name the visit number instead of a file row')
check(R.patient_version(rec, '004521') == 2 and R.patient_version(rec, 'nobody') == 0, 'patient_version')
rec_w = upload([visit(admission_date=d, **({'time_in_hospital': None} if i == 0 else {})) for i, d in enumerate(dates(2))])
fw = R.visit_form_values(rec_w, R.patient_visits(rec_w, '004521').index[1])
check(fw['prior_admissions'] == 'Yes' and fw['n_prior_enc'] is None, 'waiting visit: form values without worked-out history')
wb = Workbook()
ws = wb.active
ws.title = 'Visits'
ws.append([])
ws.append([])
ws.append(list(BASE))
ws.append([v for v in visit(time_in_hospital=None).values()])
buf = io.BytesIO()
wb.save(buf)
rec = R.read_upload(buf.getvalue(), 'v.xlsx', scorer, SPECIALTIES, PAYERS)
check(problems(rec, 'needs_fixing')[0].row == 4, 'empty rows above the column names: row numbers still match the sheet')

# ---------------------------------------------------------------------------
# Double submits and two page runs at once (a double-clicked Predict / Delete)
# ---------------------------------------------------------------------------
import copy
import pickle
import threading

rec = upload([visit(admission_date=d, time_in_hospital=2 + i) for i, d in enumerate(dates(4))])
new = {**R.visit_values(rec, R.patient_visits(rec, '004521').index[-1]),
       'admission_date': pd.Timestamp('2025-06-01').date(), 'time_in_hospital': 6, 'source_visit_id': ''}
results, errors = [], []
start = threading.Barrier(2)


def submit():
    try:
        start.wait()
        results.append(R.add_visit(rec, dict(new), scorer))
    except Exception as e:                       # noqa: BLE001 (the test reports any error)
        errors.append(repr(e))


threads = [threading.Thread(target=submit) for _ in range(2)]
for t in threads:
    t.start()
for t in threads:
    t.join()
pv = R.patient_visits(rec, '004521')
check(not errors and len(rec.visits) == 5 and len(pv) == 5,
      f'two simultaneous add_visit calls with the same values add exactly one visit, neither raises {errors}')
uids = {r[0] for r in results}
check(len(uids) == 1 and sorted(len(r[1]) for r in results) == [0, 1],
      f'the second submit returns the same visit and nothing re-scored ({results})')
new_uid = uids.pop()
check(rec.derived.at[new_uid, 'status'] == 'scored' and R.visit_features(rec, new_uid).shape == (1, 60),
      'the added visit is scored and its features can be read')
check(rec.changes == 1, f'only one change counted ({rec.changes})')
dup = R.validate_visit(new, rec, None, SPECIALTIES, PAYERS)
check(dup and dup[0].kind == 'duplicate' and dup[0].level == 'rejected'
      and dup[0].message == 'This visit is already in the file (visit 5).',
      f'validate_visit: exact copy -> "{dup[0].message if dup else "-"}"')
check(R.find_duplicate(rec, new) == new_uid and R.find_duplicate(rec, {**new, 'time_in_hospital': 7}) is None,
      'find_duplicate names the existing visit; any difference is not a duplicate')
check(not any(p.kind == 'duplicate' for p in R.validate_visit(R.visit_values(rec, new_uid), rec, new_uid,
                                                               SPECIALTIES, PAYERS)),
      'editing a visit without changes is not a duplicate of itself')
first = R.patient_visits(rec, '004521').index[0]
check(R.update_visit(rec, first, {**R.visit_values(rec, new_uid), 'source_visit_id': ''}, scorer) == []
      and len(rec.visits) == 5, 'an edit that would copy another visit changes nothing')

# A reader during a running edit never sees a half-updated state
stop, read_errors = threading.Event(), []


def reader():
    while not stop.is_set():
        try:
            # Several calls that must agree with each other are made under the records' lock
            with rec.lock:
                pv = R.patient_visits(rec, '004521')
                for u in pv.index[pv['status'] == 'scored']:
                    R.visit_features(rec, u)
                    R.visit_form_values(rec, u)
            R.summary(rec), R.patient_list(rec), R.new_visit_context(rec, '004521')
        except Exception as e:                   # noqa: BLE001
            read_errors.append(repr(e))
            return


readers = [threading.Thread(target=reader) for _ in range(2)]
for t in readers:
    t.start()
for i in range(6):
    u, _ = R.add_visit(rec, {**new, 'admission_date': pd.Timestamp('2025-07-01').date() + pd.Timedelta(days=i)}, scorer)
    vals = R.visit_values(rec, u)
    R.update_visit(rec, u, {**vals, 'time_in_hospital': 3 + i}, scorer)
    R.delete_visit(rec, u, scorer)
stop.set()
for t in readers:
    t.join()
check(not read_errors, f'reads during adds, edits and deletes never fail {read_errors[:1]}')
gone = R.patient_visits(rec, '004521').index[-1]
R.delete_visit(rec, gone, scorer)
n = len(rec.visits)
check(R.delete_visit(rec, gone, scorer) == [] and len(rec.visits) == n,
      'deleting a visit twice (double click) changes nothing the second time')

# Add -> export -> re-upload: identical risks; the lock doesn't block copying or pickling
rec = upload([visit(admission_date=d, time_in_hospital=2 + i) for i, d in enumerate(dates(4))])
R.add_visit(rec, new, scorer)
again = R.read_upload(R.export_excel(rec), 'visits_updated.xlsx', scorer, SPECIALTIES, PAYERS)


def risks(r):
    j = r.visits[['mrn']].join(r.derived[['visit_no', 'status', 'chance', 'n_earlier']]).sort_values(['mrn', 'visit_no'])
    return j.reset_index(drop=True)


check(risks(rec).equals(risks(again)), 'add -> export -> re-upload gives identical risks, status and earlier visits')
clone = pickle.loads(pickle.dumps(rec))
check(clone.lock is not rec.lock and risks(clone).equals(risks(rec)) and copy.deepcopy(rec).lock is not rec.lock,
      'Records can be pickled and copied (each copy gets its own lock)')
old = upload([visit()])
del old.__dict__['lock']                            # a Records object made before the lock existed
check(R.summary(old)['visits'] == 1 and hasattr(old, 'lock'), 'older Records objects get a lock on first use')

# ---------------------------------------------------------------------------
# Speed
# ---------------------------------------------------------------------------
def big_rows(n_patients, per_patient):
    out = []
    for p in range(n_patients):
        for j, day in enumerate(dates(per_patient)):
            out.append(visit(mrn=f'{p:06d}', admission_date=day, time_in_hospital=1 + (p + j) % 9,
                             diag_1=['428', '250.13', '414', '786'][j % 4], number_inpatient=j % 3))
    return out


def best_of(fn, n=3):
    times = []
    for _ in range(n):
        t = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t)
    return min(times), out


rec40 = upload(big_rows(1, 40))
uid = rec40.visits.index[5]
vals = R.visit_values(rec40, uid)
t40, _ = best_of(lambda: R.update_visit(rec40, uid, vals, scorer), 10)
check(t40 < 0.1, f'speed: recompute a 40-visit patient after an edit {t40 * 1000:.0f} ms (< 100 ms)')
data1k = xlsx(big_rows(250, 4))
t1k, rec1k = best_of(lambda: R.read_upload(data1k, 'v.xlsx', scorer, SPECIALTIES, PAYERS))
check(t1k < 1.5 and len(rec1k.visits) == 1000, f'speed: read_upload 1,000 visits {t1k:.2f} s (< 1.5 s)')
data10k = xlsx(big_rows(2500, 4))
t10k, rec10k = best_of(lambda: R.read_upload(data10k, 'v.xlsx', scorer, SPECIALTIES, PAYERS), 2)
check(t10k < 6 and len(rec10k.visits) == 10000, f'speed: read_upload 10,000 visits {t10k:.2f} s (< 6 s)')
te, _ = best_of(lambda: R.export_excel(rec1k))
check(te < 1.5, f'speed: export 1,000 visits {te:.2f} s (< 1.5 s)')
tt, _ = best_of(lambda: R.template_excel(SPECIALTIES, PAYERS))
check(tt < 0.5, f'speed: blank template {tt:.2f} s (< 0.5 s)')
tv, _ = best_of(lambda: (R.patient_list(rec10k), R.summary(rec10k)))
check(tv < 0.3, f'speed: patient list + summary for 10,000 visits {tv * 1000:.0f} ms (< 300 ms)')

# ---------------------------------------------------------------------------
# Nothing written to disk
# ---------------------------------------------------------------------------
after_disk = disk_state()
new_files = after_disk - before_disk
check(not new_files, 'nothing written to disk (temp working folder, data folders and data files in the project unchanged)'
      + (f': {sorted(new_files)[:3]}' if new_files else ''))

print(f'\n{"ALL PASSED" if not failures else f"{len(failures)} FAILED"}')
sys.exit(1 if failures else 0)
