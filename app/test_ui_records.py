"""
Headless test of the Patient records page (no browser needed).
Run from the project folder:  python3 app/test_ui_records.py

AppTest can't upload a file or click a table row, so the test opens files the way the page does
(records.read_upload on an in-memory Excel file) and puts them in st.session_state, and chooses visits
through the same session keys the table's selection sets. Real uploads and clicks are checked in Chrome.
Test-only: builds the files from the raw dataset's test-set patients (the app itself never reads them).
"""
import datetime as dt
import io
import logging
import os
import re
import sys
import time

import docx
import numpy as np
import pandas as pd
from streamlit.runtime.media_file_manager import MediaFileManager
from streamlit.testing.v1 import AppTest

logging.disable(logging.WARNING)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import records
from model import Scorer, load_artifacts
from schema import MED_STATUS, OTHER_MEDS

APP = os.path.join(HERE, 'app.py')
PROJECT = os.path.dirname(HERE)
DATA = os.path.join(PROJECT, 'processed_data')
failures = []


def check(condition, message):
    print(('PASS  ' if condition else 'FAIL  ') + message)
    if not condition:
        failures.append(message)


# ---------------------------------------------------------------------------
# Test files from test-set patients (template headers, codes as in the raw data)
# ---------------------------------------------------------------------------
model, calibration = load_artifacts()
scorer = Scorer(model, calibration)
X_train = pd.read_pickle(os.path.join(DATA, 'X_train.pkl'))
SPECIALTIES = ['Unknown'] + X_train['medical_specialty'].value_counts().index.tolist()
PAYERS = ['Unknown'] + X_train['payer_code'].value_counts().index.tolist()
TYPED_A1C = {'None': None, 'Norm': 6.5, '>7': 7.5, '>8': 9.0}
TYPED_GLUCOSE = {'None': None, 'Norm': 150, '>200': 250, '>300': 350}

raw = pd.read_csv(os.path.join(PROJECT, 'hospital_readmission_dataset', 'diabetic_data.csv'),
                  na_values=['?'], keep_default_na=False, low_memory=False)
kept = raw[~raw['discharge_disposition_id'].isin([11, 13, 14, 19, 20, 21])].reset_index(drop=True)
test_rows = kept.loc[pd.read_pickle(os.path.join(DATA, 'X_test.pkl')).index]
ok_rows = ((raw['gender'] != 'Unknown/Invalid') & raw['diag_1'].notna()
           & (raw['medical_specialty'].isna() | raw['medical_specialty'].isin(SPECIALTIES))
           & (raw['payer_code'].isna() | raw['payer_code'].isin(PAYERS))
           & ~raw['discharge_disposition_id'].isin([11, 13, 14, 19, 20, 21]))
clean_patients = raw.groupby('patient_nbr')['patient_nbr'].transform('size').eq(
    ok_rows.groupby(raw['patient_nbr']).transform('sum'))
counts = raw['patient_nbr'].map(raw['patient_nbr'].value_counts())
candidates = (raw[clean_patients & raw['patient_nbr'].isin(test_rows['patient_nbr']) & counts.between(5, 6)]
              ['patient_nbr'].drop_duplicates().sort_values())
PATIENT, OTHER, THIRD = (int(p) for p in candidates.iloc[[0, 1, 2]])


def visits_of(pid):
    return raw[raw['patient_nbr'] == pid].sort_values('encounter_id')


def template_rows(rows, mrn):
    """Raw rows -> template cells (one row per admission, 30 days apart)."""
    rows = rows.reset_index(drop=True)
    start = pd.Timestamp('2025-01-06')
    out = pd.DataFrame({
        'Record number (MRN)': mrn,
        'Admission date': [(start + pd.Timedelta(days=30 * i)).date() for i in range(len(rows))],
        'Visit ID': rows['encounter_id'],
        'Age (years)': rows['age'].str.extract(r'\[(\d+)')[0].astype(int) + 5,
        'Gender': rows['gender'], 'Race': rows['race'], 'Insurance': rows['payer_code'],
        'Admission type': rows['admission_type_id'], 'Admitted from': rows['admission_source_id'],
        'Discharged to': rows['discharge_disposition_id'], 'Admitting specialty': rows['medical_specialty'],
        'Length of stay (days)': rows['time_in_hospital'], 'Medications given': rows['num_medications'],
        'Lab tests': rows['num_lab_procedures'], 'Procedures': rows['num_procedures'],
        'Primary diagnosis (ICD-9)': rows['diag_1'], 'Secondary diagnosis (ICD-9)': rows['diag_2'],
        'Additional diagnosis (ICD-9)': rows['diag_3'], 'Total diagnoses': rows['number_diagnoses'],
        'Inpatient admissions, past year': rows['number_inpatient'],
        'Emergency visits, past year': rows['number_emergency'],
        'Outpatient visits, past year': rows['number_outpatient'],
        'HbA1c (%)': rows['A1Cresult'].map(TYPED_A1C), 'Max glucose (mg/dL)': rows['max_glu_serum'].map(TYPED_GLUCOSE),
        'Insulin': rows['insulin'], 'Metformin': rows['metformin'], 'Medication changed': rows['change'],
    })
    for med in OTHER_MEDS:
        out[records.COLUMNS[med].header] = rows[med]
    return out.astype(object).where(out.notna(), None)


def excel(frame):
    buffer = io.BytesIO()
    frame.to_excel(buffer, sheet_name='Visits', index=False)
    return buffer.getvalue()


def open_file(frame, name='visits.xlsx'):
    return records.read_upload(excel(frame), name, scorer, SPECIALTIES, PAYERS)


def form_values(row, date):
    """One raw row -> what a doctor types into the New visit form."""
    number = lambda v: None if pd.isna(v) else int(v)
    values = {f: number(row[f]) for f in (
        'admission_type_id', 'admission_source_id', 'discharge_disposition_id', 'time_in_hospital',
        'num_lab_procedures', 'num_procedures', 'num_medications', 'number_diagnoses',
        'number_outpatient', 'number_emergency', 'number_inpatient')}
    values.update({
        'admission_date': date, 'age': int(row['age'].strip('[').split('-')[0]) + 5, 'gender': row['gender'],
        'race': None if pd.isna(row['race']) else row['race'],
        'payer_code': None if pd.isna(row['payer_code']) else row['payer_code'],
        'medical_specialty': None if pd.isna(row['medical_specialty']) else row['medical_specialty'],
        'diag_1': '' if pd.isna(row['diag_1']) else str(row['diag_1']),
        'diag_2': '' if pd.isna(row['diag_2']) else str(row['diag_2']),
        'diag_3': '' if pd.isna(row['diag_3']) else str(row['diag_3']),
        'A1Cresult': TYPED_A1C[row['A1Cresult']], 'max_glu_serum': TYPED_GLUCOSE[row['max_glu_serum']],
        'change': row['change'], 'insulin': row['insulin'], 'metformin': row['metformin'],
        **{m: (None if row[m] == 'No' else row[m]) for m in OTHER_MEDS}})
    return values


def fill(at, values, p='rec_'):
    texts = {w.key for w in at.text_input}
    selects = {w.key for w in at.selectbox}
    for field, value in values.items():
        key = p + field
        if field == 'admission_date':
            at.date_input(key=key).set_value(value)
        elif key in texts:
            at.text_input(key=key).input(value)
        elif key in selects:
            at.selectbox(key=key).set_value(value)
        else:
            at.number_input(key=key).set_value(value)


# Reports are built only when clicked: keep the latest registered one, to build it in the test
latest_report = {}
_add_deferred = MediaFileManager.add_deferred


def _capture(self, data_callable, *args, **kwargs):
    if (kwargs.get('file_name') or '').endswith('.docx'):
        latest_report.update(make=data_callable, file_name=kwargs.get('file_name'))
    return _add_deferred(self, data_callable, *args, **kwargs)


MediaFileManager.add_deferred = _capture


def report_text():
    document = docx.Document(io.BytesIO(latest_report['make']()))
    lines = [p.text for p in document.paragraphs]
    lines += [' | '.join(c.text for c in row.cells) for t in document.tables for row in t.rows]
    return '\n'.join(lines)


def shown_percent(at):
    """(band, %) of the result panel, or (None, None)."""
    band = None
    for alert in list(at.error) + list(at.warning) + list(at.success):
        m = re.match(r'#{3,4} (?::material/\w+: )?(Low|Medium|High) risk', alert.value)
        if m:
            band = m.group(1)
    for block in at.markdown:
        m = re.search(r'^# :(red|orange|green)\[(< 1%|\d+%)\]$', block.value, re.M)
        if m and band:
            return band, m.group(2)
    return None, None


def primaries(at):
    """Primary buttons drawn on the screen (normal buttons, form buttons, download buttons)."""
    count = sum(1 for b in at.button if b.proto.type == 'primary' and not b.proto.disabled)
    count += sum(1 for d in at.get('download_button') if d.proto.type == 'primary')
    return count


def all_text(at):
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption] + [b.label for b in at.button]
    parts += [e.value for e in list(at.error) + list(at.warning) + list(at.info) + list(at.success)]
    parts += [t.label for t in at.tabs]
    return '\n'.join(parts)


def new_app(rec=None, **state):
    at = AppTest.from_file(APP, default_timeout=180)
    if rec is not None:
        at.session_state['records'] = rec
    for k, v in state.items():
        at.session_state[k] = v
    return at.run()


def submit(at, label='Predict readmission risk'):
    return [b for b in at.button if b.label == label][0].click().run()


def click(at, key):
    return at.button(key=key).click().run()


ALL = visits_of(PATIENT)
MRN = '00' + str(PATIENT)                  # leading zeros are kept
n_all = len(ALL)
earlier_frame = template_rows(ALL.iloc[:-1], MRN)    # the file: every visit but the last
full_frame = template_rows(ALL, MRN)                 # the same patient with the last visit in the file
new_date = (pd.Timestamp('2025-01-06') + pd.Timedelta(days=30 * (n_all - 1))).date()

# ---------------------------------------------------------------------------
# 1. No file: upload screen, blank template, nothing else
# ---------------------------------------------------------------------------
at = new_app()
check(not at.exception, 'Patient records loads without exceptions (default page)')
check(any('Open patient records' in m.value for m in at.markdown) and len(at.get('file_uploader')) == 1,
      'no file: upload box shown')
check(any(d.proto.label == 'Download blank template' for d in at.get('download_button')),
      'no file: "Download blank template" button')
check(primaries(at) == 0, 'no file: no primary button (nothing to do but upload)')
check(any('Research prototype' in c.value for c in at.caption), 'clinical disclaimer visible')
template = records.template_excel(SPECIALTIES, PAYERS)
check(pd.read_excel(io.BytesIO(template), sheet_name=0).columns[0] == 'Record number (MRN)',
      'blank template has the expected first column')

# File error: what happened + Try again
try:
    records.read_upload(template, 'blank.xlsx', scorer, SPECIALTIES, PAYERS)
    upload_error = None
except records.UploadError as e:
    upload_error = e.problems
at = new_app(upload_error=upload_error)
check(upload_error is not None and any(e.value for e in at.error) and any(b.label == 'Try again' for b in at.button),
      f"file error shows what happened and a Try again button ({at.error[0].value if at.error else ''})")
[b for b in at.button if b.label == 'Try again'][0].click().run()
check(not at.error and 'upload_error' not in at.session_state, 'Try again clears the error')

# ---------------------------------------------------------------------------
# 2. Main path: one-patient file -> New visit form open -> fill -> Predict -> result
# ---------------------------------------------------------------------------
t = time.perf_counter()
rec = open_file(earlier_frame)
open_seconds = time.perf_counter() - t
at = new_app(rec)
check(not at.exception, f'one-patient file opens without exceptions (file read + scored in {open_seconds:.2f} s)')
check(at.session_state['selected_mrn'] == MRN, f'one-patient file goes straight to the patient ({MRN})')
check(any(b.label == 'Predict readmission risk' for b in at.button) and len(at.tabs) >= 2
      and at.tabs[0].label.endswith('New visit') and f'Earlier visits ({n_all - 1})' in at.tabs[1].label,
      f'patient screen: tabs New visit / Earlier visits ({n_all - 1}), New visit form open')
check(any('Ready' in m.value for m in at.markdown)
      and any(f"{n_all - 1} earlier visits in the file" in m.value for m in at.markdown),
      f'right column says the risk will use the {n_all - 1} earlier visits')
check(shown_percent(at) == (None, None), 'no result before Predict')
check(at.date_input(key='rec_admission_date').value == dt.date.today(), 'admission date defaults to today')
last = ALL.iloc[-2]
carried = (at.selectbox(key='rec_gender').value == last['gender']
           and at.selectbox(key='rec_race').value == (None if pd.isna(last['race']) else last['race']))
check(carried and any('From the last visit in the file'.lower() in c.value.lower() for c in at.caption),
      'Gender and Race copied from the last visit in the file, with a caption')
clinical_empty = all(at.number_input(key='rec_' + f).value is None for f in ('age', 'time_in_hospital', 'num_medications'))
check(clinical_empty and at.text_input(key='rec_diag_1').value == '', 'clinical fields start empty')
check(primaries(at) == 1, 'patient screen: exactly one primary button (Predict readmission risk)')
check(not re.search(r'shap|feature', all_text(at), re.I), 'patient screen: no "SHAP" / "feature" text')

# Missing fields: one line, nothing added
submit(at)
check(any(e.value.startswith(('Still to fill in', '17 required', '16 required')) or 'required fields' in e.value
          for e in at.error) and len(records.patient_visits(at.session_state['records'], MRN)) == n_all - 1,
      'Predict with empty fields: missing-field message, no visit added')

new_values = form_values(ALL.iloc[-1], new_date)
fill(at, new_values)
t = time.perf_counter()
submit(at)
predict_seconds = time.perf_counter() - t
rec = at.session_state['records']
pv = records.patient_visits(rec, MRN)
uid = at.session_state['shown_uid']
band, pct = shown_percent(at)
check(not at.exception and len(pv) == n_all and uid in pv.index,
      f'Predict adds the visit (visit {n_all}) in {predict_seconds:.2f} s')
check((band, pct) == (pv.loc[uid, 'band'], pv.loc[uid, 'percent']),
      f"result shown = patient_visits() for the new visit ({band} {pct})")
check(int(pv.loc[uid, 'n_earlier']) == n_all - 1 and any(f'uses {n_all - 1} earlier visits' in c.value for c in at.caption),
      f'new visit uses the {n_all - 1} earlier visits, and the status line says so')
full = open_file(full_frame)
full_pv = records.patient_visits(full, MRN)
check(full_pv['percent'].iloc[-1] == pct, f'same % as when the visit is already in the file ({full_pv["percent"].iloc[-1]})')
check(not len(at.toast) and any(c.value.startswith(f'Visit {n_all} added for this session.') and 'Nothing is saved' in c.value
                                for c in at.caption),
      'after Predict: no toast (it would cover the header buttons); one line under Predict says it was added, '
      'and that nothing is saved')
check(at.number_input(key='rec_age').value is None and at.text_input(key='rec_diag_1').value == ''
      and at.selectbox(key='rec_gender').value == new_values['gender'],
      'form cleared for another visit (Gender kept from the last visit)')
check(f'Earlier visits ({n_all})' in at.tabs[1].label, f'the new visit is now an earlier visit ({at.tabs[1].label})')
check(primaries(at) == 1, 'after Predict: still exactly one primary button')
check(not re.search(r'shap|feature', all_text(at), re.I), 'after Predict: no "SHAP" / "feature" text')

# Report for the record visit: same %, record number and visit number, MRN in the file name
reports = [d for d in at.get('download_button') if d.proto.label == 'Download report']
text = report_text() if reports else ''
check(len(reports) == 1 and f'Record number {MRN} · Visit {n_all} of {n_all}' in text
      and f'{pct}  30-day readmission chance' in text and f'risk uses {n_all - 1} earlier visits' in text,
      'report: record number, visit number, earlier visits used and the same %')
check(re.fullmatch(rf'readmission_risk_report_{MRN}_visit{n_all}_\d{{4}}-\d{{2}}-\d{{2}}_\d{{4}}\.docx',
                   latest_report.get('file_name') or '') is not None,
      f"report file name has the record number and visit ({latest_report.get('file_name')})")
check(not re.search(r'shap|feature', text, re.I), 'report: no "SHAP" / "feature" text')

# Two new visits in a row: the second uses the first
second = {**form_values(ALL.iloc[-1], new_date + dt.timedelta(days=20)), 'time_in_hospital': 9}
fill(at, second)
submit(at)
rec = at.session_state['records']
pv = records.patient_visits(rec, MRN)
uid2 = at.session_state['shown_uid']
check(uid2 != uid and len(pv) == n_all + 1 and int(pv.loc[uid2, 'n_earlier']) == n_all
      and shown_percent(at)[1] == pv.loc[uid2, 'percent'],
      f'second new visit uses the first one too ({n_all} earlier visits, {pv.loc[uid2, "percent"]})')

# Double click on Predict: the second click (same values, straight after) adds nothing and shows nothing
fill(at, second)
submit(at)
pv = records.patient_visits(at.session_state['records'], MRN)
check(not at.exception and len(pv) == n_all + 1 and not any('already' in w.value for w in at.warning)
      and not any('went wrong' in e.value for e in at.error),
      f'double click on Predict: the visit is added once, no warning, no error ({len(pv)} visits)')
# Predict on the same visit again later: one-line warning under Predict, that visit shown, nothing added
at.session_state['last_add_at'] = -1e9
at.run()
fill(at, second)
submit(at)
pv = records.patient_visits(at.session_state['records'], MRN)
check(not at.exception and len(pv) == n_all + 1 and at.session_state['shown_uid'] == uid2
      and any('already in the file' in w.value for w in at.warning),
      'same visit again: "already in the file" warning under Predict, the existing visit is shown, nothing added')

# Tab round trip: values typed on New visit are still there (and used) after looking at Earlier visits
new_label, earlier_label = at.tabs[0].label, at.tabs[1].label
at.number_input(key='rec_age').set_value(71).run()
at.session_state['patient_tab'] = earlier_label
at.run()
at.session_state['patient_tab'] = new_label
at.run()
check(not at.exception and at.number_input(key='rec_age').value == 71,
      'New visit -> Earlier visits -> New visit keeps the typed values (shown = what Predict uses)')
at.number_input(key='rec_age').set_value(None).run()

# ---------------------------------------------------------------------------
# 3. Earlier visits: table, edit (later visits re-scored), delete (asks first)
# ---------------------------------------------------------------------------
earlier_label = at.tabs[1].label
v2 = pv.index[1]
at.session_state['patient_tab'] = earlier_label
at.session_state['selected_uid'] = v2
at.run()
check(not at.exception and len(at.dataframe) >= 1 and any('Visit 2 of' in c.value for c in at.caption),
      'Earlier visits tab: visit table and the chosen visit (visit 2) on the right')
check(primaries(at) == 1, 'Earlier visits tab: one primary button (the New visit form stays open in its tab)')
before = pv['percent'].copy()
click(at, 'edit_visit')
check(any(m.value.endswith('Edit visit 2 (admitted ' + m.value.split('(admitted ')[-1]) for m in at.markdown
          if 'Edit visit 2' in m.value) and any(b.label == 'Save changes' for b in at.button),
      'Edit visit opens visit 2 with Save changes')
check(primaries(at) == 1 and not any(b.label == 'Predict readmission risk' for b in at.button),
      'edit screen: exactly one primary button (Save changes)')
check(at.number_input(key='ed_time_in_hospital').value == int(ALL.iloc[1]['time_in_hospital']),
      'edit form is filled with the visit\'s values')
at.number_input(key='ed_time_in_hospital').set_value(14)
at.number_input(key='ed_number_inpatient').set_value(5)
submit(at, 'Save changes')
rec = at.session_state['records']
pv = records.patient_visits(rec, MRN)
changed = [int(n) for n in pv['visit_no'] if pv.loc[pv.index[pv['visit_no'] == n][0], 'percent'] != before.iloc[int(n) - 1]]
check(not at.exception and 'editing_uid' not in at.session_state and any(c > 2 for c in changed),
      f'Save changes re-scores later visits (risk changed for visits {changed})')
toasts = [str(t.value) for t in at.toast]
check(any(t.startswith('Visit 2 saved. Risk updated for visits 2') for t in toasts),
      f'toast names the re-scored visits ({toasts})')
check(at.session_state['patient_tab'].startswith(':material/history:'), 'after saving, back on Earlier visits')

# Delete: asks first; Cancel keeps; confirm re-scores
n_before = len(pv)
click(at, 'delete_visit')
asked = any(b.key == 'delete_confirm' for b in at.button) and any("can't be undone" in m.value for m in at.markdown)
check(asked, 'Delete visit asks first, naming the admission')
check(primaries(at) == 2, 'delete pop-up: its confirming button is the only primary besides the page one')
click(at, 'delete_cancel')
check(len(records.patient_visits(at.session_state['records'], MRN)) == n_before, 'Cancel keeps the visit')
click(at, 'delete_visit')
click(at, 'delete_confirm')
pv_after = records.patient_visits(at.session_state['records'], MRN)
check(not at.exception and len(pv_after) == n_before - 1, f'confirming deletes the visit ({n_before} -> {len(pv_after)} visits)')

# ---------------------------------------------------------------------------
# 4. Blocked: an earlier visit needs fixing -> warning, Predict blocked, no result
# ---------------------------------------------------------------------------
broken = earlier_frame.copy()
broken.loc[1, 'Length of stay (days)'] = None
rec = open_file(broken)
at = new_app(rec)
pv = records.patient_visits(rec, MRN)
check(any('needs fixing' in w.value and 'Length of stay' in w.value for w in at.warning)
      and any(b.label == 'Predict readmission risk' and b.proto.disabled for b in at.button),
      'earlier visit needs fixing: warning on the right and Predict blocked')
check(shown_percent(at) == (None, None), 'blocked: no result shown')
click(at, 'edit_blocking')
check(any('Edit visit 2' in m.value for m in at.markdown), 'blocked: Edit visit opens the visit to fix')
at.number_input(key='ed_time_in_hospital').set_value(3)
submit(at, 'Save changes')
ctx = records.new_visit_context(at.session_state['records'], MRN)
check(not ctx['blocking'] and (records.patient_visits(at.session_state['records'], MRN)['status'] == 'scored').all(),
      'fixing the visit scores it and the visits after it, and unblocks Predict')

# Not-scored visit (hospice) shows a note without a %
hospice = earlier_frame.copy()
hospice.loc[1, 'Discharged to'] = 13
rec = open_file(hospice)
pv = records.patient_visits(rec, MRN)
at = new_app(rec, patient_tab=':material/history: Earlier visits', selected_uid=pv.index[1])
check(any('Not scored' in i.value and 'hospice' in i.value.lower() for i in at.info) and shown_percent(at) == (None, None),
      'death/hospice visit: "Not scored" note, no %')

# ---------------------------------------------------------------------------
# 5. Several patients: list with search
# ---------------------------------------------------------------------------
multi = pd.concat([earlier_frame, template_rows(visits_of(OTHER), str(OTHER)),
                   template_rows(visits_of(THIRD), str(THIRD))], ignore_index=True)
rec = open_file(multi, 'ward.xlsx')
at = new_app(rec)
check(not at.exception and 'selected_mrn' not in at.session_state and any('Patients' in m.value for m in at.markdown),
      'file with several patients: patient list first')
check(any('3 patients' in m.value for m in at.markdown) and len(at.dataframe) == 1, 'patient list: counts and table')
check(primaries(at) == 0, 'patient list: no primary button')
at.text_input(key='patient_search').input(str(OTHER)[-4:]).run()
check(any(f'1 of 3 patients' in c.value for c in at.caption), 'search by record number filters the list')
at.text_input(key='patient_search').input('zzz').run()
check(any('No patient has a record number containing "zzz"' in i.value for i in at.info), 'no match: says so')
at.session_state['selected_mrn'] = str(OTHER)
at.run()
check(any(b.label == 'All patients' for b in at.button) and any(b.label == 'Predict readmission risk' for b in at.button),
      'choosing a patient opens the patient screen, with All patients to go back')
click(at, 'all_patients')
check('selected_mrn' not in at.session_state, 'All patients goes back to the list')

# Open another file: no question, back to the upload screen
click(at, 'open_another')
check('records' not in at.session_state and len(at.get('file_uploader')) == 1, 'Open another file goes back to upload')

# ---------------------------------------------------------------------------
# 6. Quick check still works next to it, and values survive switching pages
# ---------------------------------------------------------------------------
at = new_app(open_file(earlier_frame))
at.switch_page('views/quick_check.py').run()
at.number_input(key='in_age').set_value(61).run()          # typed, not predicted
at.switch_page('views/patients.py').run()
at.number_input(key='rec_age').set_value(58).run()          # typed on the New visit form, not predicted
at.switch_page('views/quick_check.py').run()
check(at.number_input(key='in_age').value == 61 and 'records' in at.session_state and 'prediction' not in at.session_state,
      'switching pages keeps values typed on Quick check (not yet predicted) and the open file')
at.switch_page('views/patients.py').run()
check(at.number_input(key='rec_age').value == 58, 'switching pages keeps values typed on the New visit form')

print()
print('All checks passed' if not failures else f'{len(failures)} check(s) failed')
sys.exit(1 if failures else 0)
