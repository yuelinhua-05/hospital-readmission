"""
Headless smoke test of the page (no browser needed).
Run from the project folder:  python3 app/test_app.py
"""
import io
import logging
import os
import re
import sys

import docx
from streamlit.runtime.media_file_manager import MediaFileManager
from streamlit.testing.v1 import AppTest

logging.disable(logging.WARNING)   # hide Streamlit's "bare mode" warnings

APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'app.py')
failures = []


def check(condition, message):
    print(('PASS  ' if condition else 'FAIL  ') + message)
    if not condition:
        failures.append(message)


def result(at):
    """(band, % chance) shown after Predict, or (None, None) if no prediction is shown."""
    band = None
    for alert in list(at.error) + list(at.warning) + list(at.success):
        m = re.match(r'#{3,4} (?::material/\w+: )?(Low|Medium|High) risk', alert.value)
        if m:
            band = m.group(1)
    pct = None
    for block in at.markdown:
        m = re.search(r'^# :(red|orange|green)\[(< 1|\d+)%\]$', block.value, re.M)
        if m:
            pct = 0 if m.group(2) == '< 1' else int(m.group(2))
    return (band, pct) if band else (None, None)


def click(at, label):
    return [b for b in at.button if b.label == label][0].click().run()


def reset(at):
    """Reset form asks first (pop-up): click it, then confirm."""
    click(at, 'Reset form')
    confirm = [b for b in at.button if b.key == 'reset_confirm']
    return confirm[0].click().run() if confirm else at


def predict(at):
    return at.button(key='predict').click().run()


# The report is built only when its button is clicked (a deferred download). AppTest throws its
# media store away after each run, so keep the latest registered report here to build it in the test.
latest_report = {}
_add_deferred = MediaFileManager.add_deferred


def _capture_report(self, data_callable, *args, **kwargs):
    latest_report.update(make=data_callable, file_name=kwargs.get('file_name'))
    return _add_deferred(self, data_callable, *args, **kwargs)


MediaFileManager.add_deferred = _capture_report


def report_button(at):
    return [d for d in at.get('download_button') if d.proto.label == 'Download report']


def report_text():
    """Build the report the button would download; return its text (paragraphs + table cells)."""
    document = docx.Document(io.BytesIO(latest_report['make']()))
    lines = [p.text for p in document.paragraphs]
    lines += [' | '.join(c.text for c in row.cells) for t in document.tables for row in t.rows]
    lines += [p.text for p in document.sections[0].footer.paragraphs]
    return '\n'.join(lines)


def page_reasons(at, title):
    """'Label: value' lines of the page's Raising / Lowering risk list."""
    block = [m.value for m in at.markdown if title in m.value][0]
    return [re.sub(r'\*\*(.+?):\*\* ', r'\1: ', line[2:]) for line in block.splitlines()[1:]]


# A typical patient, used to fill in every required field
TYPICAL = {
    'age': 75, 'gender': 'Female', 'admission_type_id': 1, 'admission_source_id': 7,
    'discharge_disposition_id': 1, 'time_in_hospital': 4, 'num_lab_procedures': 43,
    'num_procedures': 1, 'num_medications': 16, 'diag_1': '428', 'diag_2': '250.02',
    'number_diagnoses': 8, 'number_inpatient': 0, 'number_emergency': 0,
    'number_outpatient': 0, 'change': 'No',   # HbA1c and glucose blank = not tested
    'insulin': 'No', 'metformin': 'No', 'prior_admissions': 'No',   # first admission
}
# The same patient, but with one earlier admission (details used only when the answer is Yes)
RETURNING = {
    'prior_admissions': 'Yes', 'n_prior_enc': 1, 'prior_los_sum': 5, 'prior_emerg_adm': 1,
    'last_time_in_hospital': 5, 'last_num_medications': 12, 'last_number_inpatient': 0,
    'last_discharge_disposition_id': 3, 'last_on_insulin': 'Yes',
    'last_diag_1': '428', 'last_diag_2': '250.02',
}


def fill(at, **changes):
    """Fill the form with TYPICAL values plus any changes (does not click Predict)."""
    for field, value in {**TYPICAL, **changes}.items():
        key = 'in_' + field
        if 'diag_' in field:
            at.text_input(key=key).input(value)
        elif field == 'prior_admissions':
            at.radio(key=key).set_value(value)
        elif isinstance(value, str) or field.endswith('_id'):
            at.selectbox(key=key).set_value(value)
        else:
            at.number_input(key=key).set_value(value)


# Realistic patients for the tests (test-only: the app itself never reads the dataset or the test set).
# Held-out test-set encounters as a doctor would type them in, earlier admissions included.
import numpy as np
import pandas as pd
from features import MED_COLS, history_inputs

PROJECT = os.path.dirname(os.path.dirname(APP))
TYPED_A1C = {'None': None, 'Norm': 6.5, '>7': 7.5, '>8': 9.0}          # a typical value inside each band
TYPED_GLUCOSE = {'None': None, 'Norm': 150, '>200': 250, '>300': 350}


def test_set_patients(n_first, n_returning):
    """Form values for a fixed sample of test-set encounters: n_first first admissions and
    n_returning returning patients (same rules as notebook 01 for the earlier admissions)."""
    raw = pd.read_csv(os.path.join(PROJECT, 'hospital_readmission_dataset', 'diabetic_data.csv'),
                      na_values=['?'], keep_default_na=False, low_memory=False)
    raw = raw[~raw['discharge_disposition_id'].isin([11, 13, 14, 19, 20, 21])].reset_index(drop=True)
    raw = raw.join(history_inputs(raw))
    X_train = pd.read_pickle(os.path.join(PROJECT, 'processed_data', 'X_train.pkl'))
    rows = raw.loc[pd.read_pickle(os.path.join(PROJECT, 'processed_data', 'X_test.pkl')).index]
    # Only what a doctor can enter: known gender, a primary diagnosis, specialty/insurer in the lists
    rows = rows[(rows['gender'] != 'Unknown/Invalid') & rows['diag_1'].notna()
                & (rows['medical_specialty'].isna() | rows['medical_specialty'].isin(X_train['medical_specialty']))
                & (rows['payer_code'].isna() | rows['payer_code'].isin(X_train['payer_code']))
                & ((rows['n_prior_enc'] == 0) | rows['last_diag_1'].notna())]
    picked = pd.concat([rows[rows['n_prior_enc'] == 0].sample(n_first, random_state=42),
                        rows[rows['n_prior_enc'] > 0].sample(n_returning, random_state=42)])
    return [row_to_form(r) for _, r in picked.iterrows()]


def row_to_form(row):
    """A raw row -> the values a doctor would type into the form."""
    text = lambda v: '' if pd.isna(v) else str(v)
    number = lambda v: int(v) if not pd.isna(v) else None
    values = {f: number(row[f]) for f in (
        'admission_type_id', 'admission_source_id', 'discharge_disposition_id', 'time_in_hospital',
        'num_lab_procedures', 'num_procedures', 'num_medications', 'number_diagnoses',
        'number_outpatient', 'number_emergency', 'number_inpatient')}
    values.update({
        'age': int(row['age'].strip('[').split('-')[0]) + 5, 'gender': row['gender'],
        'race': None if pd.isna(row['race']) else row['race'],
        'payer_code': None if pd.isna(row['payer_code']) else row['payer_code'],
        'medical_specialty': None if pd.isna(row['medical_specialty']) else row['medical_specialty'],
        'diag_1': text(row['diag_1']), 'diag_2': text(row['diag_2']), 'diag_3': text(row['diag_3']),
        'A1Cresult': TYPED_A1C[row['A1Cresult']], 'max_glu_serum': TYPED_GLUCOSE[row['max_glu_serum']],
        'change': row['change'],
        **{m: row[m] for m in MED_COLS},
    })
    if row['n_prior_enc'] == 0:
        values['prior_admissions'] = 'No'
        return values
    values.update({
        'prior_admissions': 'Yes',
        **{f: int(row[f]) for f in ('n_prior_enc', 'prior_los_sum', 'prior_emerg_adm', 'last_time_in_hospital',
                                    'last_num_medications', 'last_number_inpatient',
                                    'last_discharge_disposition_id')},
        'last_on_insulin': 'Yes' if row['last_on_insulin'] == 1 else 'No',
        'd1_seen_earlier': 'Yes' if row['d1_seen_earlier'] == 1 else 'No',
        'last_diag_1': text(row['last_diag_1']), 'last_diag_2': text(row['last_diag_2']),
        'last_diag_3': text(row['last_diag_3'])})
    return values


def fill_values(at, values):
    """Clear the form (Reset), then type in a whole patient (does not click Predict)."""
    reset(at)
    selects = {w.key for w in at.selectbox}
    texts = {w.key for w in at.text_input}
    for field, value in values.items():
        key = 'in_' + field
        if key in texts:
            at.text_input(key=key).input(value)
        elif field == 'prior_admissions':
            at.radio(key=key).set_value(value)
        elif key in selects:
            at.selectbox(key=key).set_value(value)
        else:
            at.number_input(key=key).set_value(value)


PATIENTS = test_set_patients(n_first=6, n_returning=6)   # fixed sample (random_state=42)

at = AppTest.from_file(APP, default_timeout=180).run()
at.switch_page('views/quick_check.py').run()   # Patient records is the default page

# 1. First load: every field empty, no result
check(not at.exception, 'page loads without exceptions')
empty = (all(sb.value is None for sb in at.selectbox) and all(n.value is None for n in at.number_input)
         and all(t.value == '' for t in at.text_input))
check(empty, f'all {len(at.selectbox) + len(at.number_input) + len(at.text_input)} fields start empty')
check(result(at) == (None, None), 'no prediction before clicking Predict')
check(any('No prediction yet' in m.value for m in at.markdown), 'empty state explains what to do')
check(any('Research prototype' in c.value for c in at.caption), 'clinical disclaimer visible')
check(not report_button(at), 'no report download before a prediction')
check(not any(b.label == 'Load example patient' for b in at.button), 'no "Load example patient" button')

# 2. Predict with empty fields: error naming the missing fields, no result
predict(at)
missing_error = [e.value for e in at.error if 'required fields' in e.value or e.value.startswith('Still to fill in')]
check(missing_error == ['18 required fields (:red[*]) are still empty, starting with Age.'],
      f'Predict with empty fields: one short line with the count and where to start ({missing_error})')
check(not report_button(at), 'no report download with a missing-field error')
check(result(at) == (None, None), 'no prediction while required fields are missing')

# 2b. Only a few fields missing: they are named, like the form labels
fill(at)
at.number_input(key='in_number_diagnoses').set_value(None)
at.selectbox(key='in_change').set_value(None)
predict(at)
missing_error = [e.value for e in at.error if e.value.startswith('Still to fill in')]
check(missing_error == ['Still to fill in (:red[*]): Total diagnoses and Medication changed.'] and result(at) == (None, None),
      f'Predict with 2 fields missing names them ({missing_error})')

# 3. Fill in a typical patient (optional fields left blank) and predict
fill(at)
predict(at)
band, pct = result(at)
check(not at.exception and band is not None, f'Predict shows a band and % ({band}, {pct}%)')
colour_ok = any(('# :' + {'High': 'red', 'Medium': 'orange', 'Low': 'green'}[band] + '[') in m.value for m in at.markdown)
check(colour_ok, f'% is coloured to match the band ({band})')
check(not any('required fields' in e.value or e.value.startswith('Still to fill in') for e in at.error),
      'no missing-field error once filled in')
check(pct is not None and any('in 100' in c.value and 'average diabetic inpatient' in c.value for c in at.caption),
      'chance of readmission (big number) and percentile (small line) shown')
check(any('How to read this' in c.value for c in at.caption), 'trust note visible')
check(any('Raising risk' in m.value for m in at.markdown) and any('Lowering risk' in m.value for m in at.markdown),
      'raising and lowering factor lists shown')

# 3b. Downloadable report: same result as the page, plain language, built in memory
buttons = report_button(at)
check(len(buttons) == 1 and buttons[0].proto.type == 'secondary' and buttons[0].proto.icon == ':material/download:',
      'secondary "Download report" button with an icon after Predict')
check(re.fullmatch(r'readmission_risk_report_\d{4}-\d{2}-\d{2}_\d{4}\.docx', latest_report.get('file_name') or '')
      is not None, f"report file name has the date and time ({latest_report.get('file_name')})")
text = report_text()
check('30-day readmission risk report' in text and 'Research prototype: not validated for clinical use' in text,
      'report has the title and the clinical disclaimer')
check(f"{'< 1' if pct == 0 else pct}%  30-day readmission chance" in text and f'{band} risk.' in text,
      f'report shows the same % and band as the page ({pct}%, {band})')
same_reasons = all(line in text for line in page_reasons(at, 'Raising risk') + page_reasons(at, 'Lowering risk')
                   if line != 'Nothing stands out')
check(same_reasons, 'report lists the same top reasons as the page')
check(all(h in text for h in ('Why this result', 'All factors', 'Patient details entered', 'How much to trust this')),
      'report has result, reasons, all factors, patient details and trust sections')
check('Primary | 428 (Circulatory)' in text and 'HbA1c | Not tested' in text and 'Age | 75 years' in text,
      'report shows the details entered in plain language with units (blank lab = not tested)')
check(not re.search(r'shap|log-odds|feature|probability|will be readmitted', text, re.I),
      'report has no ML jargon and no unhedged wording')

# 3c. Report page breaks: sections are never cut off from each other
document = docx.Document(io.BytesIO(latest_report['make']()))
headings = [p for p in document.paragraphs if p.style.name.startswith('Heading')]
check(len(headings) >= 5 and all(p.paragraph_format.keep_with_next for p in headings),
      f'report: all {len(headings)} headings keep with the content after them')
W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
starts = {p.text: p.paragraph_format.page_break_before for p in headings}
check(starts.get('All factors') and starts.get('Patient details entered')
      and not any(v for k, v in starts.items() if k not in ('All factors', 'Patient details entered')),
      'report: All factors and Patient details entered each start on a new page (and nothing else does)')
rows_ok = all(row._tr.find(f'{W}trPr/{W}cantSplit') is not None for t in document.tables for row in t.rows)
check(rows_ok, 'report: no table row splits across pages')
trust, why, factors, details = document.tables   # report order: result, trust, why, all factors, details
check(len(why.columns) == 2 and 'Raising risk' in why.cell(0, 0).text and 'Lowering risk' in why.cell(0, 1).text,
      'report: raising and lowering risk side by side')
usable = (document.sections[0].page_width - document.sections[0].left_margin - document.sections[0].right_margin)
check(all(sum(c.width for c in t.columns) <= usable + 1 for t in document.tables),
      'report: every table fits inside the page margins')
check(factors.rows[0]._tr.find(f'{W}trPr/{W}tblHeader') is not None,
      'report: the All factors table repeats its header row on each page')
check(all(p.paragraph_format.keep_with_next for row in trust.rows[:-1] for c in row.cells for p in c.paragraphs),
      'report: the trust table stays on one page')
group_rows = [i for i, row in enumerate(details.rows) if len({c._tc for c in row.cells}) == 1]
ends = [g - 1 for g in group_rows[1:]] + [len(details.rows) - 1]
keeps = [details.rows[i].cells[0].paragraphs[0].paragraph_format.keep_with_next for i in range(len(details.rows))]
check(all(keeps[i] for i in range(len(keeps)) if i not in ends) and not any(keeps[i] for i in ends),
      f'report: each of the {len(group_rows)} patient-details groups stays whole, breaking only between groups')

# 4. Band matches the % (Low < 8, Medium 8-14, High >= 15)
expected = 'High' if pct >= 15 else 'Medium' if pct >= 8 else 'Low'
check(band == expected, f'band matches the % ({pct}% -> {expected})')

# 5. Realistic patients (test set, typed in): Predict -> result; the report matches the page
for i, values in enumerate(PATIENTS[:3] + PATIENTS[6:9]):
    fill_values(at, values)
    cleared = result(at) == (None, None) and not report_button(at)   # reset removed the old result
    predict(at)
    band, pct = result(at)
    kind = 'returning' if values['prior_admissions'] == 'Yes' else 'first admission'
    check(cleared and not at.exception and band is not None,
          f'patient {i + 1} ({kind}): old result cleared, new result after Predict ({band}, {pct}%)')
    text = report_text() if report_button(at) else ''
    same_reasons = all(line in text for line in page_reasons(at, 'Raising risk') + page_reasons(at, 'Lowering risk')
                       if line != 'Nothing stands out')
    check(f"{'< 1' if pct == 0 else pct}%  30-day readmission chance" in text and f'{band} risk.' in text
          and same_reasons, f'patient {i + 1} ({kind}): report has the same %, band and reasons as the page')
    page_text = ' '.join(m.value for m in list(at.markdown) + list(at.caption))
    check('Example patient' not in page_text and 'Example patient' not in text,
          f'patient {i + 1}: no "Example patient" text on the page or in the report')

# 6. Input problem: an invalid ICD-9 code warns but still gives a result
at.text_input(key='in_diag_1').input('abc')
predict(at)
check(any('ICD-9' in w.value for w in at.warning), 'invalid ICD-9 code shows a warning')
check(result(at)[0] is not None, 'result still shown with an invalid code')

# 7. Reset empties every field and clears the result
reset(at)
empty = (all(sb.value is None for sb in at.selectbox) and all(n.value is None for n in at.number_input)
         and all(t.value == '' for t in at.text_input))
check(empty and result(at) == (None, None), 'reset form empties every field and clears the result')
check(not report_button(at), 'reset removes the report download')

# 8. A clearly high-risk patient -> High; a clearly low-risk one -> Low
fill(at, number_inpatient=6, number_emergency=4, discharge_disposition_id=3)   # SNF discharge
predict(at)
check(result(at)[0] == 'High', f'many prior admissions + SNF discharge -> High ({result(at)})')

reset(at)
fill(at, age=35, diag_1='715', diag_2='', admission_type_id=3)   # osteoarthritis, elective
predict(at)
check(result(at)[0] == 'Low', f'young, elective, no prior visits -> Low ({result(at)})')

# 9. Typed values -> the dataset's bands (boundaries included)
from features import a1c_band, age_band, glucose_band
check([age_band(a) for a in (0, 9, 10, 75, 89, 90, 100)] ==
      ['[0-10)', '[0-10)', '[10-20)', '[70-80)', '[80-90)', '[90-100)', '[90-100)'], 'age in years -> 10-year band')
check([a1c_band(v) for v in (None, 5.5, 7.0, 7.1, 8.0, 8.1)] == ['None', 'Norm', 'Norm', '>7', '>7', '>8'],
      'HbA1c % -> band (blank = not tested)')
check([glucose_band(v) for v in (None, 120, 200, 201, 300, 301)] == ['None', 'Norm', 'Norm', '>200', '>200', '>300'],
      'glucose mg/dL -> band (blank = not tested)')

# 10. A typed HbA1c / glucose changes the inputs the model sees, and still predicts
reset(at)
fill(at, A1Cresult=9.2, max_glu_serum=350)
predict(at)
check(result(at)[0] is not None and not at.exception, f'typed HbA1c 9.2% and glucose 350 mg/dL predict ({result(at)})')

# 11. Editing the form after Predict doesn't change the report (it uses the saved prediction)
at.number_input(key='in_age').set_value(30).run()
text = report_text()
check('75 years' in text and '30 years' not in text, 'report keeps the predicted details after the form is edited')

# 13. A prediction saved by an older version of the page is dropped, not a crash
at.session_state['prediction'] = {'raw': at.session_state['prediction']['raw'], 'time': '12:00'}
at.run()
check(not at.exception and result(at) == (None, None), 'old saved prediction is cleared without an error')

# 14. Race and insurance never appear in the top-reason lists (page or report), but the report's
#     All factors table still has every factor; trust section comes straight after the result
ok_page, ok_report = True, True
for values in PATIENTS:   # 6 first admissions + 6 returning patients
    fill_values(at, values)
    predict(at)
    listed = page_reasons(at, 'Raising risk') + page_reasons(at, 'Lowering risk')
    ok_page &= not any(r.startswith(('Race:', 'Insurance:')) for r in listed)
    text = report_text()
    why_table = docx.Document(io.BytesIO(latest_report['make']())).tables[1]   # raising | lowering
    listed = why_table.cell(0, 0).text + why_table.cell(0, 1).text
    ok_report &= 'Raising risk' in listed and 'Race:' not in listed and 'Insurance:' not in listed
check(ok_page, f'race and insurance never listed as top reasons on the page ({len(PATIENTS)} patients)')
check(ok_report, 'race and insurance never listed as top reasons in the report')
check(text.index('How much to trust this') < text.index('Why this result'),
      'report: "How much to trust this" comes straight after the result')

# 15. Reset asks first: Cancel keeps everything; on an empty form nothing is asked
fill(at)
predict(at)
before = result(at)
click(at, 'Reset form')
asked = any(b.key == 'reset_confirm' for b in at.button) and any("can't be undone" in m.value for m in at.markdown)
check(asked, 'Reset form asks for confirmation when something was entered')
[b for b in at.button if b.key == 'reset_cancel'][0].click().run()
check(result(at) == before and at.number_input(key='in_age').value == 75, 'Cancel keeps the details and the result')
reset(at)
check(result(at) == (None, None) and at.number_input(key='in_age').value is None, 'confirming the reset clears the form')
click(at, 'Reset form')
check(not any(b.key == 'reset_confirm' for b in at.button), 'no confirmation on an already-empty form')

# 16. Earlier admissions: features for a first and a returning admission (notebook 01 rules)
from features import HISTORY_COLS, MODEL_COLUMNS, build_features

base = {'race': 'Caucasian', 'gender': 'Female', 'age': '[70-80)', 'admission_type_id': 1,
        'discharge_disposition_id': 1, 'admission_source_id': 7, 'time_in_hospital': 4,
        'payer_code': np.nan, 'medical_specialty': np.nan, 'num_lab_procedures': 43, 'num_procedures': 1,
        'num_medications': 16, 'number_outpatient': 0, 'number_emergency': 0, 'number_inpatient': 1,
        'number_diagnoses': 8, 'max_glu_serum': 'None', 'A1Cresult': 'None', 'change': 'No',
        'diabetesMed': 'Yes', 'diag_1': '428.1', 'diag_2': '250.02', 'diag_3': '585',
        **{m: 'No' for m in ('metformin repaglinide nateglinide chlorpropamide glimepiride acetohexamide '
                             'glipizide glyburide tolbutamide pioglitazone rosiglitazone acarbose miglitol '
                             'troglitazone tolazamide examide citoglipton glyburide-metformin glipizide-metformin '
                             'glimepiride-pioglitazone metformin-rosiglitazone metformin-pioglitazone').split()},
        'insulin': 'Steady'}
first = build_features(pd.DataFrame([base])).iloc[0]
check(list(build_features(pd.DataFrame([base])).columns) == MODEL_COLUMNS and len(MODEL_COLUMNS) == 60,
      'features: 60 model columns in X_train order')
first_ok = (first['n_prior_enc'] == 0 and first['prior_los_sum'] == 0 and first['prior_emerg_adm'] == 0
            and first['d1_seen_before'] == 0 and first['prev_disp'] == 'None'
            and all(pd.isna(first[c]) for c in ('prev_los', 'prev_nmed_delta', 'prev_ninp_delta', 'prev_charlson',
                                                'charlson_delta', 'same_d1_as_prev', 'prev_insulin')))
check(first_ok, 'features: first admission -> 0 / "None" / blank history values')
history = {'n_prior_enc': 2, 'prior_los_sum': 9, 'prior_emerg_adm': 1, 'd1_seen_earlier': 0,
           'last_time_in_hospital': 6, 'last_num_medications': 20, 'last_number_inpatient': 0,
           'last_diag_1': '428', 'last_diag_2': '250.4', 'last_diag_3': np.nan,
           'last_discharge_disposition_id': 3, 'last_on_insulin': 1}
back = build_features(pd.DataFrame([{**base, **history}])).iloc[0]
# Now: CHF 1 + diabetes 1 + renal 2 = 4; previous: CHF 1 + complicated diabetes 2 = 3
expected = {'n_prior_enc': 2, 'prev_los': 6, 'prior_los_sum': 9, 'prior_emerg_adm': 1, 'prev_nmed_delta': -4,
            'prev_ninp_delta': 1, 'prev_charlson': 3, 'charlson_delta': 1, 'prev_disp': '3',
            'same_d1_as_prev': 1, 'd1_seen_before': 1, 'prev_insulin': 1}
check(all(back[k] == v for k, v in expected.items()),
      f'features: returning patient history values ({ {k: back[k] for k in HISTORY_COLS} })')
other = build_features(pd.DataFrame([{**base, **history, 'last_diag_1': '786'},
                                     {**base, **history, 'last_diag_1': '786', 'd1_seen_earlier': 1}]))
check(list(other['same_d1_as_prev']) == [0, 0] and list(other['d1_seen_before']) == [0, 1],
      'features: primary diagnosis seen before = same as previous stay, or seen at an older admission')

# 17. Earlier admissions in the form: details required only when Yes, warnings, first vs returning reasons
reset(at)
fill(at, prior_admissions='Yes')
predict(at)
missing_error = [e.value for e in at.error if 'required fields' in e.value]
check(missing_error == ['9 required fields (:red[*]) are still empty, starting with Number of earlier admissions.']
      and result(at) == (None, None), f'"Yes" makes the earlier-admission details required ({missing_error})')

reset(at)
fill(at)   # first admission
predict(at)
first_band = result(at)
text = report_text()
check('Earlier admissions on record | None (first admission)' in text and 'No previous stay' not in text,
      'first admission: one "no earlier admissions" factor, no per-item "No previous stay" factors')

fill(at, **RETURNING)
predict(at)
returning_band = result(at)
text = report_text()
factor_rows = [' | '.join(c.text for c in row.cells[:2])
               for row in docx.Document(io.BytesIO(latest_report['make']())).tables[2].rows[1:]]
history_labels = ('Earlier admissions on record', 'Total days, earlier admissions', 'Earlier emergency admissions',
                  'Length of previous stay', 'Medications given vs previous stay',
                  'Inpatient admissions vs previous stay', 'Charlson score at previous stay',
                  'Previously discharged to', 'Same primary diagnosis as before', 'Previously on insulin')
shown = [r for r in factor_rows if r.split(' | ')[0] in history_labels]
check(returning_band[0] is not None and len(shown) >= 3 and 'No previous stay' not in text,
      f'returning patient: earlier-admission factors listed separately ({len(shown)}: {shown[:4]}...)')
check(len(factor_rows) == len({r.split(' | ')[0] for r in factor_rows}), 'every factor is listed once (grouped)')
check('Previously discharged to | Skilled nursing facility (SNF)' in text and 'Previous diagnoses (ICD-9) | 428, 250.02' in text,
      'report: earlier-admission details in plain language')
check(returning_band != first_band, f'earlier admission changes the estimate (first {first_band}, returning {returning_band})')

at.number_input(key='in_prior_emerg_adm').set_value(3)
predict(at)
check(any('more than the number of earlier admissions' in w.value for w in at.warning) and result(at)[0] is not None,
      'more earlier emergency admissions than admissions: warning, result still shown')
at.radio(key='in_prior_admissions').set_value('No')
predict(at)
input_warnings = [w.value for w in at.warning if 'risk' not in w.value.split('\n')[0]]   # band alerts excluded
check(not input_warnings and result(at)[0] is not None and 'None (first admission)' in report_text(),
      '"No" with (hidden) details filled in: details ignored, no warning, predicted as a first admission')

# No upper limits: values far above the old maximums still give a result and a report
big = dict(age=104, time_in_hospital=30, num_medications=150, num_lab_procedures=300, num_procedures=12,
           number_diagnoses=20, number_inpatient=40, number_emergency=90, number_outpatient=60,
           A1Cresult=21.5, max_glu_serum=1200)
reset(at)
fill(at, **big)
predict(at)
big_band = result(at)
check(not at.exception and big_band[0] is not None and 'readmission chance' in report_text(),
      f'values above the old limits (age 104, 30-day stay, 90 ER visits...) predict normally ({big_band})')
check(all(n.proto.min in (0, 1) and not n.proto.has_max for n in at.number_input),
      'every number box: minimum 0 (or 1 where 0 is impossible), no maximum')

# 18. ICD-9 codes are normalised to the dataset's spelling (Excel-style 428.0, zero-padded 008.10)
reset(at)
fill(at, diag_1='428', diag_2='250.02')
predict(at)
plain = result(at)
fill(at, diag_1='428.0', diag_2='250.020')
predict(at)
check(result(at) == plain and not any('ICD-9' in w.value for w in at.warning),
      f'"428.0" and "250.020" give the same result as "428" and "250.02", without a warning ({plain})')

# 19. Typed values survive a switch to Patient records and back
fill(at, age=61)
predict(at)
at.switch_page('views/patients.py').run()
at.switch_page('views/quick_check.py').run()
check(at.number_input(key='in_age').value == 61 and result(at)[0] is not None,
      'Quick check values and result survive switching to Patient records and back')
check(sum(1 for b in at.button if b.proto.type == 'primary') == 1, 'Quick check: exactly one primary button')

print()
print('All checks passed' if not failures else f'{len(failures)} check(s) failed')
sys.exit(1 if failures else 0)
