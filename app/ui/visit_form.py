"""The visit form, shared by Quick check and Patient records (same sections, labels, required fields,
placeholders and warnings). Widget keys get a prefix per form, so the forms never share values:
  in_   Quick check                              (Predict readmission risk)
  rec_  Patient records: New visit               (Predict readmission risk)
  ed_   Patient records: edit an earlier visit   (Save changes)

The inputs are NOT inside an st.form: every value the doctor enters is kept in st.session_state as soon
as it is entered, so what the boxes show is always exactly what Predict uses, and typed values survive
switching tabs or pages. Entering a value reruns the page, but nothing is predicted until the button is
clicked (the result shown comes from a saved copy). Enter only confirms a box, never predicts.
"""
import datetime as dt

import numpy as np
import pandas as pd
import streamlit as st

from features import MED_COLS
from schema import (ADMISSION_SOURCE, ADMISSION_TYPE, DISCHARGE, EMPTY_FORM, HISTORY_FIELDS, MED_STATUS,
                    OTHER_MEDS, RACES, REQUIRED, REQUIRED_IF_EARLIER, VISIT_FIELDS, is_valid_icd9,
                    normalize_icd9, plain_payer, plain_words, values_to_raw)
from ui.common import remember_form, req, section
from ui.labels import ALL_DISCHARGE, label_of

# New visit form: these are copied from the patient's last visit in the file, so the doctor doesn't
# retype what rarely changes (user's decision). Every clinical field still starts empty.
# Set to () to start every field empty.
CARRY_FIELDS = ('gender', 'race', 'payer_code')
CARRY_CAPTION = 'From the last visit in the file'

# Patient records forms: the visit date comes first; the earlier-admission question is not asked
# (it is worked out from the patient's earlier visits in the file).
RECORD_FIELDS = ['admission_date', 'source_visit_id'] + VISIT_FIELDS
RECORD_REQUIRED = {'admission_date': 'Admission date',
                   **{f: label for f, label in REQUIRED.items() if f != 'prior_admissions'}}
MINIMUM = {'time_in_hospital': 1, 'number_diagnoses': 1}   # every other number box: 0


def required_fields(p):
    """Required fields in form order; Quick check's earlier-admission details only when the answer is Yes."""
    if p != 'in_':
        return RECORD_REQUIRED
    fields = {}
    for field, label in REQUIRED.items():
        fields[field] = label
        if field == 'prior_admissions' and st.session_state['in_prior_admissions'] == 'Yes':
            fields.update(REQUIRED_IF_EARLIER)
    return fields


def missing_fields(p):
    """Labels of required fields that are still empty."""
    s = st.session_state
    return [label for field, label in required_fields(p).items()
            if s.get(p + field) is None or (isinstance(s[p + field], str) and not s[p + field].strip())]


def missing_message(missing):
    """Short (at most two lines in the form column at 1280px): name the fields if up to 6 are empty,
    so a nearly finished form says exactly what's left; otherwise say how many and where to start
    (the first empty field, in form order)."""
    names = missing[0] if len(missing) == 1 else ', '.join(missing[:-1]) + ' and ' + missing[-1]
    if len(missing) <= 6:
        return f'Still to fill in (:red[*]): {names}.'
    return f'{len(missing)} required fields (:red[*]) are still empty, starting with {missing[0]}.'


def load_into_form(p, values):
    for field, value in values.items():
        st.session_state[p + field] = value


def form_values(p, fields):
    return {f: st.session_state.get(p + f) for f in fields}


def has_entries(p):
    s = st.session_state
    return any(s.get(p + f) != v for f, v in EMPTY_FORM.items())


def clean_for_form(values, specialties, payers, discharge=DISCHARGE):
    """A stored visit -> values the form widgets accept: python numbers, blanks as None/'', and
    anything the widgets can't show (negative numbers, unknown codes) left empty so the doctor fills it in."""
    options = {'gender': ['Female', 'Male'], 'race': RACES, 'medical_specialty': specialties,
               'payer_code': payers, 'admission_type_id': ADMISSION_TYPE, 'admission_source_id': ADMISSION_SOURCE,
               'discharge_disposition_id': discharge, 'change': ['No', 'Ch'], **{m: MED_STATUS for m in MED_COLS}}
    out = {}
    for f in RECORD_FIELDS:
        v = values.get(f)
        if v is not None and not isinstance(v, (str, dt.date)) and pd.isna(v):
            v = None
        if f in ('diag_1', 'diag_2', 'diag_3', 'source_visit_id'):
            v = '' if v is None else str(v)
        elif f == 'admission_date':
            v = pd.Timestamp(v).date() if v is not None else None
        elif f in options:
            v = int(v) if f.endswith('_id') and v is not None else v
            v = v if v in options[f] else None
        elif f == 'A1Cresult':
            v = None if v is None or v < 0 else float(v)
        elif v is not None:   # whole-number boxes
            v = None if v < MINIMUM.get(f, 0) else int(v)
        out[f] = v
    return out


def icd_warnings(p, fields=('diag_1', 'diag_2', 'diag_3')):
    out = []
    for field in fields:
        code = (st.session_state.get(p + field) or '').strip().upper()
        if code and not is_valid_icd9(normalize_icd9(code) or code):
            out.append(f'"{code}" doesn\'t look like an ICD-9 code (e.g. 428, 250.02, V58). '
                       'It will be treated as an unrecognised code.')
    return out


def form_panel(p, specialties, payers, height, record=None, actions=None):
    """The fixed-height scroll panel with the form (tint, scrollbar, fade, End-of-form marker: PAGE_STYLE),
    and under it `actions()`: the Predict / Save button and the line under it.

    Plain widgets (no st.form): every entry reaches the session at once, so what is on screen is always
    what the button uses, and values survive tab and page switches. Panel and button run together as
    one st.fragment, so entering a value reruns only the panel. The button must be inside the fragment:
    outside it, typing a value and clicking straight away lost the click. Its callback sets
    `rerun_app`, and then the whole page is redrawn once with the result."""
    _panel(p, specialties, payers, height, record, actions)


@st.fragment
def _panel(p, specialties, payers, height, record, actions):
    if st.session_state.pop('rerun_app', False):   # set by the button's callback: straight to the full page
        st.rerun(scope='app')
    with st.container(height=height, border=False, key='form_panel'):
        form(p, specialties, payers, record)
    remember_form(p)
    if actions is not None:
        actions()


def form(p, specialties, payers, record=None):
    """The form's inputs (drawn inside form_panel()).
    record: None for Quick check; for Patient records a dict with
      mrn, earlier (caption of the Earlier admissions section), carried (bool), discharge (options)."""
    s = st.session_state
    discharge = (record or {}).get('discharge', DISCHARGE)

    # One line: blank labs and other medications already say "Not tested" / "Not prescribed" in their boxes
    st.caption('Fields marked :red[*] are required. Blank optional fields count as unknown.')

    if record is not None:
        with st.container():
            section(f"Visit · record number {record['mrn']}", ':material/event:')
            c1, c2 = st.columns(2)
            c1.date_input(req('Admission date'), key=p + 'admission_date', format='DD/MM/YYYY')
            with st.expander('More visit details'):
                c1, c2 = st.columns(2)
                c1.text_input('Visit ID', key=p + 'source_visit_id', placeholder='Optional',
                              help='Used to order two admissions on the same day.')
            for problem in record.get('date_warnings', []):
                st.warning(problem, icon=':material/warning:')

    with st.container():
        section('Patient', ':material/person:')
        # Two rows of 2, like the other 2-column sections, so "African American" isn't cut off
        c1, c2 = st.columns(2)
        c1.number_input(req('Age (years)'), min_value=0, key=p + 'age', value=None, placeholder='0 or more')
        c2.selectbox(req('Gender'), ['Female', 'Male'], key=p + 'gender', index=None, placeholder='Select')
        c1, c2 = st.columns(2)
        c1.selectbox('Race', RACES, key=p + 'race', index=None, placeholder='Select', format_func=plain_words)
        if record is not None and record.get('carried'):
            st.caption(f':material/content_copy: Gender, race and insurance: {CARRY_CAPTION.lower()}. '
                       'Change them if needed.')

    with st.container():
        section('Admission and discharge', ':material/local_hospital:')
        # Two separate rows (not two tall columns), so Tab moves left to right, row by row
        c1, c2 = st.columns(2)
        c1.selectbox(req('Admission type'), list(ADMISSION_TYPE), key=p + 'admission_type_id', index=None,
                     placeholder='Select', format_func=ADMISSION_TYPE.get)
        c2.selectbox(req('Admitted from'), list(ADMISSION_SOURCE), key=p + 'admission_source_id', index=None,
                     placeholder='Select', format_func=ADMISSION_SOURCE.get)
        c1, c2 = st.columns(2)
        c1.selectbox(req('Discharged to'), list(discharge), key=p + 'discharge_disposition_id', index=None,
                     placeholder='Select', format_func=ALL_DISCHARGE.get,
                     help='Death and hospice are not listed: the model was not trained on them.')
        c2.selectbox('Admitting specialty', specialties, key=p + 'medical_specialty', index=None,
                     placeholder='Select', format_func=plain_words)

    with st.container():
        section('This stay', ':material/bed:')
        # Equal 2x2 grid: same box widths as the other 2-column sections
        c1, c2 = st.columns(2)
        c1.number_input(req('Length of stay (days)'), min_value=1, key=p + 'time_in_hospital', value=None,
                        placeholder='1 or more')
        c2.number_input(req('Medications given'), min_value=0, key=p + 'num_medications', value=None,
                        placeholder='0 or more', help='Number of distinct medicines given during this stay.')
        c1, c2 = st.columns(2)
        c1.number_input(req('Lab tests'), min_value=0, key=p + 'num_lab_procedures', value=None,
                        placeholder='0 or more', help='Number of lab tests done during this stay.')
        c2.number_input(req('Procedures'), min_value=0, key=p + 'num_procedures', value=None,
                        placeholder='0 or more', help='Number of procedures during this stay, not counting lab tests.')

    with st.container():
        section('Diagnoses (ICD-9)', ':material/diagnosis:')
        # Equal 2x2 grid, like "This stay"
        c1, c2 = st.columns(2)
        c1.text_input(req('Primary'), key=p + 'diag_1', placeholder='e.g. 428')
        c2.text_input('Secondary', key=p + 'diag_2', placeholder='e.g. 250.02')
        c1, c2 = st.columns(2)
        c1.text_input('Additional', key=p + 'diag_3', placeholder='e.g. 401')
        c2.number_input(req('Total diagnoses'), min_value=1, key=p + 'number_diagnoses', value=None,
                        placeholder='1 or more', help='All diagnoses on the record, not only the three entered here.')
        for problem in icd_warnings(p):
            st.warning(problem, icon=':material/warning:')

    with st.container():
        section('Visits in the past year', ':material/history:')
        c1, c2, c3 = st.columns(3)
        c1.number_input(req('Inpatient admissions'), min_value=0, key=p + 'number_inpatient', value=None,
                        placeholder='0 or more')
        c2.number_input(req('Emergency visits'), min_value=0, key=p + 'number_emergency', value=None,
                        placeholder='0 or more')
        c3.number_input(req('Outpatient visits'), min_value=0, key=p + 'number_outpatient', value=None,
                        placeholder='0 or more')

    with st.container():
        section('Earlier admissions', ':material/event_repeat:')
        if record is not None:
            # Patient records: no questions, the earlier visits in the file are used automatically
            st.caption(record['earlier'])
        else:
            earlier_admission_inputs(p)

    with st.container():
        section('Diabetes: labs and medication', ':material/medication:')
        # Labs on one row, medication on the next (labels fit on one line at 1280px)
        c1, c2 = st.columns(2)
        c1.number_input('HbA1c (%)', min_value=0.0, key=p + 'A1Cresult', value=None, step=0.1, format='%.1f',
                        placeholder='Not tested', help='Latest HbA1c result. Leave blank if not tested.')
        c2.number_input('Max glucose (mg/dL)', min_value=0, key=p + 'max_glu_serum', value=None,
                        placeholder='Not tested',
                        help='Highest serum glucose during this stay. Leave blank if not tested.')
        c1, c2, c3 = st.columns(3)
        c1.selectbox(req('Insulin'), list(MED_STATUS), key=p + 'insulin', format_func=MED_STATUS.get, index=None,
                     placeholder='Select')
        c2.selectbox(req('Metformin'), list(MED_STATUS), key=p + 'metformin', format_func=MED_STATUS.get,
                     index=None, placeholder='Select')
        c3.selectbox(req('Medication changed'), ['No', 'Ch'], key=p + 'change', index=None, placeholder='Select',
                     format_func=lambda v: 'Yes' if v == 'Ch' else 'No',
                     help='Any change this stay: dose change or switching medication.')
        with st.expander('Other diabetes medications'):
            def med_box(column, med):
                column.selectbox(label_of(med), list(MED_STATUS), key=p + med,
                                 format_func=MED_STATUS.get, index=None, placeholder='Not prescribed')
            # Single medicines 3 per row; combination tablets (long names like "Glimepiride/pioglitazone")
            # last, 2 per row, so every label fits on one line at 1280px
            single = [m for m in OTHER_MEDS if '-' not in m]
            combined = [m for m in OTHER_MEDS if '-' in m]
            cols = st.columns(3)
            for i, med in enumerate(single):
                med_box(cols[i % 3], med)
            st.caption('Combination tablets')
            cols = st.columns(2)
            for i, med in enumerate(combined):
                med_box(cols[i % 2], med)

    with st.expander('Advanced'):
        st.selectbox('Insurance', payers, key=p + 'payer_code', index=None, placeholder='Unknown',
                     format_func=plain_payer,
                     help=CARRY_CAPTION + '.' if record is not None and record.get('carried') else None)

    # End marker, so the doctor knows they have scrolled to the bottom of the form
    button = (record or {}).get('button', 'Predict readmission risk')
    st.caption(f':material/check_circle: End of form. Click **{button}** below.')


def earlier_admission_inputs(p):
    """Quick check only: the earlier-admissions question and its details."""
    st.radio(req('Earlier admissions on record'), ['No', 'Yes'], key=p + 'prior_admissions', index=None,
             horizontal=True, format_func=lambda v: {'No': 'No, first admission', 'Yes': 'Yes'}[v],
             help='Earlier inpatient stays of this patient with diabetes, before this one. '
                  'If Yes, fill in the details that appear below.')
    # The two detail groups appear only while "Yes" is chosen (shown/hidden by PAGE_STYLE, because
    # inputs inside the form can't rerun the page); they are required and used only when the answer is Yes
    with st.container(key='history_all'):
        st.caption('All earlier admissions')
        c1, c2 = st.columns(2)
        c1.number_input(req('Number of earlier admissions'), min_value=1, key=p + 'n_prior_enc', value=None,
                        placeholder='1 or more')
        c2.number_input(req('Total days, earlier admissions'), min_value=1, key=p + 'prior_los_sum', value=None,
                        placeholder='1 or more', help='All earlier stays added up, in days. With one earlier '
                                                  'admission, this is that stay\'s length.')
        c1, c2 = st.columns(2)
        c1.number_input(req('Earlier emergency admissions'), min_value=0, key=p + 'prior_emerg_adm', value=None,
                        placeholder='0 or more', help='How many of the earlier admissions were emergency admissions.')
        c2.selectbox('Primary diagnosis seen before', ['No', 'Yes'], key=p + 'd1_seen_earlier', index=None,
                     placeholder='Select',
                     help='Was today\'s primary diagnosis (same 3-digit ICD-9 code, e.g. 428) the primary '
                          'diagnosis at any earlier admission? Filled in automatically when it matches the '
                          'previous stay; blank counts as No.')
    with st.container(key='history_prev'):
        st.caption('Previous stay (the most recent earlier admission)')
        c1, c2 = st.columns(2)
        c1.number_input(req('Previous length of stay (days)'), min_value=1, key=p + 'last_time_in_hospital',
                        value=None, placeholder='1 or more')
        c2.number_input(req('Previous medications given'), min_value=0, key=p + 'last_num_medications',
                        value=None, placeholder='0 or more',
                        help='Number of distinct medicines given during the previous stay.')
        c1, c2 = st.columns(2)
        c1.number_input(req('Previous inpatient admissions'), min_value=0, key=p + 'last_number_inpatient',
                        value=None, placeholder='0 or more',
                        help='Inpatient admissions in the year before the previous stay, as recorded then.')
        c2.selectbox(req('Previously discharged to'), list(DISCHARGE), key=p + 'last_discharge_disposition_id',
                     index=None, placeholder='Select', format_func=DISCHARGE.get)
        c1, c2 = st.columns(2)
        c1.selectbox(req('Previously on insulin'), ['No', 'Yes'], key=p + 'last_on_insulin', index=None,
                     placeholder='Select', help='Insulin prescribed at the previous stay (any dose).')
        c2.text_input(req('Previous primary diagnosis'), key=p + 'last_diag_1', placeholder='e.g. 428',
                      help='ICD-9 code of the previous stay\'s primary diagnosis.')
        # Optional extra codes collapsed, so no more than 7 inputs show in one group
        with st.expander('More previous diagnoses (optional)'):
            c1, c2 = st.columns(2)
            c1.text_input('Previous secondary diagnosis', key=p + 'last_diag_2', placeholder='e.g. 250.02')
            c2.text_input('Previous additional diagnosis', key=p + 'last_diag_3', placeholder='e.g. 401')
    for problem in history_problems(p):
        st.warning(problem, icon=':material/warning:')


def history_problems(p='in_'):
    """Input problems in the earlier-admission details (shown under that group; result still shown)."""
    s = st.session_state
    problems = []
    if s[p + 'prior_admissions'] != 'Yes':   # details are hidden and ignored unless the answer is Yes
        return problems
    n, total, emerg, last = (s[p + f] for f in ('n_prior_enc', 'prior_los_sum', 'prior_emerg_adm',
                                                 'last_time_in_hospital'))
    if n is not None and emerg is not None and emerg > n:
        problems.append(f'Earlier emergency admissions ({emerg}) is more than the number of earlier '
                        f'admissions ({n}). Check both values.')
    if total is not None and last is not None and total < last:
        problems.append(f'Total days, earlier admissions ({total}) is less than the previous stay ({last} days). '
                        'Check both values.')
    return problems + icd_warnings(p, ('last_diag_1', 'last_diag_2', 'last_diag_3'))


def form_to_raw(values):
    """Quick check: the submitted form values -> one raw row in the raw dataset's format.
    The visit's own values go through schema.values_to_raw (the same conversion as uploaded visits);
    the earlier-admission answers are added as the history inputs features.py expects."""
    row = values_to_raw(pd.DataFrame([{f: values[f] for f in VISIT_FIELDS}])).iloc[0].to_dict()
    # Earlier admissions: "No" = first admission (features.py fills the first-admission values)
    if values['prior_admissions'] != 'Yes':
        row.update({f: np.nan for f in HISTORY_FIELDS}, n_prior_enc=0)
    else:
        row.update({f: values[f] for f in HISTORY_FIELDS})
        row['last_on_insulin'] = 1 if values['last_on_insulin'] == 'Yes' else 0
        row['d1_seen_earlier'] = 1 if values['d1_seen_earlier'] == 'Yes' else 0
        for f in ('last_diag_1', 'last_diag_2', 'last_diag_3'):
            row[f] = normalize_icd9(values[f]) or np.nan
    return pd.DataFrame([row])
