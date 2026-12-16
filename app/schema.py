"""
Code lists, form fields and value helpers shared by the Quick check form and patient records.
No Streamlit here, so records.py and the checks can use it too.

Moved from app.py unchanged (names and behaviour): ADMISSION_TYPE, DISCHARGE, ADMISSION_SOURCE, RACES,
A1C, GLUCOSE, MED_STATUS, COMMON_MEDS, RARE_MEDS, OTHER_MEDS, PAYERS, EMPTY_FORM, HISTORY_FIELDS,
REQUIRED, REQUIRED_IF_EARLIER, plain_words(), plain_payer(), is_valid_icd9().
New: EXCLUDED_DISCHARGE, VISIT_FIELDS, MED_LABELS, normalize_icd9(), normalize_icd9_series(), values_to_raw().
"""
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from features import MED_COLS, a1c_band, age_band, glucose_band

# ---------------------------------------------------------------------------
# Labels shown to doctors
# ---------------------------------------------------------------------------
ADMISSION_TYPE = {1: 'Emergency', 2: 'Urgent', 3: 'Elective', 4: 'Newborn', 5: 'Not available',
                  6: 'Not recorded', 7: 'Trauma center', 8: 'Not mapped'}

# Died / hospice (11, 13, 14, 19, 20, 21) are left out: the model was not trained on them
DISCHARGE = {1: 'Home', 6: 'Home with home health service', 8: 'Home with home IV provider',
             3: 'Skilled nursing facility (SNF)', 4: 'Intermediate care facility (ICF)',
             22: 'Rehab facility', 23: 'Long-term care hospital',
             24: 'Nursing facility (Medicaid only)', 2: 'Another short-term hospital',
             5: 'Another inpatient care institution', 7: 'Left against medical advice',
             9: 'Admitted as inpatient to this hospital', 10: 'Neonate to another hospital',
             12: 'Still patient / expected to return as outpatient',
             15: 'Swing bed (this institution)', 16: 'Another institution for outpatient care',
             17: 'This institution for outpatient care', 27: 'Federal health care facility',
             28: 'Psychiatric hospital / unit', 29: 'Critical access hospital',
             30: 'Other health care institution', 18: 'Not recorded', 25: 'Not mapped',
             26: 'Unknown'}

# Death / hospice discharges (IDS_mapping.csv). Notebook 01 drops these rows before building the
# patient history, because a readmission can't follow (died) or isn't the goal (hospice). Uploaded
# visits with these codes are kept in the file but never scored and never counted as earlier visits.
EXCLUDED_DISCHARGE = {11: 'Died', 13: 'Hospice (home)', 14: 'Hospice (medical facility)',
                      19: 'Died at home (hospice)', 20: 'Died in a medical facility (hospice)',
                      21: 'Died, place unknown (hospice)'}

ADMISSION_SOURCE = {7: 'Emergency room', 1: 'Physician referral', 2: 'Clinic referral',
                    3: 'HMO referral', 4: 'Transfer from a hospital',
                    5: 'Transfer from a skilled nursing facility',
                    6: 'Transfer from another health care facility', 8: 'Court / law enforcement',
                    10: 'Transfer from critical access hospital', 11: 'Normal delivery',
                    13: 'Sick baby', 14: 'Extramural birth',
                    22: 'Transfer from same facility (separate claim)',
                    25: 'Transfer from ambulatory surgery center', 9: 'Not available',
                    17: 'Not recorded', 20: 'Not mapped'}

RACES = ['Caucasian', 'AfricanAmerican', 'Hispanic', 'Asian', 'Other', 'Unknown']
# The doctor types the measured value; the model only knows which band it fell in (features.py
# a1c_band / glucose_band). These name the bands in the reasons, as non-overlapping ranges.
A1C = {'None': 'Not tested', 'Norm': '7% or below', '>7': 'Above 7%, up to 8%', '>8': 'Above 8%'}
GLUCOSE = {'None': 'Not tested', 'Norm': '200 mg/dL or below', '>200': 'Above 200, up to 300 mg/dL',
           '>300': 'Above 300 mg/dL'}
MED_STATUS = {'No': 'Not prescribed', 'Steady': 'Steady dose', 'Up': 'Dose increased',
              'Down': 'Dose decreased'}
COMMON_MEDS = ['insulin', 'metformin', 'glipizide', 'glyburide', 'glimepiride', 'pioglitazone',
               'rosiglitazone', 'repaglinide', 'nateglinide', 'acarbose', 'glyburide-metformin']
RARE_MEDS = [m for m in MED_COLS if m not in COMMON_MEDS]
# Medication labels as the form shows them (app.py label_of(): 'glyburide-metformin' -> 'Glyburide/metformin')
MED_LABELS = {m: m.replace('-', '/').capitalize() for m in MED_COLS}

# Payer codes in the data. Only the well-known ones are spelled out; others show the code.
PAYERS = {'MC': 'Medicare', 'MD': 'Medicaid', 'HM': 'HMO', 'SP': 'Self-pay',
          'BC': 'Blue Cross/Blue Shield', 'WC': "Workers' compensation"}


def plain_payer(code):
    if code in (None, 'Unknown') or pd.isna(code):
        return 'Unknown'
    return PAYERS.get(code, f'Other insurer (code {code})')


def plain_words(text):
    """Dataset spellings -> readable text: 'InternalMedicine' -> 'Internal medicine',
    'AfricanAmerican' -> 'African American', 'Family/GeneralPractice' -> 'Family/general practice'."""
    if text in (None, 'Unknown') or pd.isna(text):
        return 'Unknown'
    if text == 'AfricanAmerican':
        return 'African American'
    text = text.replace('andGynecology', ' and Gynecology')
    text = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', text)   # split CamelCase
    return text[0] + text[1:].lower()


def is_valid_icd9(code):
    return re.fullmatch(r'(\d{1,3}(\.\d{1,2})?|V\d{2}(\.\d{1,2})?|E\d{3}(\.\d)?)', code) is not None


# ---------------------------------------------------------------------------
# Form fields
# ---------------------------------------------------------------------------
# The form starts empty. None = nothing chosen yet; '' = empty text box.
OTHER_MEDS = [m for m in COMMON_MEDS if m not in ('insulin', 'metformin')] + RARE_MEDS
EMPTY_FORM = {
    'age': None, 'gender': None, 'race': None, 'payer_code': None,
    'admission_type_id': None, 'admission_source_id': None, 'discharge_disposition_id': None,
    'medical_specialty': None, 'time_in_hospital': None, 'num_lab_procedures': None,
    'num_procedures': None, 'num_medications': None, 'number_diagnoses': None,
    'diag_1': '', 'diag_2': '', 'diag_3': '',
    'number_outpatient': None, 'number_emergency': None, 'number_inpatient': None,
    'A1Cresult': None, 'max_glu_serum': None, 'change': None,
    **{m: None for m in MED_COLS},
    # Earlier admissions: the question, then details used only when the answer is Yes
    'prior_admissions': None,
    'n_prior_enc': None, 'prior_los_sum': None, 'prior_emerg_adm': None, 'd1_seen_earlier': None,
    'last_time_in_hospital': None, 'last_num_medications': None, 'last_number_inpatient': None,
    'last_discharge_disposition_id': None, 'last_on_insulin': None,
    'last_diag_1': '', 'last_diag_2': '', 'last_diag_3': '',
}
HISTORY_FIELDS = ['n_prior_enc', 'prior_los_sum', 'prior_emerg_adm', 'd1_seen_earlier',
                  'last_time_in_hospital', 'last_num_medications', 'last_number_inpatient',
                  'last_discharge_disposition_id', 'last_on_insulin',
                  'last_diag_1', 'last_diag_2', 'last_diag_3']
# What is typed about one visit itself (no earlier-admission details): the patient-records columns
VISIT_FIELDS = [f for f in EMPTY_FORM if f not in HISTORY_FIELDS and f != 'prior_admissions']

# Fields the doctor must fill in before Predict (label shown in the "missing" message).
# Everything else is optional: blank means unknown (race, specialty, payer, extra diagnoses)
# or not prescribed (other diabetes medications).
# Names and order match the form labels (units left out), so the doctor can find each one.
REQUIRED = {
    'age': 'Age', 'gender': 'Gender',
    'admission_type_id': 'Admission type', 'admission_source_id': 'Admitted from',
    'discharge_disposition_id': 'Discharged to',
    'time_in_hospital': 'Length of stay', 'num_medications': 'Medications given',
    'num_lab_procedures': 'Lab tests', 'num_procedures': 'Procedures',
    'diag_1': 'Primary diagnosis', 'number_diagnoses': 'Total diagnoses',
    'number_inpatient': 'Inpatient admissions', 'number_emergency': 'Emergency visits',
    'number_outpatient': 'Outpatient visits',
    'prior_admissions': 'Earlier admissions on record',
    'insulin': 'Insulin', 'metformin': 'Metformin', 'change': 'Medication changed',
}
# Required only when "Earlier admissions on record" is Yes (they come right after that question)
REQUIRED_IF_EARLIER = {
    'n_prior_enc': 'Number of earlier admissions', 'prior_los_sum': 'Total days, earlier admissions',
    'prior_emerg_adm': 'Earlier emergency admissions',
    'last_time_in_hospital': 'Previous length of stay', 'last_num_medications': 'Previous medications given',
    'last_number_inpatient': 'Previous inpatient admissions',
    'last_discharge_disposition_id': 'Previously discharged to', 'last_on_insulin': 'Previously on insulin',
    'last_diag_1': 'Previous primary diagnosis',
}


# ---------------------------------------------------------------------------
# ICD-9 codes in the dataset's format
# ---------------------------------------------------------------------------
# The dataset writes codes without leading zeros or trailing decimal zeros ('8', '250.1', 'V57').
# Excel turns '428' into 428.0 and '008' into 8, and doctors may type '008.10': all become the
# dataset's spelling, so the diagnosis rules in features.py see the same code.
_NUMERIC = re.compile(r'^(\d+)(?:\.(\d*))?$')
_V_CODE = re.compile(r'^V(\d+)(?:\.(\d*))?$')


def normalize_icd9(code):
    """One code -> dataset format: '' if blank; stripped, upper case; numeric codes lose leading and
    trailing zeros ('008.10' -> '8.1', 428.0 -> '428'); V codes lose trailing decimal zeros
    ('V57.0' -> 'V57'); E codes and anything else keep their (upper-case) form."""
    if code is None or (not isinstance(code, str) and pd.isna(code)):
        return ''
    if isinstance(code, (int, np.integer)) and not isinstance(code, bool):
        return str(int(code))
    if isinstance(code, (float, np.floating)):
        code = f'{float(code):.2f}'            # ICD-9 codes have at most 2 decimals
    code = str(code).strip().upper()
    m = _NUMERIC.match(code)
    if m:
        whole = m.group(1).lstrip('0') or '0'
        dec = (m.group(2) or '').rstrip('0')
        return whole + ('.' + dec if dec else '')
    m = _V_CODE.match(code)
    if m:
        dec = (m.group(2) or '').rstrip('0')
        return 'V' + m.group(1) + ('.' + dec if dec else '')
    return code


def normalize_icd9_series(codes):
    """normalize_icd9 for a whole column (text, numbers or blanks), as a str Series ('' if blank)."""
    s = pd.Series(codes, dtype=object) if not isinstance(codes, pd.Series) else codes
    out = pd.Series('', index=s.index, dtype='str')
    if not len(s):
        return out
    if pd.api.types.is_numeric_dtype(s.dtype):
        s = s.astype(object)
    # Excel numbers: whole numbers -> '428'; others -> 2 decimals, trailing zeros removed below
    is_float = s.map(type).isin([float, np.float64]) & s.notna()
    text = s.astype('str')
    if is_float.any():
        text = text.where(~is_float, s[is_float].astype(float).map('{:.2f}'.format))
    text = text.str.strip().str.upper().fillna('')
    num = text.str.extract(_NUMERIC)
    is_num = num[0].notna()
    whole = num[0].str.lstrip('0').replace('', '0')
    dec = num[1].fillna('').str.rstrip('0')
    num_code = whole + dec.where(dec == '', '.' + dec)
    v = text.str.extract(_V_CODE)
    is_v = v[0].notna()
    vdec = v[1].fillna('').str.rstrip('0')
    v_code = 'V' + v[0] + vdec.where(vdec == '', '.' + vdec)
    out = text.where(~is_num, num_code).where(~is_v, v_code)
    return out.astype('str')


# ---------------------------------------------------------------------------
# Typed visit values -> raw dataset row
# ---------------------------------------------------------------------------
RAW_INT_COLS = ['admission_type_id', 'discharge_disposition_id', 'admission_source_id', 'time_in_hospital',
                'num_lab_procedures', 'num_procedures', 'num_medications', 'number_outpatient',
                'number_emergency', 'number_inpatient', 'number_diagnoses']


def values_to_raw(values):
    """Typed visit values (VISIT_FIELDS columns, the Quick check form's value types) -> the raw
    diabetic_data.csv columns that features.build_features() needs, with the same dtypes as
    pd.read_csv of the raw file (int64 counts and codes, str text, NaN = blank):
    age/HbA1c/glucose -> the dataset's bands, blank race/insurance/specialty/extra diagnoses -> NaN,
    blank other medications -> 'No', diabetesMed worked out, ICD-9 codes normalised."""
    v = values
    raw = pd.DataFrame(index=v.index)
    for f in ('race', 'gender', 'payer_code', 'medical_specialty'):
        s = v[f].astype(object)
        s = s.where(s.notna() & (s != 'Unknown'), np.nan)   # blank = unknown, as in the raw data
        raw[f] = s.astype('str')
    raw['age'] = pd.Series([age_band(a) for a in v['age']], index=v.index, dtype='str')
    for f in RAW_INT_COLS:
        raw[f] = pd.to_numeric(v[f]).astype('int64')
    for f in ('diag_1', 'diag_2', 'diag_3'):
        d = normalize_icd9_series(v[f].astype(object))
        raw[f] = d.where(d != '', np.nan).astype('str')
    # Measured values -> the bands the model was trained on (blank lab = not tested)
    raw['max_glu_serum'] = pd.Series([glucose_band(None if pd.isna(g) else g) for g in v['max_glu_serum']],
                                     index=v.index, dtype='str')
    raw['A1Cresult'] = pd.Series([a1c_band(None if pd.isna(a) else a) for a in v['A1Cresult']],
                                 index=v.index, dtype='str')
    for med in MED_COLS:
        m = v[med].astype(object)
        raw[med] = m.where(m.notna(), 'No').astype('str')   # blank = not prescribed
    raw['change'] = v['change'].astype('str')
    raw['diabetesMed'] = np.where((raw[MED_COLS] != 'No').any(axis=1), 'Yes', 'No')
    raw['diabetesMed'] = raw['diabetesMed'].astype('str')
    return raw
# API-READY
