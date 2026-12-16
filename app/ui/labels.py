"""Wording shown to doctors: reason labels, plain-language values and band colours.
No Streamlit here, so the page, the report and the tests all word things the same way."""
import pandas as pd

from features import HISTORY_COLS, MED_COLS
from schema import (A1C, ADMISSION_SOURCE, ADMISSION_TYPE, DISCHARGE, EXCLUDED_DISCHARGE, GLUCOSE,
                    MED_STATUS, plain_payer, plain_words)

# Dark enough that white band names on the scale, and band-coloured text on the tinted alerts,
# reach 4.5:1 contrast (same colours in .streamlit/config.toml)
BAND_COLOURS = {'Low': '#1b7a42', 'Medium': '#9c640c', 'High': '#c0392b'}
TOP_REASONS = 3        # reasons listed each way on the page and in the report
# Not actionable for a doctor, and odd on a clinical report ("Insurance: Not recorded"), so they are
# left out of the top-reason lists and the top-factors chart (user's decision). They still count in
# the %, and still appear in the "All factors" table, which lists every factor that moved the estimate.
NOT_IN_TOP_REASONS = {'Race', 'Insurance'}
# Every discharge destination, including death/hospice (shown for uploaded visits that aren't scored)
ALL_DISCHARGE = {**DISCHARGE, **EXCLUDED_DISCHARGE}


def top_reasons(rows, n=TOP_REASONS):
    """The strongest n reasons one way, without the non-actionable ones."""
    return rows[~rows['reason'].isin(NOT_IN_TOP_REASONS)].head(n)


# Features that describe the same thing are added together into one reason.
# (SHAP values are additive, so summing them is exact.)
REASON_GROUPS = {
    'Age': ['age', 'age_70plus', 'age_80plus'],
    'Insulin': ['insulin', 'on_insulin', 'insulin_up'],
    'Primary diagnosis': ['diag_1_group', 'diabetes_primary'],
    # Earlier admissions: the previous Charlson score and its change since then are one story
    # ("2 at the previous stay, now 3"); same for "main diagnosis seen before"
    'Charlson score at previous stay': ['prev_charlson', 'charlson_delta'],
    'Same primary diagnosis as before': ['same_d1_as_prev', 'd1_seen_before'],
}
# On a first admission every earlier-admission factor just says "no earlier admission", so they are
# added together into one reason, shown under n_prior_enc ("Earlier admissions on record: None")
FIRST_VISIT_GROUP = ('n_prior_enc', HISTORY_COLS)
LABELS = {
    'number_inpatient': 'Inpatient admissions, past year',
    'number_emergency': 'Emergency visits, past year',
    'number_outpatient': 'Outpatient visits, past year',
    'total_prior_visits': 'All hospital visits, past year',
    'labs_per_day': 'Lab test rate during stay',      # value: '7.8 per day'
    'meds_per_day': 'Medication rate during stay',    # value: '3.3 per day'
    'time_in_hospital': 'Length of stay',
    'num_lab_procedures': 'Lab tests this stay',
    'num_procedures': 'Procedures this stay',
    'num_medications': 'Medications given this stay',
    'number_diagnoses': 'Total diagnoses',
    'charlson': 'Charlson comorbidity score',
    'lace': 'LACE score',
    'n_diabetes_meds': 'Diabetes medications prescribed',
    'n_dose_changes': 'Diabetes dose changes',
    'has_heart_failure': 'Heart failure',
    'has_ckd': 'Chronic kidney disease',
    'has_copd': 'COPD',
    'race': 'Race', 'gender': 'Gender',
    'change': 'Diabetes medication changed',
    'A1Cresult': 'HbA1c', 'max_glu_serum': 'Max serum glucose',
    'dm_complication': 'Diabetes complication',
    'admission_type_id': 'Admission type',
    'discharge_disposition_id': 'Discharged to',
    'admission_source_id': 'Admitted from',
    'medical_specialty': 'Admitting specialty',
    'payer_code': 'Insurance',
    # Earlier admissions of the same patient
    'n_prior_enc': 'Earlier admissions on record',
    'prior_los_sum': 'Total days, earlier admissions',
    'prior_emerg_adm': 'Earlier emergency admissions',
    'prev_los': 'Length of previous stay',
    'prev_nmed_delta': 'Medications given vs previous stay',
    'prev_ninp_delta': 'Inpatient admissions vs previous stay',
    'prev_disp': 'Previously discharged to',
    'prev_insulin': 'Previously on insulin',
}


def more_or_fewer(v):
    # Change since the previous stay, in words: 4 -> '4 more', -2 -> '2 fewer', 0 -> 'Same number'
    v = int(v)
    return 'Same number' if v == 0 else f'{abs(v)} more' if v > 0 else f'{abs(v)} fewer'


def one_in(rate):
    """0.214 -> '1 in 5': natural frequencies are easier for clinicians than percentages."""
    return f'1 in {round(1 / rate)}'


def describe_value(name, x):
    """Plain-language value of a reason for this patient."""
    if name == 'Age':
        lo = int(x['age'].strip('[').split('-')[0])
        return f'{lo}–{lo + 9} years'
    if name == 'Insulin':
        return MED_STATUS[x['insulin']]
    if name == 'Primary diagnosis':
        return x['diag_1_group']
    if name == 'Charlson score at previous stay':
        if pd.isna(x['prev_charlson']):
            return 'No previous stay'
        return f"{int(x['prev_charlson'])} (now {int(x['prev_charlson'] + x['charlson_delta'])})"
    if name == 'Same primary diagnosis as before':
        if x['same_d1_as_prev'] == 1:
            return 'Yes, same as previous stay'
        return 'Yes, at an older admission' if x['d1_seen_before'] == 1 else 'No'
    if name == 'n_prior_enc':
        return 'None (first admission)' if x[name] == 0 else str(int(x[name]))
    if name == 'prev_disp':
        return 'No previous stay' if x[name] == 'None' else DISCHARGE.get(int(x[name]), x[name])
    v = x[name]
    if name in HISTORY_COLS and pd.isna(v):
        return 'No previous stay'
    if pd.isna(v):
        return 'Not recorded'
    if name in ('prev_nmed_delta', 'prev_ninp_delta'):
        return more_or_fewer(v)
    if name == 'prev_insulin':
        return 'Yes' if v == 1 else 'No'
    if name in ('prev_los', 'prior_los_sum'):
        return f'{int(v)} day' + ('' if v == 1 else 's')
    if name in ('has_heart_failure', 'has_ckd', 'has_copd'):
        return 'Yes' if v == 1 else 'No'
    if name == 'change':
        return 'Yes' if v == 'Ch' else 'No'
    if name == 'A1Cresult':
        return A1C[v]
    if name == 'max_glu_serum':
        return GLUCOSE[v]
    if name == 'admission_type_id':
        return ADMISSION_TYPE.get(int(v), v)
    if name == 'discharge_disposition_id':
        return DISCHARGE.get(int(v), v)
    if name == 'admission_source_id':
        return ADMISSION_SOURCE.get(int(v), v)
    if name == 'time_in_hospital':
        return f'{v} day' + ('' if v == 1 else 's')
    if name in ('labs_per_day', 'meds_per_day'):
        return f'{v:.1f}'.removesuffix('.0') + ' per day'   # "2 per day", "7.8 per day"
    if name == 'lace':
        return f'{v} of 19 (≥10 = high)'
    if name == 'payer_code':
        return plain_payer(v)
    if name in ('medical_specialty', 'race'):
        return plain_words(v)
    if name in MED_COLS:
        return MED_STATUS[v]
    if isinstance(v, float):
        return f'{v:.1f}'
    return str(v)


def label_of(name):
    if name in LABELS:
        return LABELS[name]
    if name in REASON_GROUPS:
        return name
    return name.replace('-', '/').capitalize()   # medication names


def nice_date(d):
    """2026-03-12 -> '12 Mar 2026' (no leading zero on the day)."""
    return f'{d.day} {d:%b %Y}' if d is not None and not pd.isna(d) else 'No date'


def days(n):
    return 'Not recorded' if n is None or pd.isna(n) else f'{int(n)} day' + ('' if int(n) == 1 else 's')


def visit_span(numbers):
    """[3, 4, 5] -> 'visits 3–5'; [2] -> 'visit 2'; [2, 4] -> 'visits 2 and 4'."""
    numbers = sorted(int(n) for n in numbers)
    if not numbers:
        return ''
    if len(numbers) == 1:
        return f'visit {numbers[0]}'
    if numbers == list(range(numbers[0], numbers[-1] + 1)):
        return f'visits {numbers[0]}–{numbers[-1]}'
    return 'visits ' + ', '.join(map(str, numbers[:-1])) + f' and {numbers[-1]}'
