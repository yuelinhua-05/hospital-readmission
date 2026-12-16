"""
Turn raw encounter data (same columns as diabetic_data.csv) into the 60 model features:
48 from this encounter, plus 12 from the same patient's earlier encounters.

These are the same fixed, row-by-row rules as 01_data_preparation.ipynb, Parts 2-4
(the patient-history rules are "Patient history (earlier encounters)" at the end of Part 3).
If you change a rule in notebook 01, change it here too, then run check_features.py
to confirm both still give identical results.

Used by the Quick check form (one encounter typed in, earlier admissions answered by the doctor) and by
records.py (uploaded visits: history_inputs() works out each visit's earlier admissions from the same
patient's earlier visits in the file, with patient_nbr = record number and encounter_id = time order;
check_records.py proves this gives notebook 01's features).
"""
import numpy as np
import pandas as pd

DIAG_COLS = ['diag_1', 'diag_2', 'diag_3']

# All 23 diabetes medication columns in the raw data (used for the medication counts)
MED_COLS = ['metformin', 'repaglinide', 'nateglinide', 'chlorpropamide', 'glimepiride',
            'acetohexamide', 'glipizide', 'glyburide', 'tolbutamide', 'pioglitazone',
            'rosiglitazone', 'acarbose', 'miglitol', 'troglitazone', 'tolazamide', 'examide',
            'citoglipton', 'insulin', 'glyburide-metformin', 'glipizide-metformin',
            'glimepiride-pioglitazone', 'metformin-rosiglitazone', 'metformin-pioglitazone']

# --- Measured values -> the dataset's bands ---
# Doctors know the actual number; the raw data only records which band it fell in.
# Band rules follow the dataset's documentation (Strack et al., 2014): HbA1c '>8' = above 8%,
# '>7' = above 7% up to 8%, 'Norm' = 7% or below; glucose bands work the same way at 200 / 300.
# None (blank) = test not done, recorded as 'None' in the raw data.

def age_band(years):
    """Age in years -> '[70-80)' style band (90 and over -> '[90-100)', the oldest band)."""
    lo = min(int(years) // 10 * 10, 90)
    return f'[{lo}-{lo + 10})'


def a1c_band(percent):
    """HbA1c in % -> 'None' / 'Norm' / '>7' / '>8'."""
    if percent is None or pd.isna(percent):
        return 'None'
    return '>8' if percent > 8 else '>7' if percent > 7 else 'Norm'


def glucose_band(mg_dl):
    """Max serum glucose in mg/dL -> 'None' / 'Norm' / '>200' / '>300'."""
    if mg_dl is None or pd.isna(mg_dl):
        return 'None'
    return '>300' if mg_dl > 300 else '>200' if mg_dl > 200 else 'Norm'


# The 48 columns the model expects, in the order of X_train
MODEL_COLUMNS = [
    'race', 'gender', 'age', 'admission_type_id', 'discharge_disposition_id',
    'admission_source_id', 'time_in_hospital', 'payer_code', 'medical_specialty',
    'num_lab_procedures', 'num_procedures', 'num_medications', 'number_outpatient',
    'number_emergency', 'number_inpatient', 'number_diagnoses', 'max_glu_serum', 'A1Cresult',
    'metformin', 'repaglinide', 'nateglinide', 'glimepiride', 'glipizide', 'glyburide',
    'pioglitazone', 'rosiglitazone', 'acarbose', 'insulin', 'glyburide-metformin', 'change',
    'diabetesMed', 'charlson', 'lace', 'total_prior_visits', 'diag_1_group', 'diabetes_primary',
    'dm_complication', 'has_heart_failure', 'has_ckd', 'has_copd', 'n_diabetes_meds',
    'n_dose_changes', 'on_insulin', 'insulin_up', 'meds_per_day', 'labs_per_day',
    'age_70plus', 'age_80plus',
    # Patient history (earlier encounters of the same patient)
    'n_prior_enc', 'prev_los', 'prior_los_sum', 'prior_emerg_adm', 'prev_nmed_delta',
    'prev_ninp_delta', 'prev_charlson', 'charlson_delta', 'prev_disp', 'same_d1_as_prev',
    'd1_seen_before', 'prev_insulin']
HISTORY_COLS = MODEL_COLUMNS[-12:]

# What the doctor tells us about earlier encounters (extra columns on the raw row).
# A first encounter has n_prior_enc = 0 and the rest blank (NaN).
#   n_prior_enc      number of earlier admissions on record
#   prior_los_sum    total days in hospital over all earlier admissions
#   prior_emerg_adm  how many earlier admissions were emergency admissions
#   d1_seen_earlier  1 if this primary diagnosis (3-digit) was the primary diagnosis at ANY earlier
#                    admission (only needed when it differs from the previous stay's), else 0
#   last_*           the previous (most recent earlier) stay: time_in_hospital, num_medications,
#                    number_inpatient, diag_1/2/3, discharge_disposition_id, on_insulin (1/0)
LAST_COLS = ['last_time_in_hospital', 'last_num_medications', 'last_number_inpatient',
             'last_diag_1', 'last_diag_2', 'last_diag_3', 'last_discharge_disposition_id',
             'last_on_insulin']
HISTORY_INPUTS = ['n_prior_enc', 'prior_los_sum', 'prior_emerg_adm', 'd1_seen_earlier'] + LAST_COLS

CODE_COLS = ['admission_type_id', 'discharge_disposition_id', 'admission_source_id']


def icd_num(s):
    """Numeric ICD-9 code (e.g. 250.83); NaN for V/E codes and missing."""
    s = s.astype('string')
    return pd.to_numeric(s.where(s.str.match(r'^\d', na=False)), errors='coerce').astype('float64')


def between(n, lo, hi):
    """lo <= code < hi"""
    return (n >= lo) & (n < hi)


def cat3(n):
    """3-digit ICD-9 category"""
    return np.floor(n)


CHARLSON = {
    # condition: (weight, rule)  -- Deyo/Quan ICD-9 mapping, same as notebook 01
    'mi':            (1, lambda n: cat3(n).isin([410, 412])),
    'chf':           (1, lambda n: cat3(n) == 428),
    'pvd':           (1, lambda n: cat3(n).isin([440, 441]) | between(n, 443.9, 444)),
    'cevd':          (1, lambda n: between(n, 430, 439)),
    'dementia':      (1, lambda n: (cat3(n) == 290) | between(n, 294.1, 294.2) | between(n, 331.2, 331.3)),
    'cpd':           (1, lambda n: between(n, 490, 506)),
    'rheum':         (1, lambda n: cat3(n).isin([710, 714, 725])),
    'pud':           (1, lambda n: between(n, 531, 535)),
    'mild_liver':    (1, lambda n: cat3(n).isin([570, 571, 573])),
    'dm_simple':     (1, lambda n: between(n, 250, 250.4) | between(n, 250.8, 251)),
    'dm_comp':       (2, lambda n: between(n, 250.4, 250.8)),
    'paralysis':     (2, lambda n: cat3(n).isin([342, 343]) | between(n, 344.1, 344.2)),
    'renal':         (2, lambda n: cat3(n).isin([403, 404, 582, 583, 585, 586, 588])),
    'cancer':        (2, lambda n: between(n, 140, 173) | between(n, 174, 196) | between(n, 200, 209)),
    'severe_liver':  (3, lambda n: between(n, 456.0, 456.3) | between(n, 572.2, 572.9)),
    'mets':          (6, lambda n: between(n, 196, 200)),
    'hiv':           (6, lambda n: between(n, 42, 45)),
}


def dm_type(n):
    """Diabetes complication type from the first decimal digit of a 250.x code."""
    d = np.floor((n - 250) * 10 + 1e-6)
    return np.select(
        [cat3(n) != 250, d.isin([1, 2, 3]), d == 4, d == 5, d == 6, d == 7, d.isin([8, 9])],
        [None, 'Acute crisis', 'Renal', 'Eye', 'Nerve', 'Circulatory', 'Other/unspecified'],
        default='Uncomplicated')


def charlson_score(df, cols=DIAG_COLS):
    """Charlson comorbidity score from three ICD-9 columns (hierarchy: the severe form wins)."""
    diag_num = [icd_num(df[c]) for c in cols]
    flags = pd.DataFrame({k: np.any([rule(n).fillna(False).astype(bool) for n in diag_num], axis=0)
                          for k, (w, rule) in CHARLSON.items()}, index=df.index)
    flags.loc[flags['dm_comp'], 'dm_simple'] = False
    flags.loc[flags['severe_liver'], 'mild_liver'] = False
    flags.loc[flags['mets'], 'cancer'] = False
    weights = pd.Series({k: w for k, (w, _) in CHARLSON.items()})
    return (flags * weights).sum(axis=1).astype(int)


def diag_3digit(codes):
    """Primary diagnosis -> 3-digit ICD-9 category, as text: '250.83' -> '250', 'V57' -> 'V57',
    'E888.9' -> 'E888' (E codes keep 4 characters); missing -> 'Missing'."""
    d = pd.Series(codes).astype('string')
    out = d.str.split('.').str[0].where(~d.str.startswith('E', na=False), d.str[:4])
    return out.astype(object).where(d.notna(), 'Missing')


def history_inputs(raw):
    """For a whole table of encounters (notebook 01's rows, after the death/hospice exclusion):
    what a doctor would enter about each encounter's EARLIER encounters of the same patient,
    in time order by encounter_id. Used by records.py (uploaded visits), check_features.py and the tests."""
    h = raw[['patient_nbr', 'encounter_id']].copy()
    h['los'] = raw['time_in_hospital']
    h['emerg'] = (raw['admission_type_id'].astype(int) == 1).astype(int)
    h['d1'] = diag_3digit(raw['diag_1']).values
    h = h.sort_values(['patient_nbr', 'encounter_id'])
    by_patient = h.groupby('patient_nbr', sort=False)

    out = pd.DataFrame(index=h.index)
    out['n_prior_enc'] = by_patient.cumcount()
    out['prior_los_sum'] = by_patient['los'].cumsum() - h['los']
    out['prior_emerg_adm'] = by_patient['emerg'].cumsum() - h['emerg']
    seen, codes_so_far = [], {}
    for pid, code in zip(h['patient_nbr'].values, h['d1'].values):
        patient_codes = codes_so_far.setdefault(pid, set())
        seen.append(int(code in patient_codes))
        patient_codes.add(code)
    out['d1_seen_earlier'] = seen

    last = raw.loc[h.index, ['patient_nbr', 'time_in_hospital', 'num_medications', 'number_inpatient',
                             'diag_1', 'diag_2', 'diag_3', 'discharge_disposition_id', 'insulin']].copy()
    last['on_insulin'] = (last.pop('insulin') != 'No').astype(int)
    last = last.groupby('patient_nbr', sort=False).shift(1)      # previous encounter (blank if none)
    out[LAST_COLS] = last.rename(columns=lambda c: 'last_' + c)[LAST_COLS].values
    first = out['n_prior_enc'] == 0
    out.loc[first, ['prior_los_sum', 'prior_emerg_adm', 'd1_seen_earlier']] = np.nan
    return out.loc[raw.index]


def add_history(df):
    """The 12 patient-history features (notebook 01, "Patient history (earlier encounters)").
    Needs df['charlson'] for this encounter and the HISTORY_INPUTS columns (absent = first visit)."""
    for c in HISTORY_INPUTS:
        if c not in df:
            df[c] = 0 if c == 'n_prior_enc' else np.nan
    n = pd.to_numeric(df['n_prior_enc']).fillna(0).astype(int)
    has_prev = n > 0
    num = lambda c: pd.to_numeric(df[c], errors='coerce').astype(float).where(has_prev)

    df['n_prior_enc'] = n
    df['prev_los'] = num('last_time_in_hospital')
    df['prior_los_sum'] = num('prior_los_sum').fillna(0).astype(int)
    df['prior_emerg_adm'] = num('prior_emerg_adm').fillna(0).astype(int)
    df['prev_nmed_delta'] = df['num_medications'] - num('last_num_medications')
    df['prev_ninp_delta'] = df['number_inpatient'] - num('last_number_inpatient')
    last_diags = df[['last_diag_1', 'last_diag_2', 'last_diag_3']].rename(columns=lambda c: c[5:])
    df['prev_charlson'] = charlson_score(last_diags).astype(float).where(has_prev)
    df['charlson_delta'] = df['charlson'] - df['prev_charlson']
    disp = pd.to_numeric(df['last_discharge_disposition_id'], errors='coerce')
    df['prev_disp'] = disp.where(has_prev).astype('Int64').astype(str).where(has_prev, 'None').astype(object)
    d1_now, d1_prev = diag_3digit(df['diag_1']), diag_3digit(df['last_diag_1'])
    same = (d1_now.values == d1_prev.values)
    df['same_d1_as_prev'] = pd.Series(same.astype(float), index=df.index).where(has_prev)
    # Seen at the previous stay counts as seen before; otherwise the doctor's answer about older stays
    df['d1_seen_before'] = (has_prev & (same | (num('d1_seen_earlier') == 1))).astype(int)
    df['prev_insulin'] = num('last_on_insulin')
    return df


def build_features(raw):
    """raw: DataFrame with the raw diabetic_data.csv columns (missing = NaN).
    Optional HISTORY_INPUTS columns describe earlier encounters (absent = first visit).
    Returns a DataFrame with the 60 model columns."""
    df = raw.copy().reset_index(drop=True)

    diag_num = {c: icd_num(df[c]) for c in DIAG_COLS}

    def any_diag(rule):
        out = pd.Series(False, index=df.index)
        for c in DIAG_COLS:
            out |= rule(diag_num[c]).fillna(False).astype(bool)
        return out

    # --- LACE (modified) ---
    los = df['time_in_hospital']
    lace_L = np.select(
        [los < 1, los == 1, los == 2, los == 3, los.between(4, 6), los.between(7, 13), los >= 14],
        [0, 1, 2, 3, 4, 5, 7])
    lace_A = np.where(df['admission_type_id'].astype(int) == 1, 3, 0)

    df['charlson'] = charlson_score(df)

    lace_C = np.where(df['charlson'] >= 4, 5, df['charlson'])
    lace_E = df['number_emergency'].clip(upper=4)
    df['lace'] = (lace_L + lace_A + lace_C + lace_E).astype(int)

    # --- Engineered features ---
    df['total_prior_visits'] = df[['number_outpatient', 'number_emergency', 'number_inpatient']].sum(axis=1)

    c1 = cat3(diag_num['diag_1'])
    df['diag_1_group'] = np.select(
        [
            df['diag_1'].isna(),
            c1 == 250,
            c1.between(390, 459) | (c1 == 785),
            c1.between(460, 519) | (c1 == 786),
            c1.between(520, 579) | (c1 == 787),
            c1.between(800, 999),
            c1.between(710, 739),
            c1.between(580, 629) | (c1 == 788),
            c1.between(140, 239),
        ],
        ['Missing', 'Diabetes', 'Circulatory', 'Respiratory', 'Digestive',
         'Injury', 'Musculoskeletal', 'Genitourinary', 'Neoplasms'],
        default='Other')
    df['diabetes_primary'] = (c1 == 250).astype(int)

    df['dm_complication'] = None
    for c in DIAG_COLS:
        t = pd.Series(dm_type(diag_num[c]), index=df.index)
        df['dm_complication'] = df['dm_complication'].fillna(t)
    df['dm_complication'] = df['dm_complication'].fillna('No diabetes code')

    df['has_heart_failure'] = any_diag(lambda n: cat3(n) == 428).astype(int)
    df['has_ckd'] = any_diag(lambda n: cat3(n).isin([585, 403, 404])).astype(int)
    df['has_copd'] = any_diag(lambda n: between(n, 490, 497)).astype(int)

    df['n_diabetes_meds'] = (df[MED_COLS] != 'No').sum(axis=1)
    df['n_dose_changes'] = df[MED_COLS].isin(['Up', 'Down']).sum(axis=1)
    df['on_insulin'] = (df['insulin'] != 'No').astype(int)
    df['insulin_up'] = (df['insulin'] == 'Up').astype(int)

    df['meds_per_day'] = df['num_medications'] / df['time_in_hospital']
    df['labs_per_day'] = df['num_lab_procedures'] / df['time_in_hospital']

    age_lower = df['age'].str.extract(r'\[(\d+)')[0].astype(int)
    df['age_70plus'] = (age_lower >= 70).astype(int)
    df['age_80plus'] = (age_lower >= 80).astype(int)

    # --- Patient history (earlier encounters) ---
    df = add_history(df)

    # --- Column clean-up: same types as X_train ---
    X = df[MODEL_COLUMNS].copy()
    X[CODE_COLS] = X[CODE_COLS].astype(int).astype(str)
    return X
