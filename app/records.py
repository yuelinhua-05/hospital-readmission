"""
Patient records: an uploaded Excel file of visits (one row per admission), checked, put in time order
per patient, and scored. Each visit's risk uses that patient's EARLIER visits in the file through the
12 patient-history features, built with the unchanged notebook-01 rules in features.py
(history_inputs() + build_features(), with patient_nbr = record number and encounter_id = time order).

No Streamlit here. Nothing is written to disk: files are read from and written to bytes in memory, and
the records live only in the caller's session (st.session_state['records']).

Rules (see README, "Patient records (uploaded visits)"):
- Visit order per patient: admission date, then Visit ID (numbers compared as numbers when all of the
  patient's Visit IDs are numbers, otherwise as text; blank IDs last), then file order / order added.
- Death/hospice discharges are kept but never scored and never counted as earlier visits
  (notebook 01 drops them before building the history).
- A visit that needs fixing isn't scored, and the patient's later visits wait for it (their risk uses it).
- Every add / edit / delete recomputes the whole patient; uploads score every patient in one model call.
"""
import datetime as dt
import functools
import io
import os
import re
import sys
import threading
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from features import HISTORY_INPUTS, MODEL_COLUMNS, build_features, history_inputs
from model import as_percent, calibrate_many, raw_scores, risk_band
from schema import (ADMISSION_SOURCE, ADMISSION_TYPE, DISCHARGE, EMPTY_FORM, EXCLUDED_DISCHARGE, HISTORY_FIELDS,
                    MED_LABELS, MED_STATUS, OTHER_MEDS, PAYERS, RACES, VISIT_FIELDS, is_valid_icd9,
                    normalize_icd9_series, plain_payer, plain_words, values_to_raw)

LEVELS = ('file', 'rejected', 'needs_fixing', 'warning', 'info')
SLOW_ROWS = 50_000          # above this, say that checking may be slow (no hard limit)
STATUS_WORDS = {'scored': 'Scored', 'needs_fixing': 'Needs fixing', 'waiting': 'Waiting',
                'not_scored': 'Not scored'}


# ---------------------------------------------------------------------------
# Problems found in a file or a form
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Problem:
    row: int | None            # Excel row number (None for visits added in the app / a form)
    mrn: str | None
    column: str | None         # column header as in the template ("Length of stay (days)")
    value: str | None          # the value found, as text
    message: str               # what happened + what to do
    level: Literal['file', 'rejected', 'needs_fixing', 'warning', 'info']
    visit_uid: int | None = None
    kind: str = ''             # machine-readable reason ('blank', 'unknown_code', 'same_date', ...)
    short: str = ''            # what happened, in a few words ("Length of stay is blank")
    field: str | None = None   # visit field (form key) the problem is about, e.g. 'time_in_hospital'


class UploadError(Exception):
    """The file can't be used at all (nothing loaded). .problems are 'file'-level Problems."""
    def __init__(self, problems):
        self.problems = problems
        super().__init__(' '.join(p.message for p in problems))


@dataclass
class Records:
    """Everything about an open file, kept only in the browser session."""
    visits: pd.DataFrame        # index visit_uid; mrn, admission_date, source_visit_id, file_row, seq, VISIT_FIELDS
    problems: list
    source_name: str
    loaded_at: pd.Timestamp
    changes: int = 0
    derived: pd.DataFrame = None    # index visit_uid: visit_no, n_earlier, status, note, score, chance, percent, band, scored_at, primary_group
    X: pd.DataFrame = None          # index visit_uid, the 60 model columns, scored visits only
    history: pd.DataFrame = None    # index visit_uid, features.HISTORY_INPUTS, scored visits only
    versions: dict = field(default_factory=dict)   # per MRN, +1 on every change (UI memo key)
    specialties: list = field(default_factory=list)
    payers: list = field(default_factory=list)
    next_uid: int = 1
    next_seq: int = 1
    # Two page runs of one session can overlap (e.g. a double-clicked Predict): every function below that
    # reads or changes the records holds this lock, so nobody sees a half-updated state. Re-entrant,
    # because these functions call each other. Not copied or pickled (a fresh lock is made instead).
    lock: object = field(default_factory=threading.RLock, repr=False, compare=False)

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop('lock', None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.lock = threading.RLock()


def _locked(fn):
    """Run fn(rec, ...) while holding rec's lock."""
    @functools.wraps(fn)
    def run(rec, *args, **kwargs):
        if rec is None:
            return fn(rec, *args, **kwargs)
        with _lock_of(rec):
            return fn(rec, *args, **kwargs)
    return run


_LOCK_FOR_OLD_RECORDS = threading.Lock()


def _lock_of(rec):
    """rec.lock, made on first use for Records objects created before the lock existed."""
    lock = getattr(rec, 'lock', None)
    if lock is None:
        with _LOCK_FOR_OLD_RECORDS:
            lock = getattr(rec, 'lock', None)
            if lock is None:
                lock = rec.lock = threading.RLock()
    return lock


# ---------------------------------------------------------------------------
# Template columns
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Column:
    key: str                  # visit field
    header: str               # header in the Excel template
    required: bool
    kind: str                 # mrn, date, id, int, gender, choice, code, icd, float, med, change
    allowed: dict | None      # code -> label for coded columns (None when it depends on the model's lists)
    aliases: tuple            # other accepted headers (raw dataset names etc.)
    help: str
    minimum: int | None = None

    @property
    def label(self):
        """Header without units, used in messages ("Length of stay")."""
        return re.sub(r'\s*\(.*?\)$', '', self.header)


YES_NO = {'Yes': 'Yes', 'No': 'No'}
TEMPLATE_COLUMNS = [
    Column('mrn', 'Record number (MRN)', True, 'mrn', None, ('patient_nbr', 'mrn', 'patient number'),
           "The patient's record number. Keep leading zeros (this column is text)."),
    Column('admission_date', 'Admission date', True, 'date', None, ('date admitted', 'date of admission'),
           'An Excel date, or text written YYYY-MM-DD (e.g. 2026-03-12).'),
    Column('source_visit_id', 'Visit ID', False, 'id', None, ('encounter_id', 'encounter id', 'visit number'),
           'Optional. Used to order two admissions on the same day.'),
    Column('age', 'Age (years)', True, 'int', None, ('age',), 'Age in whole years at this admission.', 0),
    Column('gender', 'Gender', True, 'gender', {'Female': 'Female', 'Male': 'Male'}, (), 'Female or Male.'),
    Column('race', 'Race', False, 'choice', None, (), 'Blank = unknown.'),
    Column('payer_code', 'Insurance', False, 'choice', None, ('payer_code', 'payer'),
           'Code (e.g. MC) or name (e.g. Medicare). Blank = unknown.'),
    Column('admission_type_id', 'Admission type', True, 'code', ADMISSION_TYPE, (),
           'Code or label from the Codes sheet.'),
    Column('admission_source_id', 'Admitted from', True, 'code', ADMISSION_SOURCE, ('admission source',),
           'Code or label from the Codes sheet.'),
    Column('discharge_disposition_id', 'Discharged to', True, 'code', {**DISCHARGE, **EXCLUDED_DISCHARGE},
           ('discharge disposition',),
           'Code or label from the Codes sheet. Death and hospice visits are kept but not scored.'),
    Column('medical_specialty', 'Admitting specialty', False, 'choice', None, ('specialty',),
           'Label from the Codes sheet. Blank = unknown.'),
    Column('time_in_hospital', 'Length of stay (days)', True, 'int', None, (), 'Whole days, 1 or more.', 1),
    Column('num_medications', 'Medications given', True, 'int', None, (),
           'Number of distinct medicines given during this stay.', 0),
    Column('num_lab_procedures', 'Lab tests', True, 'int', None, ('lab procedures',),
           'Number of lab tests done during this stay.', 0),
    Column('num_procedures', 'Procedures', True, 'int', None, (),
           'Number of procedures during this stay, not counting lab tests.', 0),
    Column('diag_1', 'Primary diagnosis (ICD-9)', True, 'icd', None, ('primary diagnosis',),
           'ICD-9 code, e.g. 428 or 250.02.'),
    Column('diag_2', 'Secondary diagnosis (ICD-9)', False, 'icd', None, ('secondary diagnosis',),
           'Optional ICD-9 code.'),
    Column('diag_3', 'Additional diagnosis (ICD-9)', False, 'icd', None, ('additional diagnosis',),
           'Optional ICD-9 code.'),
    Column('number_diagnoses', 'Total diagnoses', True, 'int', None, (),
           'All diagnoses on the record, 1 or more.', 1),
    Column('number_inpatient', 'Inpatient admissions, past year', True, 'int', None, ('inpatient admissions',),
           'Inpatient admissions in the year before this one.', 0),
    Column('number_emergency', 'Emergency visits, past year', True, 'int', None, ('emergency visits',),
           'Emergency visits in the year before this admission.', 0),
    Column('number_outpatient', 'Outpatient visits, past year', True, 'int', None, ('outpatient visits',),
           'Outpatient visits in the year before this admission.', 0),
    Column('A1Cresult', 'HbA1c (%)', False, 'float', None, ('hba1c', 'a1c'), 'Blank = not tested.'),
    Column('max_glu_serum', 'Max glucose (mg/dL)', False, 'float', None, ('max glucose', 'max_glu_serum'),
           'Highest serum glucose during the stay. Blank = not tested.'),
    Column('insulin', 'Insulin', True, 'med', MED_STATUS, (), 'Not prescribed, Steady dose, Dose increased or Dose decreased.'),
    Column('metformin', 'Metformin', True, 'med', MED_STATUS, (), 'Not prescribed, Steady dose, Dose increased or Dose decreased.'),
    Column('change', 'Medication changed', True, 'change', YES_NO, ('change',),
           'Yes or No: any dose change or switch of diabetes medication this stay.'),
] + [Column(m, MED_LABELS[m], False, 'med', MED_STATUS, (m,), 'Blank = not prescribed.')
     for m in OTHER_MEDS]
COLUMNS = {c.key: c for c in TEMPLATE_COLUMNS}
REQUIRED_COLUMNS = [c for c in TEMPLATE_COLUMNS if c.required]


def _norm(text):
    """Header / label matching ignores case, spaces and punctuation."""
    return re.sub(r'[^a-z0-9]', '', str(text).lower())


HEADER_LOOKUP = {}
for _c in TEMPLATE_COLUMNS:
    for _name in (_c.header, _c.label, _c.key, *_c.aliases):
        HEADER_LOOKUP.setdefault(_norm(_name), _c.key)

MED_LOOKUP = {_norm(k): k for k in MED_STATUS} | {_norm(v): k for k, v in MED_STATUS.items()} | {
    'increased': 'Up', 'decreased': 'Down'}
CHANGE_LOOKUP = {'yes': 'Ch', 'ch': 'Ch', 'changed': 'Ch', 'no': 'No'}
GENDER_LOOKUP = {'female': 'Female', 'male': 'Male'}
_UNKNOWN = '\x00unknown'     # lookup result for an explicit "Unknown" (-> blank, no warning)


@functools.lru_cache(maxsize=32)
def _choice_lookup_cached(key, specialties, payers):
    """Accepted spellings -> stored value for Race, Admitting specialty and Insurance."""
    if key == 'race':
        values = {r: plain_words(r) for r in RACES}
    elif key == 'medical_specialty':
        values = {s: plain_words(s) for s in specialties}
    else:
        values = {p: plain_payer(p) for p in payers} | {p: n for p, n in PAYERS.items() if p in payers}
    out = {}
    for value, label in values.items():
        stored = _UNKNOWN if value == 'Unknown' else value
        out.setdefault(_norm(value), stored)
        out.setdefault(_norm(label), stored)
        if key == 'payer_code' and value in PAYERS:
            out.setdefault(_norm(PAYERS[value]), stored)
    out['unknown'] = _UNKNOWN
    return out


def _choice_lookup(key, specialties, payers):
    return _choice_lookup_cached(key, tuple(specialties), tuple(payers))


def _code_lookup(allowed):
    return {_norm(label): code for code, label in allowed.items()}


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------
FIX_FILE = 'fix it in the file, or open the visit and click Edit.'
TODO = {
    ('blank', 'file'): "It's required: " + FIX_FILE,
    ('blank', 'form'): "It's required: fill it in.",
    ('fix', 'file'): FIX_FILE[0].upper() + FIX_FILE[1:],
    ('fix', 'form'): 'Correct it before saving.',
    'gender': 'Only Female or Male can be scored: ',
    'unknown_choice': 'It was treated as unknown.',
    'not_number_lab': 'It was treated as not tested.',
    'icd': 'It will be treated as an unrecognised code.',
    'future': 'Check the date.',
    'age_drop': 'Check the age.',
    'same_date': 'Visits on the same day are ordered by Visit ID, then by their order in the file.',
    'death_hospice': "Kept in the file but not scored, and not counted as an earlier visit.",
}


def _todo(kind, level, context):
    if level == 'needs_fixing':
        if kind == 'gender':
            return TODO['gender'] + (FIX_FILE if context == 'file' else 'correct it before saving.')
        return TODO[('blank' if kind == 'blank' else 'fix', context)]
    return TODO.get(kind, '')


def _prefix(row, mrn, visit_no=None):
    if row is not None and not pd.isna(row):
        return f'Row {int(row)} (record {mrn}): '
    if visit_no is not None:
        return f'Visit {visit_no} (record {mrn}): '
    return ''


# ---------------------------------------------------------------------------
# Reading cells
# ---------------------------------------------------------------------------
_WHOLE_FLOAT = re.compile(r'^(-?\d+)\.0+$')


def _cell_text(v):
    """One distinct cell value -> trimmed text, or None if blank. Excel numbers that are whole lose
    '.0' (4521.0 -> '4521'); dates read as 'YYYY-MM-DD 00:00:00'."""
    if v is None or v is pd.NaT or v is pd.NA:
        return None
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return None
        return _WHOLE_FLOAT.sub(r'\1', str(float(v)))
    t = str(v).strip()
    return t or None


def _per_value(values, fn):
    """fn applied once per DISTINCT value (pd.factorize), then spread back to every row with numpy:
    vectorised over rows, so a 10,000-row column costs about as much as its few distinct values."""
    arr = values.to_numpy(dtype=object) if isinstance(values, pd.Series) else np.asarray(values, dtype=object)
    codes, uniques = pd.factorize(arr)
    out = np.empty(len(uniques) + 1, dtype=object)
    out[:-1] = [fn(u) for u in uniques]
    out[-1] = fn(None)                       # code -1 = blank
    return out[codes]


def _text(s):
    """Cells -> trimmed text (object Series, NaN = blank)."""
    t = pd.Series(_per_value(s, _cell_text), index=s.index, dtype=object)
    return t.where(t.notna(), np.nan)


def _lookup(t, lookup):
    """Text -> value by matching ignoring case, spaces and punctuation (None if blank or unknown)."""
    return pd.Series(_per_value(t, lambda x: None if x is None or (isinstance(x, float) and np.isnan(x))
                                else lookup.get(_norm(x))), index=t.index, dtype=object)


def _none_for_blank(s):
    """Object column with None (not NaN) for blanks, like the form's empty selectbox."""
    return pd.Series(s.astype(object).to_numpy(dtype=object, na_value=None), index=s.index, dtype=object)


_DATE = re.compile(r'^(\d{4}-\d{2}-\d{2})(?:[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?$')


def _dates(s):
    """Excel date cells or YYYY-MM-DD text -> datetime64[ns] (date only); anything else -> NaT.
    No day/month guessing: '03/04/2026' is not read."""
    t = _text(s)
    part = t.str.extract(_DATE)[0]
    return pd.to_datetime(part, format='%Y-%m-%d', errors='coerce').astype('datetime64[ns]')


def _parse(df, specialties, payers, context, today):
    """Check and type every visit field, one column at a time (vectorised).
    df: object columns named by visit field (missing optional columns allowed), plus 'mrn',
    'admission_date', 'source_visit_id'. Returns (typed DataFrame, list of problem dicts)."""
    n = len(df)
    idx = df.index
    typed = pd.DataFrame(index=idx)
    found = []   # problem dicts: pos (index label), key, value, short, level, kind

    def add(mask, key, short, level, kind, values=None):
        if not mask.any():
            return
        sub = idx[mask.values]
        vals = (values if values is not None else texts[key])[mask]
        shorts = short[mask] if isinstance(short, pd.Series) else pd.Series(short, index=sub)
        for pos, val, sh in zip(sub, vals.values, shorts.values):
            found.append({'pos': pos, 'key': key, 'value': None if pd.isna(val) else str(val),
                          'short': sh, 'level': level, 'kind': kind})

    texts = {}
    for c in TEMPLATE_COLUMNS:
        col = df[c.key] if c.key in df else pd.Series(np.nan, index=idx, dtype=object)
        texts[c.key] = _text(col) if c.kind not in ('icd', 'date') else col

    typed['mrn'] = texts['mrn'].fillna('').astype('str')
    typed['admission_date'] = _dates(df['admission_date']) if 'admission_date' in df else pd.Series(
        pd.NaT, index=idx, dtype='datetime64[ns]')
    typed['source_visit_id'] = texts['source_visit_id'].fillna('').astype('str')
    future = typed['admission_date'] > today
    add(future, 'admission_date', 'Admission date ' + typed['admission_date'].dt.strftime('%d %b %Y').fillna('')
        + ' is in the future', 'warning', 'future', typed['admission_date'].dt.strftime('%Y-%m-%d'))

    for c in TEMPLATE_COLUMNS[3:]:
        t = texts[c.key]
        blank = t.isna() if c.kind != 'icd' else None
        if c.kind == 'int':
            num = pd.to_numeric(t, errors='coerce')
            finite = num.notna() & np.isfinite(num.fillna(0))
            not_num = blank.eq(False) & ~finite
            not_whole = finite & (num != np.floor(num))
            below = finite & ~not_whole & (num < c.minimum)
            ok = finite & ~not_whole & ~below
            typed[c.key] = num.where(ok).astype('Int64')
            add(not_num, c.key, f'{c.label} is "' + t + '", not a number', 'needs_fixing', 'not_number')
            add(not_whole, c.key, f'{c.label} is ' + t + ', not a whole number', 'needs_fixing', 'not_whole')
            add(below, c.key, f'{c.label} is ' + t + f', below the minimum of {c.minimum}', 'needs_fixing', 'below_min')
        elif c.kind == 'float':
            num = pd.to_numeric(t, errors='coerce')
            ok = num.notna() & np.isfinite(num.fillna(0)) & (num >= 0)
            typed[c.key] = num.where(ok).astype('float64')
            add(blank.eq(False) & ~ok, c.key, f'{c.label} is "' + t + '", not a number of 0 or more',
                'warning', 'not_number_lab')
        elif c.kind == 'code':
            num = pd.to_numeric(t, errors='coerce')
            whole = num.notna() & np.isfinite(num.fillna(0.5)) & (num == np.floor(num.fillna(0.5)))
            by_code = num.where(whole & num.isin(list(c.allowed)))
            by_label = pd.to_numeric(_lookup(t, _code_lookup(c.allowed)))
            code = by_code.fillna(by_label)
            typed[c.key] = pd.to_numeric(code).astype('Int64')
            add(blank.eq(False) & code.isna(), c.key, f'{c.label} "' + t + '" is not a known option',
                'needs_fixing', 'unknown_code')
        elif c.kind == 'choice':
            value = _lookup(t, _choice_lookup(c.key, specialties, payers))
            unknown = blank.eq(False) & value.isna()
            typed[c.key] = _none_for_blank(value.where(value != _UNKNOWN))
            add(unknown, c.key, f'{c.label} "' + t + '" is not recognised', 'warning', 'unknown_choice')
            blank = None   # optional
        elif c.kind in ('gender', 'med', 'change'):
            lookup = {'gender': GENDER_LOOKUP, 'med': MED_LOOKUP, 'change': CHANGE_LOOKUP}[c.kind]
            value = _lookup(t, lookup)
            if c.kind == 'med' and not c.required:
                value = value.where(blank.eq(False), 'No')     # blank = not prescribed
            bad = blank.eq(False) & value.isna()
            typed[c.key] = _none_for_blank(value)
            if c.kind == 'gender':
                add(bad, c.key, 'Gender is "' + t + '"', 'needs_fixing', 'gender')
            else:
                add(bad, c.key, f'{c.label} "' + t + '" is not a known option', 'needs_fixing', 'unknown_code')
        elif c.kind == 'icd':
            code = normalize_icd9_series(t.astype(object))
            typed[c.key] = code.astype(object)
            blank = code == ''
            valid_codes = [x for x in code.unique() if x and is_valid_icd9(x)]
            invalid = ~blank & ~code.isin(valid_codes)
            add(invalid, c.key, '"' + code + f'" in {c.label} doesn\'t look like an ICD-9 code (e.g. 428, 250.02, V58)',
                'warning', 'icd', code)
        if c.required and blank is not None:
            add(blank, c.key, f'{c.label} is blank', 'needs_fixing', 'blank', pd.Series(None, index=idx, dtype=object))
    return typed, found


def _problem_objects(found, typed, context, rows=None, uids=None):
    """Problem dicts -> Problem objects with the full message ("Row 14 (record 004521): ...")."""
    out = []
    for p in found:
        pos = p['pos']
        mrn = typed.at[pos, 'mrn'] if pos in typed.index else None
        row = rows.get(pos) if rows is not None else None
        prefix = _prefix(row, mrn) if context == 'file' else ''
        todo = _todo(p['kind'], p['level'], context)
        message = f"{prefix}{p['short']}. {todo}".strip()
        out.append(Problem(row=None if row is None else int(row), mrn=mrn, column=COLUMNS[p['key']].header,
                           value=p['value'], message=message, level=p['level'],
                           visit_uid=None if uids is None else uids.get(pos), kind=p['kind'],
                           short=p['short'], field=p['key']))
    return out


# ---------------------------------------------------------------------------
# Upload
# ---------------------------------------------------------------------------
def _file_error(message, kind):
    return UploadError([Problem(None, None, None, None, message, 'file', kind=kind, short=message)])


def _join_words(words):
    return words[0] if len(words) == 1 else ', '.join(words[:-1]) + ' and ' + words[-1]


def read_upload(data, name, scorer, specialties, payers):
    """Excel bytes -> checked and scored Records. Raises UploadError if the file can't be used."""
    lower = (name or '').lower()
    if lower.endswith('.xls'):
        raise _file_error('This is an older Excel file (.xls). Open it in Excel, save it as .xlsx '
                          '(Excel Workbook), then open that file here.', 'xls')
    if lower.endswith('.csv'):
        raise _file_error('This is a CSV file. Open it in Excel, save it as .xlsx (Excel Workbook), '
                          'then open that file here.', 'not_xlsx')
    if not lower.endswith(('.xlsx', '.xlsm')):
        raise _file_error('This isn\'t an Excel .xlsx file. Download the blank template, fill it in, '
                          'and open that file here.', 'not_xlsx')
    import openpyxl
    try:
        wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except Exception:
        raise _file_error('This file could not be read as an Excel workbook (it may be damaged or '
                          'password-protected). Save it again as .xlsx, or use the blank template.', 'unreadable')
    try:
        names = wb.sheetnames
        sheet = next((s for s in names if s.strip().lower() == 'visits'), names[0] if names else None)
        rows = [] if sheet is None else list(wb[sheet].iter_rows(values_only=True))
    finally:
        wb.close()
    header_row = 1
    while rows and all(v is None or (isinstance(v, str) and not v.strip()) for v in rows[0]):
        rows = rows[1:]          # empty rows above the column names are skipped
        header_row += 1
    if not rows:
        raise _file_error('This file has no sheet with column names. Download the blank template to see '
                          'the expected columns.', 'no_headers')
    width = max(len(r) for r in rows)
    header = list(rows[0]) + [None] * (width - len(rows[0]))
    body = pd.DataFrame([tuple(r) + (None,) * (width - len(r)) for r in rows[1:]], dtype=object,
                        columns=range(width))
    body.columns = [h if h is not None else f'\x00col{i}' for i, h in enumerate(header)]
    return records_from_frame(body, name, scorer, specialties, payers, first_row=header_row + 1)


def records_from_frame(df, name, scorer, specialties, payers, first_row=2):
    """A table of visits (one row per admission, template or raw dataset headers) -> checked and
    scored Records. first_row = Excel row number of df's first row (for messages)."""
    today = pd.Timestamp.today().normalize()
    problems = []
    # 1. Match headers (case, spaces and punctuation ignored); unknown columns are ignored
    keys, unknown = {}, []
    for col in df.columns:
        if isinstance(col, str) and col.startswith('\x00col'):
            continue
        key = HEADER_LOOKUP.get(_norm(col)) if col is not None and not (
            isinstance(col, float) and np.isnan(col)) else None
        if key is None or key in keys.values():
            if str(col).strip():
                unknown.append(str(col).strip())
            continue
        keys[col] = key
    if not keys and not len(df.columns):
        raise _file_error('This file has no sheet with column names. Download the blank template to see '
                          'the expected columns.', 'no_headers')
    missing = [c.header for c in REQUIRED_COLUMNS if c.key not in keys.values()]
    if missing:
        n = len(missing)
        what = f'{n} required column' + ('s' if n > 1 else '')
        raise _file_error(f'This file is missing {what}: {_join_words(missing)}. Download the blank '
                          'template to see the expected columns.', 'missing_columns')
    df = df[list(keys)].rename(columns=keys).astype(object)
    df.index = pd.RangeIndex(len(df)) + first_row          # index = Excel row number
    if unknown:
        problems.append(Problem(None, None, None, ', '.join(unknown),
                                f'{len(unknown)} column' + (' was' if len(unknown) == 1 else 's were')
                                + f' not recognised and ignored: {", ".join(unknown)}.', 'info',
                                kind='unknown_columns', short='Columns ignored'))

    # 2. Empty rows are skipped silently
    texts = pd.DataFrame({c: _text(df[c]) for c in df.columns}, index=df.index)
    df = df[texts.notna().any(axis=1)]
    texts = texts.loc[df.index]
    if not len(df):
        raise _file_error('This file has the column names but no visits (no data rows). Add one row per '
                          'admission, then open it again.', 'no_rows')
    if len(df) > SLOW_ROWS:
        problems.append(Problem(None, None, None, str(len(df)),
                                f'This file has {len(df):,} visits, so checking and scoring may be slow.',
                                'info', kind='large_file', short='Large file'))

    # 3. Rows that can't be loaded: no record number, no readable admission date, exact copies
    mrn = texts['mrn']
    dates = _dates(df['admission_date'])
    no_mrn = mrn.isna()
    no_date = ~no_mrn & dates.isna()
    for pos in df.index[no_mrn.values]:
        problems.append(Problem(int(pos), None, COLUMNS['mrn'].header, None,
                                f'Row {pos}: Record number is blank. This row was not loaded: add the record '
                                'number in the file and open it again.', 'rejected', kind='no_mrn',
                                short='Record number is blank', field='mrn'))
    for pos in df.index[no_date.values]:
        raw = texts.at[pos, 'admission_date']
        what = 'is blank' if pd.isna(raw) else f'"{raw}" could not be read'
        problems.append(Problem(int(pos), mrn[pos], COLUMNS['admission_date'].header,
                                None if pd.isna(raw) else str(raw),
                                f'Row {pos} (record {mrn[pos]}): Admission date {what}. Use an Excel date or '
                                'YYYY-MM-DD (e.g. 2026-03-12). This row was not loaded.', 'rejected',
                                kind='bad_date', short=f'Admission date {what}', field='admission_date'))
    keep = ~no_mrn & ~no_date
    key_text = texts[keep].fillna('\x00')
    dup = key_text.duplicated(keep='first')
    if dup.any():
        first_of = key_text.reset_index().groupby(list(key_text.columns), sort=False)['index'].transform('first')
        first_of.index = key_text.index
        for pos in key_text.index[dup.values]:
            problems.append(Problem(int(pos), mrn[pos], None, None,
                                    f'Row {pos} (record {mrn[pos]}): Exact copy of row {first_of[pos]}. '
                                    'Only the first copy was loaded.', 'rejected', kind='duplicate',
                                    short=f'Exact copy of row {first_of[pos]}'))
        keep &= ~keep.index.isin(key_text.index[dup.values])
    df = df[keep]

    # 4. Check and type every field (vectorised, one column at a time)
    typed, found = _parse(df, specialties, payers, 'file', today)
    typed['file_row'] = pd.array(df.index, dtype='Int64')
    typed['seq'] = np.asarray(df.index, dtype='int64')
    uids = pd.RangeIndex(1, len(typed) + 1)
    pos_to_uid = dict(zip(typed.index, uids))
    rows = dict(zip(typed.index, typed.index))
    problems += _problem_objects(found, typed, 'file', rows, pos_to_uid)
    typed.index = pd.Index(uids, name='visit_uid')
    visits = typed[['mrn', 'admission_date', 'source_visit_id', 'file_row', 'seq'] + VISIT_FIELDS]

    rec = Records(visits=visits, problems=problems, source_name=name, loaded_at=pd.Timestamp.now(),
                  specialties=list(specialties), payers=list(payers),
                  next_uid=len(visits) + 1, next_seq=int(visits['seq'].max()) + 1)
    rec.versions = {m: 1 for m in visits['mrn'].unique()}
    _score(rec, list(rec.versions), scorer)
    return rec


# ---------------------------------------------------------------------------
# Ordering and scoring
# ---------------------------------------------------------------------------
def _ordered(visits):
    """Visits sorted into time order per patient (see module docstring)."""
    if not len(visits):
        return visits
    vid = visits['source_visit_id'].astype('str')
    blank_id = vid == ''
    num = pd.to_numeric(vid.where(~blank_id), errors='coerce')
    numeric_ok = (num.notna() | blank_id).groupby(visits['mrn']).transform('all')
    keys = pd.DataFrame({
        'mrn': visits['mrn'], 'date': visits['admission_date'], 'blank': blank_id.astype(int),
        'num': num.where(numeric_ok), 'txt': vid.where(~numeric_ok, ''), 'seq': visits['seq']},
        index=visits.index)
    order = keys.sort_values(['mrn', 'date', 'blank', 'num', 'txt', 'seq'], kind='mergesort').index
    return visits.loc[order]


ORDER_KINDS = ('same_date', 'age_drop', 'death_hospice')


def _concat(a, b):
    """Concatenate keeping dtypes (an empty side is skipped, so it can't change them)."""
    if a is None or not len(a):
        return b
    if b is None or not len(b):
        return a
    return pd.concat([a, b])


@_locked
def _score(rec, mrns, scorer):
    """Recompute everything for these patients: order, status, history, features, risk (one model call)."""
    in_scope = rec.visits['mrn'].isin(mrns)
    v = _ordered(rec.visits[in_scope])
    uids = v.index
    mrn = v['mrn']
    fixing = {p.visit_uid for p in rec.problems if p.level == 'needs_fixing' and p.visit_uid is not None}
    excluded = v['discharge_disposition_id'].isin(list(EXCLUDED_DISCHARGE)).fillna(False).astype(bool)
    has_fix = pd.Series(uids.isin(list(fixing)), index=uids) & ~excluded
    blocked = has_fix.astype(int).groupby(mrn.values).cummax().astype(bool)
    status = pd.Series(np.select([excluded, has_fix, blocked], ['not_scored', 'needs_fixing', 'waiting'],
                                 'scored'), index=uids)
    included = (~excluded).astype(int)
    visit_no = mrn.groupby(mrn.values).cumcount() + 1
    n_earlier = included.groupby(mrn.values).cumsum() - included

    # Scored visits: features with the notebook-01 rules, history from the earlier scored visits only
    scored = status == 'scored'
    X = hist = None
    scores = np.empty(0)
    if scored.any():
        sv = v[scored]
        raw = values_to_raw(sv[VISIT_FIELDS])
        raw['patient_nbr'] = sv['mrn'].values
        raw['encounter_id'] = np.arange(len(sv), dtype='int64')     # time order (sv is sorted)
        hist = history_inputs(raw)
        X = build_features(raw.join(hist))
        X.index = sv.index
        scores = raw_scores(scorer.model, X)
    chances = calibrate_many(scores, scorer.calibration)
    # Primary diagnosis group (features.py rule) also for death/hospice visits with complete values,
    # so every visit that can be described is ("996 · Injury"); no model call
    group = pd.Series(None, index=uids, dtype=object)
    if X is not None:
        group[X.index] = X['diag_1_group'].astype(object).values
    describable = (status == 'not_scored') & ~pd.Series(uids.isin(list(fixing)), index=uids)
    if describable.any():
        group[describable[describable].index] = build_features(
            values_to_raw(v.loc[describable, VISIT_FIELDS]))['diag_1_group'].astype(object).values

    derived = pd.DataFrame({'visit_no': visit_no.astype(int), 'n_earlier': n_earlier.astype(int),
                            'status': status.astype(object), 'note': '', 'score': np.nan, 'chance': np.nan,
                            'percent': None, 'band': None, 'scored_at': pd.NaT,
                            'primary_group': group}, index=uids)
    derived['percent'] = derived['percent'].astype(object)
    derived['band'] = derived['band'].astype(object)
    if scored.any():
        derived.loc[scored, 'score'] = scores
        derived.loc[scored, 'chance'] = chances
        derived.loc[scored, 'percent'] = [as_percent(c) for c in chances]
        derived.loc[scored, 'band'] = [risk_band(c, scorer.calibration) for c in chances]
        derived.loc[scored, 'scored_at'] = pd.Timestamp.now()

    # Notes, and the patient-level problems (same date, age lower than before, death/hospice)
    uid_set = set(uids)
    rec.problems = [p for p in rec.problems if not (p.kind in ORDER_KINDS and p.visit_uid in uid_set)]
    first_problem = {}
    for p in rec.problems:
        if p.level == 'needs_fixing' and p.visit_uid is not None and p.visit_uid not in first_problem:
            first_problem[p.visit_uid] = p.short
    notes = pd.Series('', index=uids, dtype=object)
    for uid in uids[(status == 'needs_fixing').values]:
        notes[uid] = 'Needs fixing: ' + first_problem.get(uid, 'a value needs checking')
    first_fix_no = visit_no.where(has_fix).groupby(mrn.values).transform('min')
    waiting = status == 'waiting'
    if waiting.any():
        notes[waiting] = 'Waiting: visit ' + first_fix_no[waiting].astype(int).astype(str) + ' needs fixing'
    new_problems = []
    for uid in uids[excluded.values]:
        code = int(v.at[uid, 'discharge_disposition_id'])
        word = 'patient died' if 'Died' in EXCLUDED_DISCHARGE[code] and 'hospice' not in EXCLUDED_DISCHARGE[code] \
            else 'discharged to hospice'
        notes[uid] = f'Not scored: {word}'
        row = v.at[uid, 'file_row']
        new_problems.append(Problem(None if pd.isna(row) else int(row), mrn[uid], COLUMNS['discharge_disposition_id'].header,
                                    EXCLUDED_DISCHARGE[code],
                                    _prefix(row, mrn[uid], visit_no[uid]) + f'Discharged: {EXCLUDED_DISCHARGE[code]}. '
                                    + TODO['death_hospice'], 'info', uid, 'death_hospice',
                                    f'Not scored: {word}', 'discharge_disposition_id'))
    same = v.duplicated(['mrn', 'admission_date'], keep=False)
    if same.any():
        # Each visit on a shared date names another visit of that day: the first one, or (for the
        # first one itself) the second one
        sub = pd.DataFrame({'mrn': mrn[same], 'date': v.loc[same, 'admission_date'], 'no': visit_no[same]})
        rank = sub.groupby(['mrn', 'date']).cumcount()
        grp = sub.groupby(['mrn', 'date'])['no']
        first = grp.transform('min')
        second = sub['no'].where(rank == 1).groupby([sub['mrn'], sub['date']]).transform('max')
        other = first.where(sub['no'] != first, second).astype(int)
        for uid, m, d, no, k in zip(sub.index, sub['mrn'], sub['date'], sub['no'], other):
            note = f'Same admission date as visit {k}'
            notes[uid] = (notes[uid] + ' · ' if notes[uid] else '') + note
            row = v.at[uid, 'file_row']
            new_problems.append(Problem(None if pd.isna(row) else int(row), m, COLUMNS['admission_date'].header,
                                        pd.Timestamp(d).strftime('%Y-%m-%d'),
                                        _prefix(row, m, no) + note + '. ' + TODO['same_date'], 'warning',
                                        uid, 'same_date', note, 'admission_date'))
    age = v['age'].astype('Float64')
    prev_max = age.groupby(mrn.values).cummax().groupby(mrn.values).shift(1)
    lower = (age < prev_max).fillna(False).astype(bool)
    for uid in uids[lower.values]:
        row = v.at[uid, 'file_row']
        short = f'Age {int(age[uid])} is lower than at an earlier visit ({int(prev_max[uid])})'
        new_problems.append(Problem(None if pd.isna(row) else int(row), mrn[uid], COLUMNS['age'].header,
                                    str(int(age[uid])), _prefix(row, mrn[uid], visit_no[uid]) + short + '. '
                                    + TODO['age_drop'], 'warning', uid, 'age_drop', short, 'age'))
    rec.problems += new_problems
    derived['note'] = notes

    # Replace these patients' rows (and drop rows of deleted visits)
    def keep(frame):
        if frame is None:
            return None
        return frame[frame.index.isin(rec.visits.index) & ~frame.index.isin(uids)]
    rec.derived = _concat(keep(rec.derived), derived)
    if rec.derived is None:
        rec.derived = derived
    rec.X = _concat(keep(rec.X), X)
    rec.history = _concat(keep(rec.history), None if hist is None else hist[HISTORY_INPUTS])
    if rec.X is None:
        rec.X = pd.DataFrame(columns=MODEL_COLUMNS)
    if rec.history is None:
        rec.history = pd.DataFrame(columns=HISTORY_INPUTS)


# ---------------------------------------------------------------------------
# Views for the page
# ---------------------------------------------------------------------------
@_locked
def summary(rec):
    d = rec.derived
    latest = _latest_scored(rec)
    levels = pd.Series([p.level for p in rec.problems], dtype=object)
    return {
        'patients': int(rec.visits['mrn'].nunique()), 'visits': int(len(rec.visits)),
        'high_latest': int((latest['band'] == 'High').sum()) if len(latest) else 0,
        'needs_fixing': int((d['status'] == 'needs_fixing').sum()),
        'waiting': int((d['status'] == 'waiting').sum()),
        'not_scored': int((d['status'] == 'not_scored').sum()),
        'rejected_rows': int((levels == 'rejected').sum()),
        'warnings': int((levels == 'warning').sum()),
    }


def _joined(rec):
    return rec.visits[['mrn', 'admission_date']].join(rec.derived)


def _latest_scored(rec):
    j = _joined(rec)
    j = j[j['status'] == 'scored'].sort_values(['mrn', 'visit_no'])
    return j.groupby('mrn', sort=False).tail(1).set_index('mrn')


@_locked
def patient_list(rec):
    """One row per patient, most recent admission first."""
    j = _joined(rec).sort_values(['mrn', 'visit_no'])
    g = j.groupby('mrn', sort=False)
    out = pd.DataFrame({'visits': g.size(), 'last_admission': g['admission_date'].max(),
                        'needs_attention': g['status'].agg(lambda s: int((s == 'needs_fixing').sum()))})
    latest = _latest_scored(rec)
    out['latest_chance'] = latest['chance'].reindex(out.index)
    out['latest_percent'] = latest['percent'].reindex(out.index)
    out['latest_band'] = latest['band'].reindex(out.index)
    scored = j[j['status'] == 'scored']
    hist = (scored['chance'] * 100).groupby(scored['mrn'], sort=False).agg(list)
    out['risk_history'] = [hist.get(m, []) for m in out.index]
    out = out.reset_index(names='mrn')
    out = out.sort_values(['last_admission', 'mrn'], ascending=[False, True], kind='mergesort')
    return out[['mrn', 'visits', 'last_admission', 'latest_chance', 'latest_percent', 'latest_band',
                'risk_history', 'needs_attention']].reset_index(drop=True)


@_locked
def patient_visits(rec, mrn):
    """This patient's visits, oldest first (index visit_uid)."""
    v = rec.visits[rec.visits['mrn'] == mrn]
    out = v[['admission_date', 'time_in_hospital', 'diag_1', 'discharge_disposition_id']].join(rec.derived)
    out['primary_group'] = _none_for_blank(out['primary_group'])
    out = out.sort_values('visit_no')
    return out[['visit_no', 'admission_date', 'time_in_hospital', 'diag_1', 'primary_group',
                'discharge_disposition_id', 'n_earlier', 'status', 'note', 'chance', 'percent', 'band']]


def _py(v):
    """pandas/numpy value -> plain Python (NA -> None)."""
    if v is None or (not isinstance(v, (str, list, dict)) and pd.isna(v)):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, pd.Timestamp):
        return v.date()
    return v


@_locked
def visit_values(rec, uid):
    """The visit as typed values (VISIT_FIELDS + mrn, admission_date (date), source_visit_id)."""
    row = rec.visits.loc[uid]
    out = {f: _py(row[f]) for f in ['mrn', 'admission_date', 'source_visit_id'] + VISIT_FIELDS}
    for f in ('diag_1', 'diag_2', 'diag_3', 'source_visit_id'):
        out[f] = out[f] or ''
    return out


@_locked
def visit_form_values(rec, uid):
    """EMPTY_FORM-shaped values exactly as the Quick check form would hold them for this visit, with the
    earlier-admission answers worked out from the earlier visits in the file; plus mrn, admission_date,
    visit_no, n_visits. Other medications that weren't prescribed are None (the form's blank)."""
    values = visit_values(rec, uid)
    form = {f: values[f] for f in VISIT_FIELDS}
    for m in OTHER_MEDS:
        if form[m] == 'No':
            form[m] = None
    hist = {f: ('' if f.startswith('last_diag') else None) for f in HISTORY_FIELDS}
    d = rec.derived.loc[uid]
    if uid in rec.history.index:
        h = rec.history.loc[uid]
        n = int(h['n_prior_enc'])
        if n > 0:
            text = lambda x: '' if pd.isna(x) else str(x)
            hist.update({
                'n_prior_enc': n, 'prior_los_sum': int(h['prior_los_sum']), 'prior_emerg_adm': int(h['prior_emerg_adm']),
                'd1_seen_earlier': 'Yes' if h['d1_seen_earlier'] == 1 else 'No',
                'last_time_in_hospital': int(h['last_time_in_hospital']),
                'last_num_medications': int(h['last_num_medications']),
                'last_number_inpatient': int(h['last_number_inpatient']),
                'last_discharge_disposition_id': int(h['last_discharge_disposition_id']),
                'last_on_insulin': 'Yes' if h['last_on_insulin'] == 1 else 'No',
                'last_diag_1': text(h['last_diag_1']), 'last_diag_2': text(h['last_diag_2']),
                'last_diag_3': text(h['last_diag_3'])})
    else:
        n = int(d['n_earlier'])
    form['prior_admissions'] = 'Yes' if n > 0 else 'No'
    form.update(hist)
    out = {f: form[f] for f in EMPTY_FORM}
    out.update(mrn=values['mrn'], admission_date=values['admission_date'], visit_no=int(d['visit_no']),
               n_visits=int((rec.visits['mrn'] == values['mrn']).sum()))
    return out


@_locked
def visit_features(rec, uid):
    """The 60 model inputs of a scored visit (1 row). KeyError if the visit isn't scored."""
    if uid not in rec.X.index:
        raise KeyError(uid)
    return rec.X.loc[[uid]]


@_locked
def visit_problems(rec, uid):
    return [p for p in rec.problems if p.visit_uid == uid]


@_locked
def patient_version(rec, mrn):
    return rec.versions.get(mrn, 0)


@_locked
def new_visit_context(rec, mrn):
    """What the New visit form needs to know about this patient's visits in the file."""
    pv = patient_visits(rec, mrn)
    out = {'n_earlier': int((pv['status'] != 'not_scored').sum()), 'last_date': None, 'last_percent': '',
           'last_band': None, 'blocking': [], 'blocking_visit': None,
           'carry': {'gender': None, 'race': None, 'payer_code': None}}
    if not len(pv):
        return out
    last = pv.iloc[-1]
    out['last_date'] = last['admission_date'].date()
    if last['status'] == 'scored':
        out['last_percent'], out['last_band'] = last['percent'], last['band']
    fixing = pv[pv['status'] == 'needs_fixing']
    if len(fixing):
        out['blocking_visit'] = int(fixing['visit_no'].iloc[0])
        uids = set(fixing.index)
        out['blocking'] = [p for p in rec.problems if p.visit_uid in uids and p.level == 'needs_fixing']
    row = rec.visits.loc[pv.index[-1]]
    out['carry'] = {f: _py(row[f]) for f in ('gender', 'race', 'payer_code')}
    return out


# ---------------------------------------------------------------------------
# Adding, editing and deleting visits
# ---------------------------------------------------------------------------
def _values_frame(values):
    """A form's values -> a one-row frame of cells, as if read from the file."""
    row = {}
    for c in TEMPLATE_COLUMNS:
        v = values.get(c.key)
        if isinstance(v, (dt.date, pd.Timestamp)):
            v = pd.Timestamp(v).strftime('%Y-%m-%d')
        row[c.key] = v
    return pd.DataFrame([row], dtype=object)


def validate_visit(values, rec, uid, specialties, payers):
    if rec is None:
        return _validate_visit(values, rec, uid, specialties, payers)
    with _lock_of(rec):
        return _validate_visit(values, rec, uid, specialties, payers)


def _validate_visit(values, rec, uid, specialties, payers):
    """The upload checks for one form submission (uid = visit being edited, None for a new visit),
    plus the patient-level warnings: same admission date as another visit, earlier than the latest
    visit, age lower than at an earlier visit, death/hospice."""
    frame = _values_frame(values)
    today = pd.Timestamp.today().normalize()
    typed, found = _parse(frame, specialties, payers, 'form', today)
    problems = _problem_objects(found, typed, 'form')
    mrn = typed.at[0, 'mrn']
    date = typed.at[0, 'admission_date']
    if not mrn:
        problems.insert(0, Problem(None, None, COLUMNS['mrn'].header, None, "Record number is blank. It's required: fill it in.",
                                   'needs_fixing', uid, 'blank', 'Record number is blank', 'mrn'))
    if pd.isna(date):
        raw = frame.at[0, 'admission_date']
        what = 'is blank' if raw is None else f'"{raw}" could not be read'
        problems.insert(0, Problem(None, mrn, COLUMNS['admission_date'].header, None if raw is None else str(raw),
                                   f'Admission date {what}. Enter the date of admission.', 'needs_fixing', uid,
                                   'blank' if raw is None else 'bad_date', f'Admission date {what}',
                                   'admission_date'))
    code = typed.at[0, 'discharge_disposition_id']
    if not pd.isna(code) and int(code) in EXCLUDED_DISCHARGE:
        problems.append(Problem(None, mrn, COLUMNS['discharge_disposition_id'].header, EXCLUDED_DISCHARGE[int(code)],
                                f'Discharged: {EXCLUDED_DISCHARGE[int(code)]}. This visit will be kept but not '
                                'scored, and not counted as an earlier visit.', 'info', uid, 'death_hospice',
                                'Not scored: death or hospice', 'discharge_disposition_id'))
    if rec is not None and mrn and not pd.isna(date):
        dup = _duplicate_of(rec, typed, uid)
        if dup is not None:
            k = int(rec.derived.at[dup, 'visit_no'])
            problems.insert(0, Problem(None, mrn, None, None, f'This visit is already in the file (visit {k}).',
                                       'rejected', uid, 'duplicate', f'Exact copy of visit {k}'))
        others = rec.visits[(rec.visits['mrn'] == mrn) & (rec.visits.index != uid)]
        nos = rec.derived['visit_no'].reindex(others.index)
        same = others['admission_date'] == date
        if same.any():
            k = int(nos[same].min())
            problems.append(Problem(None, mrn, COLUMNS['admission_date'].header, date.strftime('%Y-%m-%d'),
                                    f'Another visit of this patient is on the same date (visit {k}). Visits on '
                                    'the same day are ordered by Visit ID.', 'warning', uid, 'same_date',
                                    f'Same admission date as visit {k}', 'admission_date'))
        later = others['admission_date'] > date
        moved = uid is None or rec.visits.at[uid, 'admission_date'] != date
        if later.any() and moved:
            k = int(nos[later].min())
            problems.append(Problem(None, mrn, COLUMNS['admission_date'].header, date.strftime('%Y-%m-%d'),
                                    f'This visit is earlier than visit {k}; visits after it will be re-scored.',
                                    'warning', uid, 'earlier_than', f'Earlier than visit {k}', 'admission_date'))
        age = typed.at[0, 'age']
        before = others.loc[others['admission_date'] < date, 'age'].dropna()
        if not pd.isna(age) and len(before) and int(age) < int(before.max()):
            problems.append(Problem(None, mrn, COLUMNS['age'].header, str(int(age)),
                                    f'Age {int(age)} is lower than at an earlier visit ({int(before.max())}). '
                                    'Check the age.', 'warning', uid, 'age_drop',
                                    f'Age {int(age)} is lower than at an earlier visit', 'age'))
    return problems


DUPLICATE_COLUMNS = ['mrn', 'admission_date', 'source_visit_id'] + VISIT_FIELDS


def _duplicate_of(rec, typed, exclude_uid=None):
    """uid of an existing visit with exactly the same values as this typed row (the upload's
    "exact copy" rule), or None. exclude_uid = the visit being edited."""
    v = rec.visits
    same = (v['mrn'] == typed.at[0, 'mrn']).to_numpy() & (v.index != exclude_uid)
    for c in DUPLICATE_COLUMNS[1:]:
        if not same.any():
            return None
        value = typed.at[0, c]
        col = v[c]
        if value is None or (not isinstance(value, str) and pd.isna(value)):
            same &= col.isna().to_numpy()
        else:
            same &= (col == value).fillna(False).to_numpy(dtype=bool)
    return int(v.index[same][0]) if same.any() else None


@_locked
def find_duplicate(rec, values, uid=None):
    """visit_uid of an existing visit that these form values exactly copy (uid = visit being edited), or None."""
    typed, _ = _parse(_values_frame(values), rec.specialties, rec.payers, 'form', pd.Timestamp.today().normalize())
    return _duplicate_of(rec, typed, uid)


def _typed_row(values, rec):
    """Form values -> (one typed visit row, its field-level problems). ValueError without MRN or date."""
    frame = _values_frame(values)
    typed, found = _parse(frame, rec.specialties, rec.payers, 'form', pd.Timestamp.today().normalize())
    if not typed.at[0, 'mrn']:
        raise ValueError('A visit needs a record number.')
    if pd.isna(typed.at[0, 'admission_date']):
        raise ValueError('A visit needs a readable admission date.')
    return typed, _problem_objects(found, typed, 'form')


def _snapshot(rec, mrn):
    d = rec.derived[rec.derived.index.isin(rec.visits.index[rec.visits['mrn'] == mrn])]
    return {uid: (r.status, r.score if not pd.isna(r.score) else None, r.visit_no) for uid, r in d.iterrows()}


def _rescored(rec, mrn, before, touched):
    after = _snapshot(rec, mrn)
    out = [no for uid, (status, score, no) in after.items()
           if uid == touched or uid not in before or before[uid][:2] != (status, score) or before[uid][2] != no]
    return sorted(out)


def _bump(rec, *mrns):
    rec.changes += 1
    for m in mrns:
        rec.versions[m] = rec.versions.get(m, 0) + 1


@_locked
def add_visit(rec, values, scorer):
    """Add a visit (values: VISIT_FIELDS + mrn, admission_date, optional source_visit_id).
    Recomputes the patient. Returns (new visit_uid, visit numbers whose risk changed, incl. the new one).
    An exact copy of a visit already there (e.g. a double-clicked Predict) is not added: returns
    (that visit's uid, []), so a second identical submit is harmless. validate_visit() reports it."""
    typed, problems = _typed_row(values, rec)
    dup = _duplicate_of(rec, typed)
    if dup is not None:
        return dup, []
    uid = rec.next_uid
    rec.next_uid += 1
    typed['file_row'] = pd.array([pd.NA], dtype='Int64')
    typed['seq'] = rec.next_seq
    rec.next_seq += 1
    typed.index = pd.Index([uid], name='visit_uid')
    mrn = typed.at[uid, 'mrn']
    rec.problems += [_with_uid(p, uid) for p in problems]
    before = _snapshot(rec, mrn)
    rec.visits = _concat(rec.visits, typed[rec.visits.columns].astype(rec.visits.dtypes.to_dict()))
    _score(rec, [mrn], scorer)
    _bump(rec, mrn)
    return uid, _rescored(rec, mrn, before, uid)


def _with_uid(p, uid):
    return Problem(p.row, p.mrn, p.column, p.value, p.message, p.level, uid, p.kind, p.short, p.field)


@_locked
def update_visit(rec, uid, values, scorer):
    """Replace a visit's values (keeps its place in the file). Recomputes the patient (both patients if
    the record number changed). Returns the visit numbers of the (new) patient whose risk changed.
    Values that exactly copy ANOTHER visit change nothing and return []."""
    typed, problems = _typed_row({'source_visit_id': rec.visits.at[uid, 'source_visit_id'], **values}, rec)
    if _duplicate_of(rec, typed, uid) is not None:
        return []
    old_mrn = rec.visits.at[uid, 'mrn']
    mrn = typed.at[0, 'mrn']
    before = _snapshot(rec, mrn)
    cols = ['mrn', 'admission_date', 'source_visit_id'] + VISIT_FIELDS
    new = rec.visits.copy()
    for c in cols:
        new.loc[uid, c] = typed.at[0, c]
    rec.visits = new.astype(rec.visits.dtypes.to_dict())
    # The visit's field problems are replaced; the file row stays for reference
    row = rec.visits.at[uid, 'file_row']
    rec.problems = [p for p in rec.problems if p.visit_uid != uid]
    rec.problems += [_with_uid(Problem(None if pd.isna(row) else int(row), p.mrn, p.column, p.value, p.message,
                                       p.level, uid, p.kind, p.short, p.field), uid) for p in problems]
    _score(rec, list({old_mrn, mrn}), scorer)
    _bump(rec, *{old_mrn, mrn})
    return _rescored(rec, mrn, before, uid)


@_locked
def delete_visit(rec, uid, scorer):
    """Remove a visit and recompute its patient. Returns the visit numbers whose risk changed.
    A visit that is already gone (e.g. a double-clicked Delete) changes nothing and returns []."""
    if uid not in rec.visits.index:
        return []
    mrn = rec.visits.at[uid, 'mrn']
    before = _snapshot(rec, mrn)
    rec.visits = rec.visits.drop(index=uid)
    rec.problems = [p for p in rec.problems if p.visit_uid != uid]
    _score(rec, [mrn], scorer)
    _bump(rec, mrn)
    if mrn not in set(rec.visits['mrn']):
        return []          # that was the patient's only visit: the patient is gone
    return _rescored(rec, mrn, before, None)


# ---------------------------------------------------------------------------
# Excel files (built in memory)
# ---------------------------------------------------------------------------
def _export_cells(rec):
    """Visits in file order (patient, then visit order) as template cell values."""
    j = rec.visits.join(rec.derived[['visit_no']]).sort_values(['mrn', 'visit_no'], kind='mergesort')
    cells = pd.DataFrame(index=j.index)
    for c in TEMPLATE_COLUMNS:
        s = j[c.key]
        if c.kind == 'date':
            out = s.dt.date.astype(object)
        elif c.kind in ('mrn', 'id', 'icd'):
            out = s.astype(object).where(s.astype('str') != '', None)
        elif c.kind == 'int':
            out = s.astype(object)
        elif c.kind == 'float':
            out = s.astype(object).where(s.notna(), None)
        elif c.kind == 'code':
            out = s.map(lambda x: None if pd.isna(x) else c.allowed.get(int(x), int(x))).astype(object)
        elif c.kind == 'choice':
            fn = plain_payer if c.key == 'payer_code' else plain_words
            out = s.map(lambda x: None if x is None or pd.isna(x) else fn(x)).astype(object)
        elif c.kind == 'med':
            out = s.map(MED_STATUS).astype(object)
            if not c.required:
                out = out.where(s != 'No', None)
        elif c.kind == 'change':
            out = s.map({'Ch': 'Yes', 'No': 'No'}).astype(object)
        else:
            out = s.astype(object)
        cells[c.header] = out.where(pd.notna(out), None)
    return j, cells


def _codes_table(specialties, payers):
    rows = [('Gender', g, g) for g in ('Female', 'Male')]
    rows += [('Race', r, plain_words(r)) for r in RACES if r != 'Unknown']
    rows += [('Insurance', p, plain_payer(p)) for p in payers if p != 'Unknown']
    for key in ('admission_type_id', 'admission_source_id', 'discharge_disposition_id'):
        c = COLUMNS[key]
        rows += [(c.header, code, label) for code, label in c.allowed.items()]
    rows += [('Admitting specialty', s, plain_words(s)) for s in specialties if s != 'Unknown']
    rows += [('Diabetes medicines', code, label) for code, label in MED_STATUS.items()]
    rows += [('Medication changed', v, v) for v in ('Yes', 'No')]
    return rows


HOW_TO = [
    'One row per admission on the Visits sheet. Keep the column names in row 1.',
    'Required columns are marked * in their note. Blank optional columns count as unknown, not tested or not prescribed.',
    'Coded columns take the label or the code from the Codes sheet (e.g. "Emergency" or 1).',
    'Admission date: an Excel date or YYYY-MM-DD. Visits of a patient are put in date order; '
    'two on the same day are ordered by Visit ID.',
    'Each visit\'s risk uses the patient\'s earlier visits in this file. Death and hospice visits are kept '
    'but not scored. The Risk sheet is ignored when the file is opened again.',
]


def _workbook(cells, specialties, payers, risk=None):
    from openpyxl import Workbook
    from openpyxl.comments import Comment
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = 'Visits'
    headers = [c.header for c in TEMPLATE_COLUMNS]
    ws.append(headers)
    bold = Font(bold=True)
    for i, c in enumerate(TEMPLATE_COLUMNS, start=1):
        cell = ws.cell(row=1, column=i)
        cell.font = bold
        cell.comment = Comment(('Required. ' if c.required else '') + c.help, 'Readmission app')
        ws.column_dimensions[get_column_letter(i)].width = max(12, min(len(c.header) + 2, 34))
    ws.freeze_panes = 'C2'
    n = 0 if cells is None else len(cells)
    if n:
        for values in cells.astype(object).where(cells.notna(), None).itertuples(index=False, name=None):
            ws.append(list(values))
    # Formats: dates as dates, identifiers and ICD-9 codes as text (keeps leading zeros)
    last = max(n + 1, 500)
    for i, c in enumerate(TEMPLATE_COLUMNS, start=1):
        fmt = 'yyyy-mm-dd' if c.kind == 'date' else '@' if c.kind in ('mrn', 'id', 'icd') else None
        if fmt:
            for (cell,) in ws.iter_rows(min_row=2, max_row=last, min_col=i, max_col=i):
                cell.number_format = fmt

    # Codes sheet: allowed values; drop-downs on the Visits sheet point at its label column
    codes = wb.create_sheet('Codes')
    codes.append(['Column', 'Code', 'Label'])
    for cell in codes[1]:
        cell.font = bold
    table = _codes_table(specialties, payers)
    for r in table:
        codes.append(list(r))
    codes.column_dimensions['A'].width, codes.column_dimensions['B'].width = 26, 30
    codes.column_dimensions['C'].width = 46
    blocks = {}
    for i, (col, _, _) in enumerate(table, start=2):
        lo, hi = blocks.get(col, (i, i))
        blocks[col] = (min(lo, i), max(hi, i))
    for i, c in enumerate(TEMPLATE_COLUMNS, start=1):
        block = {'gender': 'Gender', 'race': 'Race', 'payer_code': 'Insurance',
                 'medical_specialty': 'Admitting specialty', 'change': 'Medication changed'}.get(c.key)
        if c.kind == 'code':
            block = c.header
        elif c.kind == 'med':
            block = 'Diabetes medicines'
        if block and block in blocks:
            lo, hi = blocks[block]
            dv = DataValidation(type='list', formula1=f'=Codes!$C${lo}:$C${hi}', allow_blank=True,
                                showErrorMessage=False)
            letter = get_column_letter(i)
            dv.add(f'{letter}2:{letter}{last}')
            ws.add_data_validation(dv)

    if risk is not None:
        rs = wb.create_sheet('Risk')
        rs.append(['Worked out by the app. Ignored when the file is opened again.'])
        rs.append(list(risk.columns))
        for cell in rs[2]:
            cell.font = bold
        for values in risk.astype(object).where(risk.notna(), None).itertuples(index=False, name=None):
            rs.append(list(values))
    how = wb.create_sheet('How to use')
    for line in HOW_TO:
        how.append([line])
    how.column_dimensions['A'].width = 120
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def template_excel(specialties, payers):
    """Blank template (.xlsx bytes): Visits (headers only), Codes, How to use."""
    return _workbook(None, specialties, payers)


@_locked
def export_excel(rec):
    """The visits as they are now (.xlsx bytes, re-uploadable) + a read-only Risk sheet."""
    j, cells = _export_cells(rec)
    d = rec.derived.loc[j.index]
    risk = pd.DataFrame({
        'Record number': j['mrn'].values, 'Visit': d['visit_no'].values,
        'Admitted': j['admission_date'].dt.date.values,
        'Risk (%)': d['percent'].values, 'Band': d['band'].values,
        'Earlier visits used': np.where(d['status'] == 'scored', d['n_earlier'], None),
        'Status': (d['status'].map(STATUS_WORDS) + np.where(d['note'] != '', ': ' + d['note'], '')).values,
        'Scored at': d['scored_at'].dt.strftime('%Y-%m-%d %H:%M').where(d['scored_at'].notna(), None).values})
    return _workbook(cells, rec.specialties, rec.payers, risk)


def export_name(rec, now):
    """'<original name>_updated_YYYY-MM-DD_HHMM.xlsx' (an earlier '_updated_...' suffix is replaced)."""
    stem = os.path.splitext(os.path.basename(rec.source_name or 'visits'))[0]
    stem = re.sub(r'_updated_\d{4}-\d{2}-\d{2}_\d{4}$', '', stem)
    return f'{stem}_updated_{pd.Timestamp(now):%Y-%m-%d_%H%M}.xlsx'
