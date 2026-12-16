"""Fixed row-by-row / earlier-encounter feature blocks (no target, no learned stats)."""
import numpy as np, pandas as pd

DIAG = ['diag_1', 'diag_2', 'diag_3']
MED_COLS = ['metformin', 'repaglinide', 'nateglinide', 'chlorpropamide', 'glimepiride',
            'acetohexamide', 'glipizide', 'glyburide', 'tolbutamide', 'pioglitazone',
            'rosiglitazone', 'acarbose', 'miglitol', 'troglitazone', 'tolazamide', 'examide',
            'citoglipton', 'insulin', 'glyburide-metformin', 'glipizide-metformin',
            'glimepiride-pioglitazone', 'metformin-rosiglitazone', 'metformin-pioglitazone']


def icd_num(s):
    s = s.astype('string')
    return pd.to_numeric(s.where(s.str.match(r'^\d', na=False)), errors='coerce').astype('float64')


def icd3(s):
    """3-char ICD-9 category: '250.83'->'250', 'V58.67'->'V58', 'E888'->'E888' (E codes keep 4)."""
    s = s.astype('string')
    out = s.str.split('.').str[0]
    out = out.where(~s.str.startswith('E', na=False), s.str[:4])
    return out.astype(object).where(s.notna(), 'Missing')


def group_code(s):
    n = icd_num(s); c = np.floor(n)
    st = s.astype('string')
    return pd.Series(np.select(
        [s.isna(), st.str.startswith('V', na=False), st.str.startswith('E', na=False), c == 250,
         c.between(390, 459) | (c == 785), c.between(460, 519) | (c == 786),
         c.between(520, 579) | (c == 787), c.between(800, 999), c.between(710, 739),
         c.between(580, 629) | (c == 788), c.between(140, 239), c.between(1, 139),
         c.between(240, 279), c.between(280, 289), c.between(290, 319), c.between(320, 389),
         c.between(680, 709)],
        ['Missing', 'Vcode', 'Ecode', 'Diabetes', 'Circulatory', 'Respiratory', 'Digestive',
         'Injury', 'Musculoskeletal', 'Genitourinary', 'Neoplasms', 'Infectious',
         'Endocrine_other', 'Blood', 'Mental', 'Nervous', 'Skin'], default='Other'), index=s.index)


def diag_groups(raw):
    """Finer diagnosis groups for diag_2 / diag_3 (diag_1 already grouped) + count of distinct groups."""
    out = pd.DataFrame(index=raw.index)
    gs = {c: group_code(raw[c]) for c in DIAG}
    out['diag_2_group'] = gs['diag_2']; out['diag_3_group'] = gs['diag_3']
    allg = pd.concat(gs.values(), axis=1)
    out['n_distinct_diag_groups'] = allg.apply(lambda r: len(set(r) - {'Missing'}), axis=1)
    return out


def _any(raw, rule):
    m = pd.Series(False, index=raw.index)
    for c in DIAG:
        m |= rule(icd_num(raw[c]), raw[c].astype('string')).fillna(False).astype(bool)
    return m


def b(n, lo, hi):
    return (n >= lo) & (n < hi)


# Elixhauser-like + acute-condition flags (ICD-9, 3 diagnoses only)
FLAG_RULES = {
    'fx_hypertension':   lambda n, s: b(n, 401, 406),
    'fx_arrhythmia':     lambda n, s: np.floor(n) == 427,
    'fx_valvular':       lambda n, s: b(n, 394, 398) | b(n, 424, 425),
    'fx_ihd':            lambda n, s: b(n, 410, 415),
    'fx_pulm_circ':      lambda n, s: b(n, 415, 418),
    'fx_fluid_lytes':    lambda n, s: np.floor(n) == 276,
    'fx_anemia':         lambda n, s: b(n, 280, 286),
    'fx_coagulopathy':   lambda n, s: b(n, 286, 288),
    'fx_obesity':        lambda n, s: b(n, 278, 278.1),
    'fx_depression':     lambda n, s: (np.floor(n) == 311) | b(n, 296.2, 296.4) | (np.floor(n) == 300),
    'fx_psychosis':      lambda n, s: b(n, 295, 296) | b(n, 297, 299),
    'fx_substance':      lambda n, s: b(n, 291, 293) | b(n, 303, 306),
    'fx_hypothyroid':    lambda n, s: b(n, 243, 245),
    'fx_renal_failure':  lambda n, s: b(n, 584, 587),
    'fx_acute_renal':    lambda n, s: np.floor(n) == 584,
    'fx_liver':          lambda n, s: b(n, 570, 574),
    'fx_solid_tumor':    lambda n, s: b(n, 140, 196),
    'fx_mets':           lambda n, s: b(n, 196, 200),
    'fx_lymphoma':       lambda n, s: b(n, 200, 209),
    'fx_sepsis':         lambda n, s: (np.floor(n) == 38) | (np.floor(n) == 995),
    'fx_pneumonia':      lambda n, s: b(n, 480, 487),
    'fx_uti':            lambda n, s: b(n, 599, 599.1),
    'fx_skin_infect':    lambda n, s: b(n, 680, 687),
    'fx_ulcer_gangrene': lambda n, s: (np.floor(n) == 707) | b(n, 785.4, 785.5) | b(n, 440.24, 440.25),
    'fx_osteomyelitis':  lambda n, s: np.floor(n) == 730,
    'fx_complication':   lambda n, s: b(n, 996, 1000),
    'fx_hypoglycemia':   lambda n, s: b(n, 251, 251.3) | b(n, 250.8, 250.81),
    'fx_dka_hhs':        lambda n, s: b(n, 250.1, 250.4),
    'fx_vcode':          lambda n, s: s.str.startswith('V', na=False),
    'fx_ecode':          lambda n, s: s.str.startswith('E', na=False),
}


def comorbidity_flags(raw):
    out = pd.DataFrame({k: _any(raw, r).astype(int) for k, r in FLAG_RULES.items()}, index=raw.index)
    out['n_comorb_flags'] = out[[c for c in out if c not in ('fx_vcode', 'fx_ecode')]].sum(axis=1)
    return out


def diag_codes3(raw):
    """Raw 3-digit codes (high-cardinality categoricals; must be encoded in-fold)."""
    return pd.DataFrame({f'{c}_3d': icd3(raw[c]) for c in DIAG}, index=raw.index)


def history(raw, X):
    """Features from the SAME patient's EARLIER encounters only (ordered by encounter_id)."""
    d = pd.DataFrame({
        'pid': raw['patient_nbr'].values, 'eid': raw['encounter_id'].values,
        'los': raw['time_in_hospital'].values, 'nmed': raw['num_medications'].values,
        'ninp': raw['number_inpatient'].values, 'nemg': raw['number_emergency'].values,
        'nout': raw['number_outpatient'].values,
        'emerg_adm': (raw['admission_type_id'] == 1).astype(int).values,
        'd1': icd3(raw['diag_1']).values, 'charl': X['charlson'].values,
        'ndiag': raw['number_diagnoses'].values,
        'disp': raw['discharge_disposition_id'].astype(str).values,
        'ins': (raw['insulin'] != 'No').astype(int).values,
    }, index=raw.index).sort_values(['pid', 'eid'])
    gp = d.groupby('pid', sort=False)
    o = pd.DataFrame(index=d.index)
    o['n_prior_enc'] = gp.cumcount()
    prev = gp.shift(1)
    o['prev_los'] = prev['los']
    o['prior_los_sum'] = gp['los'].cumsum() - d['los']
    o['prior_emerg_adm'] = gp['emerg_adm'].cumsum() - d['emerg_adm']
    o['prev_nmed_delta'] = d['nmed'] - prev['nmed']
    o['prev_ninp_delta'] = d['ninp'] - prev['ninp']   # rise in prior-year inpatient count since last encounter
    o['prev_charlson'] = prev['charl']
    o['charlson_delta'] = d['charl'] - prev['charl']
    o['prev_disp'] = prev['disp'].astype(object).fillna('None')
    o['same_d1_as_prev'] = (d['d1'] == prev['d1']).astype(int).where(prev['d1'].notna())
    # diag_1 seen as diag_1 of ANY earlier encounter
    seen = []
    last = {}
    for pid, code in zip(d['pid'].values, d['d1'].values):
        s = last.setdefault(pid, set()); seen.append(int(code in s)); s.add(code)
    o['d1_seen_before'] = seen
    o['prev_insulin'] = prev['ins']
    o['eid_gap_prev'] = d['eid'] - prev['eid']      # encounter_id is issued in time order -> gap proxy
    return o.loc[raw.index]


def utilisation(raw, X):
    o = pd.DataFrame(index=raw.index)
    tot = X['total_prior_visits']
    o['emerg_share'] = (raw['number_emergency'] / tot).where(tot > 0, 0)
    o['inp_share'] = (raw['number_inpatient'] / tot).where(tot > 0, 0)
    o['inp_x_los'] = raw['number_inpatient'] * raw['time_in_hospital']
    o['acute_visits'] = raw['number_inpatient'] + raw['number_emergency']
    o['procs_per_day'] = raw['num_procedures'] / raw['time_in_hospital']
    o['diag_per_charlson'] = raw['number_diagnoses'] - X['charlson']
    return o


def med_patterns(raw):
    m = raw[MED_COLS]
    o = pd.DataFrame(index=raw.index)
    o['any_med_down'] = (m == 'Down').any(axis=1).astype(int)
    o['any_med_up'] = (m == 'Up').any(axis=1).astype(int)
    oral = m.drop(columns=['insulin'])
    n_oral = (oral != 'No').sum(axis=1)
    ins = raw['insulin'] != 'No'
    o['regimen'] = np.select([~ins & (n_oral == 0), ins & (n_oral == 0), ~ins & (n_oral > 0)],
                             ['none', 'insulin_only', 'oral_only'], default='insulin_plus_oral')
    o['new_or_stopped'] = ((raw['change'] == 'Ch') & (m.isin(['Up', 'Down']).sum(axis=1) == 0)).astype(int)
    o['metformin_on'] = (raw['metformin'] != 'No').astype(int)
    return o


def history_extra(raw, X):
    """More earlier-encounter features (same rules: strictly earlier encounters of the same patient)."""
    d = pd.DataFrame({
        'pid': raw['patient_nbr'].values, 'eid': raw['encounter_id'].values,
        'disp': raw['discharge_disposition_id'].values, 'adm': raw['admission_type_id'].values,
        'nlab': raw['num_lab_procedures'].values, 'ndiag': raw['number_diagnoses'].values,
        'chg': (raw['change'] == 'Ch').astype(int).values,
        'hf': X['has_heart_failure'].values, 'ckd': X['has_ckd'].values,
    }, index=raw.index).sort_values(['pid', 'eid'])
    gp = d.groupby('pid', sort=False); prev = gp.shift(1)
    o = pd.DataFrame(index=d.index)
    o['prev_to_facility'] = prev['disp'].isin([2, 3, 4, 5, 15, 22, 23, 24, 27, 28, 29, 30]).astype(int).where(prev['disp'].notna())
    o['prev_emergency_adm'] = (prev['adm'] == 1).astype(int).where(prev['adm'].notna())
    o['prev_med_change'] = prev['chg']
    o['prior_hf_ever'] = (gp['hf'].cummax() - d['hf']).clip(lower=0)  # HF on an earlier encounter but not now
    o['prior_ckd_ever'] = (gp['ckd'].cummax() - d['ckd']).clip(lower=0)
    o['ndiag_delta'] = d['ndiag'] - prev['ndiag']
    o['log_eid'] = np.log(d['eid'])   # calendar-time proxy (encounter_id increases over time)
    return o.loc[raw.index]
