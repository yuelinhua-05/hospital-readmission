"""Best feature set found by the feature-engineering agent.

build_features(raw_df_train_rows, X_existing) -> X_new
    raw_df_train_rows : raw diabetic_data.csv rows ALIGNED to X_existing (same index, same order),
                        WITHOUT `readmitted`. Must contain encounter_id, patient_nbr, time_in_hospital,
                        num_medications, number_inpatient, admission_type_id, discharge_disposition_id,
                        diag_1, insulin. NOTE: harness.raw_train() is misaligned; use
                        agent_features/common.raw_aligned() (drops expired/hospice rows, then reset_index,
                        exactly as notebook 01 does).
    X_existing        : the 48 current engineered features (needs `charlson`).

All new features are FIXED rules computed per patient from that patient's STRICTLY EARLIER
encounters (ordered by encounter_id). No target, no other encounters' outcomes, no learned
statistics -> safe to compute before the split. Every encounter of a patient must be passed
together (the grouped split guarantees this for train and test separately).

No in-fold transformer is needed for the winning set: XGBoost native categoricals handle `prev_disp`
(fit categories on the training fold, as the project pipeline already does). In-fold target encoders
that were tested (and did not help) live in agent_features/infold.py.

Set include_eid_gap=True to add `eid_gap_prev` (encounter_id gap to previous encounter, a time-since-last-
visit proxy). It adds ~+0.003 AUC / +0.008 PR-AUC but is a JUDGEMENT CALL (see REPORT.md): a short gap
largely means the previous encounter was itself a <30-day readmission.
"""
import numpy as np, pandas as pd

NEW_FEATURES = ['n_prior_enc', 'prev_los', 'prior_los_sum', 'prior_emerg_adm', 'prev_nmed_delta',
                'prev_ninp_delta', 'prev_charlson', 'charlson_delta', 'prev_disp', 'same_d1_as_prev',
                'd1_seen_before', 'prev_insulin']


def _icd3(s):
    s = s.astype('string')
    out = s.str.split('.').str[0]
    out = out.where(~s.str.startswith('E', na=False), s.str[:4])
    return out.astype(object).where(s.notna(), 'Missing')


def build_features(raw_df_train_rows, X_existing, include_eid_gap=False):
    raw = raw_df_train_rows
    assert 'readmitted' not in raw.columns, 'drop the target source first'
    assert raw.index.equals(X_existing.index)
    d = pd.DataFrame({
        'pid': raw['patient_nbr'].values, 'eid': raw['encounter_id'].values,
        'los': raw['time_in_hospital'].values, 'nmed': raw['num_medications'].values,
        'ninp': raw['number_inpatient'].values,
        'emerg_adm': (raw['admission_type_id'] == 1).astype(int).values,
        'd1': _icd3(raw['diag_1']).values, 'charl': X_existing['charlson'].values,
        'disp': raw['discharge_disposition_id'].astype(str).values,
        'ins': (raw['insulin'] != 'No').astype(int).values,
    }, index=raw.index).sort_values(['pid', 'eid'])
    gp = d.groupby('pid', sort=False)
    prev = gp.shift(1)                                    # previous encounter of the same patient
    o = pd.DataFrame(index=d.index)
    o['n_prior_enc'] = gp.cumcount()                      # earlier encounters in the dataset
    o['prev_los'] = prev['los']
    o['prior_los_sum'] = gp['los'].cumsum() - d['los']    # total earlier inpatient days
    o['prior_emerg_adm'] = gp['emerg_adm'].cumsum() - d['emerg_adm']
    o['prev_nmed_delta'] = d['nmed'] - prev['nmed']
    o['prev_ninp_delta'] = d['ninp'] - prev['ninp']       # rise in prior-year inpatient count since last encounter
    o['prev_charlson'] = prev['charl']
    o['charlson_delta'] = d['charl'] - prev['charl']
    o['prev_disp'] = prev['disp'].astype(object).fillna('None')   # categorical
    o['same_d1_as_prev'] = (d['d1'] == prev['d1']).astype(float).where(prev['d1'].notna())
    seen, hist = [], {}
    for pid, code in zip(d['pid'].values, d['d1'].values):
        s = hist.setdefault(pid, set()); seen.append(int(code in s)); s.add(code)
    o['d1_seen_before'] = seen
    o['prev_insulin'] = prev['ins']
    if include_eid_gap:
        o['eid_gap_prev'] = d['eid'] - prev['eid']
    o = o.loc[raw.index]
    return X_existing.join(o)
