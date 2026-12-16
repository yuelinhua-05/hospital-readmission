"""The result: worked out once (compute_result), shown on the page (result_panel) and in the
downloadable Word report (report_content + report_button). Same for Quick check and Patient records."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from features import HISTORY_COLS
from model import as_percent, calibrate, explain, risk_band
from report import build_report
from schema import MED_STATUS, OTHER_MEDS
from ui.common import section, test_band_results
from ui.labels import (BAND_COLOURS, FIRST_VISIT_GROUP, REASON_GROUPS, describe_value, label_of, one_in,
                       top_reasons)


def group_reasons(shap, x):
    """Combine related features, then attach a label and this patient's value."""
    groups = dict(REASON_GROUPS)
    if x['n_prior_enc'] == 0:   # first admission: one "no earlier admissions" reason
        groups = {k: v for k, v in groups.items() if not set(v) & set(HISTORY_COLS)}
        groups[FIRST_VISIT_GROUP[0]] = FIRST_VISIT_GROUP[1]
    rows = []
    grouped = {f for fs in groups.values() for f in fs}
    for name, features in groups.items():
        rows.append((name, shap[features].sum()))
    for name, value in shap.items():
        if name not in grouped:
            rows.append((name, value))
    out = pd.DataFrame(rows, columns=['feature', 'effect'])
    out['reason'] = [label_of(f) for f in out['feature']]
    out['value'] = [describe_value(f, x) for f in out['feature']]
    out['text'] = out['reason'] + ': ' + out['value']
    return out


def compute_result(scorer, train_scores, average_rate, X):
    """Everything the result shows for one visit (X: its 60 model columns), worked out once. The result
    panel and the downloadable report both read from this, so they can never disagree."""
    calibration = scorer.calibration
    shap, score = explain(scorer.model, X)
    reasons = group_reasons(shap, X.iloc[0])
    chance = calibrate(score, calibration)
    band = risk_band(chance, calibration)
    percentile = np.searchsorted(train_scores, score) / len(train_scores) * 100

    # Each band's meaning as a natural frequency from the test set ("about 1 in 5 ... in testing")
    results = test_band_results()
    tested = (f"About {one_in(results.loc[band, 'actual_readmission_pct'] / 100)} {band}-risk patients "
              'were readmitted in testing.') if results is not None else ''
    meaning = {'High': f'{tested} Consider closer follow-up after discharge.',
               'Medium': tested, 'Low': tested}[band].strip()
    # The same number as a natural frequency, next to the average, in one plain sentence
    per_100 = max(int(chance * 100), 1)
    # Only this patient's figure is bold, so the eye lands on it, not on the comparison
    frequency = (f'About **{per_100} in 100** patients like this are readmitted within 30 days, compared with '
                 f'{round(average_rate * 100)} in 100 for the average diabetic inpatient. '
                 f'Higher risk than {percentile:.0f}% of past patients.')
    return {
        'X': X, 'reasons': reasons, 'chance': chance, 'band': band, 'percent': as_percent(chance),
        'meaning': meaning, 'frequency': frequency,
        'raising': reasons[reasons['effect'] > 0.01].sort_values('effect', ascending=False),
        'lowering': reasons[reasons['effect'] < -0.01].sort_values('effect'),
    }


# ---------------------------------------------------------------------------
# Result panel
# ---------------------------------------------------------------------------
def reasons_chart(top):
    """Horizontal bars: red = raises risk, blue = lowers risk. Compact (no legend; the pop-up has
    a one-line colour key) so it fits the pop-up without scrolling."""
    data = top.assign(direction=np.where(top['effect'] > 0, 'Raises risk', 'Lowers risk'))
    bars = (alt.Chart(data)
            .mark_bar(cornerRadius=3, size=16)
            .encode(
                x=alt.X('effect:Q', title=None, axis=alt.Axis(labels=False, ticks=False, grid=False)),
                y=alt.Y('text:N', sort=alt.EncodingSortField('effect', order='descending'), title=None,
                        axis=alt.Axis(labelLimit=360, labelFontSize=13)),
                color=alt.Color('direction:N', legend=None,
                                scale=alt.Scale(domain=['Raises risk', 'Lowers risk'],
                                                range=['#c0392b', '#2471a3'])),
                tooltip=[alt.Tooltip('reason:N', title='Factor'), alt.Tooltip('value:N', title='This patient'),
                         alt.Tooltip('direction:N', title='Effect')]))
    # Zero line: red bars grow right of it, blue bars left, so the direction reads at a glance
    zero = alt.Chart(data).mark_rule(color='#52606d', strokeWidth=1, tooltip=False).encode(x=alt.datum(0))
    return (bars + zero).properties(height=26 * len(data) + 10)


def band_gauge(chance, calibration):
    """Horizontal scale 0-40%+ with the three coloured bands and a marker for this patient."""
    bands = calibration['risk_bands']
    top = max(0.40, chance + 0.05)
    segments = pd.DataFrame({
        'band': ['Low', 'Medium', 'High'],
        'start': [0, bands['medium_from'], bands['high_from']],
        'end': [bands['medium_from'], bands['high_from'], top]})
    x = alt.X('start:Q', scale=alt.Scale(domain=[0, top]), title=None,
              axis=alt.Axis(format='%', values=[0, bands['medium_from'], bands['high_from'], top]))
    # Solid colours (no opacity), so the white band names keep 4.5:1 contrast.
    # No hover tooltips on any layer (tooltip=False): everything is already written on the scale
    bars = alt.Chart(segments).mark_rect(height=18, tooltip=False).encode(
        x=x, x2='end:Q',
        color=alt.Color('band:N', legend=None, scale=alt.Scale(domain=list(BAND_COLOURS),
                                                               range=list(BAND_COLOURS.values()))))
    labels = alt.Chart(segments.assign(mid=(segments['start'] + segments['end']) / 2)).mark_text(
        color='white', fontWeight=500, fontSize=12, tooltip=False).encode(x='mid:Q', text='band:N')
    # This patient: a dark triangle pointing down onto the bar, above it, so it never covers a band name
    marker = alt.Chart(pd.DataFrame({'chance': [chance]})).mark_point(
        shape='triangle-down', filled=True, size=160, color='#1f2933', opacity=1, yOffset=-16,
        tooltip=False).encode(x='chance:Q')
    return (bars + labels + marker).properties(height=50)


def ranked_factors(raising, lowering):
    """Every factor that moved the estimate, strongest first, with its strength relative to the
    strongest (+ raises, - lowers). Shared by the "All factors" pop-up and the report."""
    table = pd.concat([raising, lowering])
    table = table.reindex(table['effect'].abs().sort_values(ascending=False).index)
    return table.assign(strength=table['effect'] / table['effect'].abs().max())


@st.dialog('Compare all factors', width='large')
def factor_details(raising, lowering):
    """Pop-up with two tabs (chart / table), each sized to fit without scrolling the pop-up."""
    # Colour key on one line: coloured squares, dark labels, even double em-space gaps, grey note
    gap = '  '
    st.markdown(f':red[■] **Raises risk**{gap}:blue[■] **Lowers risk**{gap}'
                ':gray[Longer bar = bigger effect on this patient\'s estimate]')
    chart_tab, table_tab = st.tabs([':material/bar_chart: Top factors', ':material/table_rows: All factors'])

    with chart_tab:
        top = pd.concat([top_reasons(raising, 6), top_reasons(lowering, 6)])
        if len(top):
            st.altair_chart(reasons_chart(top), width='stretch')
        else:
            st.write('No single factor stands out; this patient is close to the average.')

    with table_tab:
        # Only factors that actually moved the estimate. Strength is a bar in a red "Raises risk"
        # or blue "Lowers risk" column (one colour per column), matching the chart and colour key.
        table = ranked_factors(raising, lowering)
        strength = table['strength']
        table = pd.DataFrame({
            'Factor': table['reason'],
            'This patient': table['value'],
            'Raises risk': strength.where(strength > 0),
            'Lowers risk': (-strength).where(strength < 0),
        })
        bar = dict(min_value=0, max_value=1, format=' ')
        st.dataframe(table, hide_index=True, width='stretch', height=min(35 * len(table) + 38, 360),
                     column_config={
                         'Raises risk': st.column_config.ProgressColumn('↑ Raises risk', color='#c0392b', **bar),
                         'Lowers risk': st.column_config.ProgressColumn('↓ Lowers risk', color='#2471a3', **bar)})
        if len(table) > 9:
            st.caption(f'{len(table)} factors. Scroll the table for more.')

    st.caption('Patterns in past data, not proven causes.')


def result_panel(result, calibration, key='factors'):
    band, raising, lowering = result['band'], result['raising'], result['lowering']

    # 1. The answer: band (coloured, short) -> % (biggest number) -> where it sits on the scale
    with st.container():
        # The icon goes inside the heading (not the alert's icon=) so it lines up with the large text
        icon = {'High': ':material/warning:', 'Medium': ':material/info:', 'Low': ':material/check_circle:'}[band]
        alert = {'High': st.error, 'Medium': st.warning, 'Low': st.success}[band]

        c1, c2 = st.columns([1, 1.3], vertical_alignment='center')
        # The % in the band's colour, large and bold: the only big number on the page
        colour = {'High': 'red', 'Medium': 'orange', 'Low': 'green'}[band]
        # Number first (large bold heading), label right under it, in one block so they sit together
        c1.markdown(f"# :{colour}[{result['percent']}]\n30-day readmission chance", anchors=False)
        with c2:
            alert(f"#### {icon} {band} risk\n{result['meaning']}")

        st.altair_chart(band_gauge(result['chance'], calibration), width='stretch')
        st.caption(result['frequency'])

    # 2. Why: top factors each way, as short lists the eye can scan
    with st.container():
        # Heading and the details button share one row, to keep the panel short enough to fit the screen
        h1, h2 = st.columns([1, 1], vertical_alignment='center')
        with h1:
            section('Why this result', ':material/format_list_bulleted:')
        # Natural width, right-aligned (right edge in line with the header buttons), never stretched
        with h2.container(horizontal=True, horizontal_alignment='right'):
            if st.button('Compare all factors', type='secondary', icon=':material/bar_chart:', key=key):
                factor_details(raising, lowering)
        c1, c2 = st.columns(2)
        # Heading and list in one block, so there's no gap between them
        for column, title, rows in ((c1, ':red[:material/arrow_upward: **Raising risk**]', raising),
                                    (c2, ':blue[:material/arrow_downward: **Lowering risk**]', lowering)):
            items = [f'- **{r.reason}:** {r.value}' for r in top_reasons(rows).itertuples()] or ['- Nothing stands out']
            column.markdown(title + '\n' + '\n'.join(items))

    st.caption('**How to read this:** factors show what moved this estimate, not proven causes.')


# ---------------------------------------------------------------------------
# Downloadable report (layout in report.py; content worked out here, from the same result)
# ---------------------------------------------------------------------------
def patient_details(values, x):
    """The submitted details in plain language, grouped and labelled like the form. Coded values go
    through describe_value() on the model's inputs (x), so they read exactly like the reasons;
    measured values come from the typed form values (values), which keep the exact number."""
    def number(v, unit=''):
        return 'Not recorded' if v is None or pd.isna(v) else f'{v:g}{unit}'

    def code(v):
        return (v or '').strip().upper() or 'Not recorded'

    others = [f'{label_of(m)}: {MED_STATUS[values[m]].lower()}' for m in OTHER_MEDS
              if values[m] not in (None, 'No')]
    return [
        ('Patient', [
            ('Age', number(values['age'], ' years')),
            ('Gender', values['gender']),
            ('Race', describe_value('race', x)),
            ('Insurance', describe_value('payer_code', x))]),
        ('Admission and discharge', [
            ('Admission type', describe_value('admission_type_id', x)),
            ('Admitted from', describe_value('admission_source_id', x)),
            ('Discharged to', describe_value('discharge_disposition_id', x)),
            ('Admitting specialty', describe_value('medical_specialty', x))]),
        ('This stay', [
            ('Length of stay', describe_value('time_in_hospital', x)),
            ('Medications given', number(values['num_medications'])),
            ('Lab tests', number(values['num_lab_procedures'])),
            ('Procedures', number(values['num_procedures']))]),
        ('Diagnoses (ICD-9)', [
            # The diagnosis group is what the model uses, as named in the reasons
            ('Primary', f"{code(values['diag_1'])} ({describe_value('Primary diagnosis', x)})"),
            ('Secondary', code(values['diag_2'])),
            ('Additional', code(values['diag_3'])),
            ('Total diagnoses', number(values['number_diagnoses']))]),
        ('Visits in the past year', [
            ('Inpatient admissions', number(values['number_inpatient'])),
            ('Emergency visits', number(values['number_emergency'])),
            ('Outpatient visits', number(values['number_outpatient']))]),
        ('Earlier admissions', earlier_details(values, x)),
        ('Diabetes: labs and medication', [
            ('HbA1c', 'Not tested' if values['A1Cresult'] is None else f"{values['A1Cresult']:.1f}%"),
            ('Max glucose', 'Not tested' if values['max_glu_serum'] is None else f"{values['max_glu_serum']:g} mg/dL"),
            ('Medication changed', describe_value('change', x)),
            ('Insulin', describe_value('insulin', x)),
            ('Metformin', describe_value('metformin', x)),
            ('Other diabetes medications', '; '.join(others) or 'None prescribed')]),
    ]


def earlier_details(values, x):
    """The earlier-admission details (typed in Quick check, or worked out from the patient's earlier
    visits in the file), worded like the form and the reasons."""
    if values['prior_admissions'] != 'Yes':
        return [('Earlier admissions on record', 'None (first admission)')]
    codes = ', '.join(c.strip().upper() for c in (values['last_diag_1'], values['last_diag_2'],
                                                 values['last_diag_3']) if c and c.strip())
    return [
        ('Number of earlier admissions', f"{values['n_prior_enc']:g}"),
        ('Total days, earlier admissions', describe_value('prior_los_sum', x)),
        ('Earlier emergency admissions', f"{values['prior_emerg_adm']:g}"),
        ('Same primary diagnosis as before', describe_value('Same primary diagnosis as before', x)),
        ('Previous length of stay', describe_value('prev_los', x)),
        ('Previous medications given', f"{values['last_num_medications']:g}"),
        ('Previous inpatient admissions', f"{values['last_number_inpatient']:g}"),
        ('Previously discharged to', describe_value('prev_disp', x)),
        ('Previously on insulin', values['last_on_insulin']),
        ('Previous diagnoses (ICD-9)', codes)]


def band_ranges(calibration):
    """Band -> its range of % chance, from the cut-offs in calibration.json."""
    medium, high = (f'{calibration["risk_bands"][k] * 100:g}%' for k in ('medium_from', 'high_from'))
    return {'Low': f'Below {medium}', 'Medium': f'{medium} to under {high}', 'High': f'{high} or higher'}


def report_content(result, values, when, calibration, record_line=None):
    """Everything the report shows, taken from the same result as the page (no new numbers).
    values: the visit's form-shaped values; when: time of prediction; record_line: patient-record
    line under the title (record number, visit number, admission date, earlier visits used)."""
    factors = ranked_factors(result['raising'], result['lowering'])
    results = test_band_results()
    ranges = band_ranges(calibration)
    trust = [] if results is None else [
        (f'{band} risk' + (' (this patient)' if band == result['band'] else ''), ranges[band],
         f"{int(results.loc[band, 'patients']):,}",
         f"About {one_in(results.loc[band, 'actual_readmission_pct'] / 100)} "
         f"({results.loc[band, 'actual_readmission_pct']:g}%)")
        for band in BAND_COLOURS]
    return {
        'predicted': when.strftime('%d %b %Y, %H:%M'), 'record': record_line,
        'percent': result['percent'], 'band': result['band'], 'band_colour': BAND_COLOURS[result['band']],
        'meaning': result['meaning'], 'frequency': result['frequency'],
        'raising': [(r.reason, r.value) for r in top_reasons(result['raising']).itertuples()],
        'lowering': [(r.reason, r.value) for r in top_reasons(result['lowering']).itertuples()],
        'factors': [(r.reason, r.value, r.strength > 0, abs(r.strength)) for r in factors.itertuples()],
        'details': patient_details(values, result['X'].iloc[0]),
        'trust': trust,
    }


def report_button(content, file_name, key='download_report'):
    """Secondary download button. The .docx is only built when clicked (data= a function), in memory."""
    def make_file():   # runs on click, so "report created" is the download time
        return build_report({**content, 'created': pd.Timestamp.now().strftime('%d %b %Y, %H:%M')})

    st.download_button('Download report', data=make_file, type='secondary', file_name=file_name,
                       mime='application/vnd.openxmlformats-officedocument.wordprocessingml.document',
                       icon=':material/download:', on_click='ignore', key=key,
                       help='The result, reasons and details, as a Word document to file or print.')
