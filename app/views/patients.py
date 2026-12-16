"""Patient records: open an Excel file of a patient's earlier visits, fill in the new visit, click
**Predict readmission risk**. The new visit's risk uses the earlier visits in the file automatically.

Screens (all switch in place, on one page):
  open file     no file open: upload + blank template
  patient list  only when the file has several patients (search by record number)
  patient       left: tabs New visit (default) / Earlier visits (N); right: the answer
  edit visit    left: an earlier visit's form with Save changes; right: its current result

Display only: upload checks, visit order, earlier-visit history and scoring are all in records.py.
Patient data lives only in st.session_state (this browser session), never in a cache or on disk.
"""
import datetime as dt
import re
import time

import altair as alt
import pandas as pd
import streamlit as st

import records
from schema import EMPTY_FORM, VISIT_FIELDS
from ui.common import PANEL_HEIGHT, header, load_everything, section
from ui.labels import ALL_DISCHARGE, BAND_COLOURS, days, nice_date, visit_span
from ui.result import compute_result, report_button, report_content, result_panel
from ui.visit_form import (CARRY_FIELDS, RECORD_FIELDS, clean_for_form, form_panel, form_values, load_into_form,
                           missing_fields, missing_message)
from schema import DISCHARGE, EXCLUDED_DISCHARGE

NEW, EDIT = 'rec_', 'ed_'           # widget key prefixes of the New visit and Edit visit forms
NEW_TAB = ':material/add_circle: New visit'
MRN_IN_REPORT_NAME = True           # user's decision: record number in the report's file name
SUMMARY_LINES = 3                   # needs-fixing problems listed before "and N more"
REPEAT_SECONDS = 2.0                # a second Predict this soon after a visit was added is a double click
TOAST_SECONDS = 2                   # short, so the toast never sits over the header buttons for long
NOTHING_SAVED = "Nothing is saved: use **Download updated file** to keep it."

s = st.session_state
scorer, train_scores, specialties, payers, average_rate = load_everything()
calibration = scorer.calibration

if 'toast' in s:   # set by a callback or just before a rerun, shown once on this run
    st.toast(s.pop('toast'), icon=':material/check_circle:', duration=TOAST_SECONDS)


# ---------------------------------------------------------------------------
# Session helpers
# ---------------------------------------------------------------------------
def close_file():
    """Forget the open file and everything about it (patient data only ever lived in this session)."""
    for k in [k for k in s.keys() if isinstance(k, str) and k.startswith((NEW, EDIT))]:
        del s[k]
    for k in ('records', 'records_file_id', 'upload_error', 'selected_mrn', 'selected_uid', 'shown_uid',
              'editing_uid', 'result_memo', 'visit_notes', 'patient_tab', 'patient_search', 'new_form_for',
              'edit_loaded', 'edit_options', 'clear_new_visit', 'last_add_at', 'added_note'):
        s.pop(k, None)
    s['upload_n'] = s.get('upload_n', 0) + 1   # a fresh uploader, so the old file isn't read again


def visit_result(rec, mrn, uid):
    """The full result (with reasons) for one scored visit, worked out only for the visit shown and
    remembered for this session until the patient's visits change."""
    memo = s.setdefault('result_memo', {})
    key = (uid, records.patient_version(rec, mrn))
    if key not in memo:
        if len(memo) > 40:
            memo.clear()
        memo[key] = compute_result(scorer, train_scores, average_rate, records.visit_features(rec, uid))
    return memo[key]


def safe_name(text):
    return re.sub(r'[^A-Za-z0-9_-]+', '_', str(text)).strip('_') or 'patient'


def visit_report(rec, mrn, uid, result, visits):
    """Report content + file name for a patient-record visit (same result as the panel)."""
    row = visits.loc[uid]
    values = records.visit_form_values(rec, uid)
    when = rec.derived.loc[uid, 'scored_at'] if 'scored_at' in rec.derived else None
    when = pd.Timestamp.now() if when is None or pd.isna(when) else pd.Timestamp(when)
    line = (f"Record number {mrn} · Visit {int(row['visit_no'])} of {len(visits)}, admitted "
            f"{nice_date(row['admission_date'])} · risk uses {earlier_words(row['n_earlier'])} in the file")
    content = report_content(result, values, when, calibration, record_line=line)
    who = f'{safe_name(mrn)}_' if MRN_IN_REPORT_NAME else ''
    name = f"readmission_risk_report_{who}visit{int(row['visit_no'])}_{when:%Y-%m-%d_%H%M}.docx"
    return content, name


def earlier_words(n):
    n = int(n)
    return 'no earlier visits' if n == 0 else f'{n} earlier visit' + ('' if n == 1 else 's')


def short_problem(problem):
    """'Row 14 (record 004521): Length of stay is blank. It's required: ...' -> 'Length of stay is blank'."""
    if getattr(problem, 'short', ''):
        return problem.short.rstrip('.')
    text = re.sub(r'^Row \d+ \(record [^)]*\):\s*', '', problem.message)
    return text.split('. ')[0].rstrip('.')


def download_updated_file(rec):
    """Optional: the file with visits added or edited here, for next time. Built only when clicked."""
    st.download_button('Download updated file', data=lambda: records.export_excel(rec),
                       file_name=records.export_name(rec, pd.Timestamp.now()),
                       mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                       icon=':material/download:', on_click='ignore', type='secondary', key='download_file',
                       help="Nothing is saved by this page. The file includes visits added or edited here, so they're "
                            'used next time you open it.')


def open_another_button():
    if st.button('Open another file', type='secondary', icon=':material/upload_file:', key='open_another'):
        close_file()
        st.rerun()


@st.dialog('File problems', width='large')
def file_problems(problems):
    """Every row-level problem found when the file was opened, in a fixed-height table."""
    done = {'rejected': 'Not opened', 'needs_fixing': 'Opened, not scored until fixed',
            'warning': 'Opened and scored', 'info': 'Kept, not scored', 'file': 'Not opened'}
    table = pd.DataFrame({
        'Excel row': [p.row for p in problems],
        'Record number': [p.mrn or '' for p in problems],
        'Column': [p.column or '' for p in problems],
        'Value found': [p.value or '' for p in problems],
        'Problem': [short_problem(p) for p in problems],
        'What was done': [done.get(p.level, '') for p in problems]})
    st.dataframe(table, hide_index=True, width='stretch', height=min(35 * len(table) + 38, 400),
                 column_config={'Excel row': st.column_config.NumberColumn(format='%d')})
    st.caption('Fix these in the file and open it again, or open a visit and click **Edit visit**.')


def row_problems(rec):
    return [p for p in rec.problems if p.level in ('rejected', 'needs_fixing', 'warning')]


# ---------------------------------------------------------------------------
# Open a file
# ---------------------------------------------------------------------------
def open_file_screen():
    s.setdefault('upload_n', 0)
    with header('Patient records'):
        st.download_button('Download blank template', data=lambda: records.template_excel(specialties, payers),
                           file_name='readmission_visits_template.xlsx', icon=':material/download:',
                           mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                           on_click='ignore', type='secondary', key='download_template',
                           help='An empty Excel file with the expected columns, drop-down lists and a How to use sheet.')

    left, right = st.columns([1.05, 1], gap='large')
    with left:
        section('Open patient records', ':material/upload_file:')
        # .xls / .csv are accepted here only so the doctor gets a plain message on how to save the file as .xlsx
        upload = st.file_uploader('Excel file of visits (.xlsx)', type=['xlsx', 'xlsm', 'xls', 'csv'],
                                  key=f"upload_{s['upload_n']}")
        st.caption('One row per admission. Use the blank template for the column names. Nothing is saved: '
                   'download the updated file before closing if you want to keep added visits.')
        if upload is not None and s.get('records_file_id') != upload.file_id:
            read_file(upload)
        if s.get('upload_error'):
            problems = s['upload_error']
            st.error(' '.join(p.message for p in problems[:3]), icon=':material/error:')
            if st.button('Try again', type='secondary', icon=':material/refresh:'):
                close_file()
                st.rerun()
    with right:
        section('No records open', ':material/arrow_back:')
        st.write("Open an Excel file of a patient's visits. Then fill in the new visit and click "
                 '**Predict readmission risk**.')
        st.markdown("You'll see:\n"
                    '- the chance of readmission within 30 days for the new visit\n'
                    "- worked out with the patient's earlier visits in the file\n"
                    '- the risk at every earlier visit, which you can edit or delete')
        st.write('For one admission without a file, use **Quick check**.')


def read_file(upload):
    """Read + check + score the whole file once (one model call), then go straight to the patient
    if there is only one. Read once per file: reruns never read it again or wipe edits."""
    s['records_file_id'] = upload.file_id
    with st.spinner(f'Checking the visits in {upload.name}…'):
        try:
            rec = records.read_upload(upload.getvalue(), upload.name, scorer, specialties, payers)
        except records.UploadError as e:
            s['upload_error'] = e.problems
            return
    s.pop('upload_error', None)
    s['records'] = rec
    s['upload_n'] += 1   # hide this uploader: the file is open now
    patients = records.patient_list(rec)
    if len(patients) == 1:
        s['selected_mrn'] = patients['mrn'].iloc[0]
    st.rerun()


# ---------------------------------------------------------------------------
# Patient list (files with several patients)
# ---------------------------------------------------------------------------
def list_screen(rec):
    summary = records.summary(rec)
    with header('Patient records'):
        open_another_button()
        download_updated_file(rec)

    left, right = st.columns([1.05, 1], gap='large')
    with left:
        section('Patients', ':material/groups:')
        patient_table(rec)
    with right:
        section('This file', ':material/description:')
        lines = [f"{summary['patients']:,} patients, {summary['visits']:,} visits from {rec.source_name}."]
        if summary.get('high_latest'):
            lines.append(f"{summary['high_latest']:,} patient{'s are' if summary['high_latest'] != 1 else ' is'} "
                         'high risk at their latest visit.')
        if summary.get('needs_fixing'):
            lines.append(f"{summary['needs_fixing']:,} visit{'s need' if summary['needs_fixing'] != 1 else ' needs'} "
                         'fixing before it can be scored.')
        st.markdown('\n'.join(f'- {line}' for line in lines))
        st.write('Choose a patient on the left to add a new visit and see the risk.')
        problems = row_problems(rec)
        if problems:
            st.warning(f'{len(problems):,} problem{"s" if len(problems) != 1 else ""} found in the file. '
                       'Rows that could not be opened are not shown.', icon=':material/warning:')
            if st.button('Show file problems', type='secondary', icon=':material/table_rows:'):
                file_problems(problems)


@st.fragment
def patient_table(rec):
    """Search + table run on their own (st.fragment), so typing a record number is instant."""
    patients = records.patient_list(rec)
    query = st.text_input('Find by record number', placeholder='e.g. 004521', key='patient_search')
    shown = patients
    if query.strip():
        shown = patients[patients['mrn'].str.contains(query.strip(), case=False, regex=False)]
    if not len(shown):
        st.info(f'No patient has a record number containing "{query.strip()}".', icon=':material/search_off:')
        return
    shown = shown.reset_index(drop=True)
    table = pd.DataFrame({
        'Record number': shown['mrn'],
        'Visits': shown['visits'],
        'Last admission': [nice_date(d) for d in shown['last_admission']],
        'Latest risk': [f'{p} {b}' if isinstance(b, str) and b else 'Not scored'
                        for p, b in zip(shown['latest_percent'], shown['latest_band'])],
        # before the chart column, so it is on screen at 1280px wide
        'To fix': [f'{n} visit{"s" if n != 1 else ""}' if n else '' for n in shown['needs_attention']],
        'Risk over visits': shown['risk_history'],
    })
    key = f'patients_{len(shown)}_{query.strip()}'

    def choose():
        rows = s[key].selection.rows
        if rows:
            s['selected_mrn'] = shown['mrn'].iloc[rows[0]]

    st.dataframe(band_styled(table, 'Latest risk'), hide_index=True, width='stretch', height=PANEL_HEIGHT - 60,
                 key=key, on_select=choose, selection_mode='single-row',
                 column_config={'Record number': st.column_config.TextColumn(width=104),
                                'Visits': st.column_config.NumberColumn(width=52),
                                'Last admission': st.column_config.TextColumn(width=100),
                                'Latest risk': st.column_config.TextColumn(width=96),
                                'To fix': st.column_config.TextColumn(width=64,
                                                                      help='Visits that need fixing before they '
                                                                           'can be scored'),
                                'Risk over visits': st.column_config.LineChartColumn(
                     'Risk over visits', y_min=0, y_max=max(40, max((max(h) for h in shown['risk_history'] if len(h)),
                                                                    default=0)))})
    st.caption(f'{len(shown):,} of {len(patients):,} patients. Click a row to open the patient.')
    if s.get('selected_mrn'):
        st.rerun()   # whole page: open the chosen patient


def band_styled(table, column):
    """The band word in its band colour (the word is always shown, so colour is never the only signal)."""
    def colour(v):
        band = str(v).rsplit(' ', 1)[-1]
        return f'color: {BAND_COLOURS[band]}; font-weight: 600' if band in BAND_COLOURS else ''
    return table.style.map(colour, subset=[column])


# ---------------------------------------------------------------------------
# One patient
# ---------------------------------------------------------------------------
def patient_screen(rec, mrn, several):
    visits = records.patient_visits(rec, mrn)          # visit_no ascending, index visit_uid
    ctx = records.new_visit_context(rec, mrn)
    earlier_tab = f':material/history: Earlier visits ({len(visits)})'
    if str(s.get('patient_tab', '')).startswith(':material/history:'):
        s['patient_tab'] = earlier_tab                 # the count in the label changed
    if s.get('new_form_for') != mrn or s.pop('clear_new_visit', False):
        reset_new_visit(ctx, mrn)

    # Which visit the right column shows: the new visit's result (New visit tab), or the chosen
    # earlier visit (Earlier visits tab). Worked out before the header, so Download report matches.
    on_earlier = s.get('patient_tab') == earlier_tab
    uid = choose_earlier_visit(visits) if on_earlier else s.get('shown_uid')
    if uid not in visits.index:
        uid = None
    result = content = None
    if uid is not None and visits.loc[uid, 'status'] == 'scored':
        result = visit_result(rec, mrn, uid)
        content, file_name = visit_report(rec, mrn, uid, result, visits)

    shows_visit = on_earlier or result is not None
    with header('Patient records', status=status_line(rec, visits, uid) if shows_visit else None):
        if content is not None:
            report_button(content, file_name)
        if several:
            if st.button('All patients', type='secondary', icon=':material/arrow_back:', key='all_patients'):
                for k in ('selected_mrn', 'shown_uid', 'selected_uid', 'patient_tab'):
                    s.pop(k, None)
                st.rerun()
        open_another_button()
        download_updated_file(rec)

    left, right = st.columns([1.05, 1], gap='large')
    with left:
        new_tab, old_tab = st.tabs([NEW_TAB, earlier_tab], key='patient_tab', on_change='rerun')
        with new_tab:
            new_visit_form(rec, mrn, ctx)
        with old_tab:
            earlier_visits(rec, mrn, visits, uid if on_earlier else None)
    with right:
        if on_earlier:
            visit_answer(rec, mrn, visits, uid, result)
        elif uid is not None and result is not None:
            visit_answer(rec, mrn, visits, uid, result)
        else:
            ready(rec, ctx, visits)


def reset_new_visit(ctx, mrn):
    """Empty New visit form for this patient: today's date, Gender/Race/Insurance from the last visit."""
    values = {f: EMPTY_FORM[f] for f in VISIT_FIELDS}
    carry = ctx.get('carry') or {}
    values.update({f: carry.get(f) for f in CARRY_FIELDS if carry.get(f) is not None})
    values = clean_for_form({**values, 'admission_date': dt.date.today(), 'source_visit_id': ''},
                            specialties, payers)
    load_into_form(NEW, values)
    if s.get('new_form_for') != mrn:
        s.pop('added_note', None)
    s['new_form_for'] = mrn
    s.pop(NEW + 'missing', None)
    s.pop(NEW + 'problem', None)


def safe_callback(problem_key):
    """Button callbacks: an unexpected error becomes one line under the button, never a stack trace."""
    def wrap(fn):
        def run(*args):
            s['rerun_app'] = True   # the button sits in the form's fragment: redraw the whole page once
            try:
                fn(*args)
            except Exception:
                s[problem_key] = 'Something went wrong. Check the entries and click the button again.'
        return run
    return wrap


def new_visit_form(rec, mrn, ctx):
    n = ctx['n_earlier']
    blocked = bool(ctx['blocking'])
    carried = any((ctx.get('carry') or {}).get(f) is not None for f in CARRY_FIELDS)
    earlier = (f":material/event_repeat: Worked out automatically from this patient's {earlier_words(n)} in the file."
               if n else ":material/event_repeat: None: this is the patient's first visit in the file.")
    form_panel(NEW, specialties, payers, PANEL_HEIGHT - 50,
               record={'mrn': mrn, 'earlier': earlier, 'carried': carried},
               actions=lambda: new_visit_actions(rec, mrn, blocked))


def new_visit_actions(rec, mrn, blocked):
    # A callback, so the visit is added before the page is drawn and the result appears in the same run
    st.button('Predict readmission risk', type='primary', width='stretch', disabled=blocked, key='predict_visit',
              on_click=predict_new_visit, args=(rec, mrn))
    if s.get(NEW + 'missing'):
        st.error(missing_message(s[NEW + 'missing']), icon=':material/error:')
    elif s.get(NEW + 'problem'):
        st.warning(s[NEW + 'problem'], icon=':material/warning:')
    elif blocked:
        st.caption(':material/block: Fix the earlier visit shown on the right first.')
    elif s.get('added_note'):
        st.caption(s['added_note'])
    else:
        st.caption(f"Added for this session only. {NOTHING_SAVED}")


@safe_callback(NEW + 'problem')
def predict_new_visit(rec, mrn):
    """Predict (button callback): add the visit for this session; its risk uses the earlier visits."""
    missing = missing_fields(NEW)
    s.pop(NEW + 'problem', None)
    if missing:
        s[NEW + 'missing'] = missing
        return
    s.pop(NEW + 'missing', None)
    values = {**form_values(NEW, RECORD_FIELDS), 'mrn': mrn}
    # Double click: the second click sends the same values just after the first added them. It is
    # ignored quietly (records.add_visit would not add an exact copy anyway); later, it gets a warning
    if (time.monotonic() - s.get('last_add_at', -1e9) < REPEAT_SECONDS
            and records.find_duplicate(rec, values) is not None):
        return
    problems = records.validate_visit(values, rec, None, specialties, payers)
    fixing = [p for p in problems if p.level in ('needs_fixing', 'rejected', 'file')]
    dup = next((p for p in fixing if p.kind == 'duplicate'), None)
    if dup is not None:   # already in the file (e.g. a second click): show that visit, add nothing
        show_duplicate(rec, mrn, values, dup.message)
        return
    if fixing:   # one line under Predict, nothing added
        s[NEW + 'problem'] = ' '.join(short_problem(p) + '.' for p in fixing[:2])
        return
    with rec.lock:   # add + read back the visit number must agree if another click runs at the same time
        uid, rescored = records.add_visit(rec, values, scorer)
        if not rescored:   # an exact copy landed between the check and the add
            show_duplicate(rec, mrn, values, 'This visit is already in the file.')
            return
        row = records.patient_visits(rec, mrn).loc[uid]
    s['last_add_at'] = time.monotonic()
    n = int(row['visit_no'])
    # No toast: the result and the status line already confirm it; the line under Predict says what happened
    note = f'Visit {n} added for this session.'
    later = [v for v in rescored if v > n]
    if later:
        note += f' Risk updated for {visit_span(later)}.'
    s['added_note'] = f'{note} {NOTHING_SAVED}'
    warnings = [short_problem(p) for p in problems if p.level == 'warning']
    s.setdefault('visit_notes', {})[uid] = warnings
    if warnings:
        s['added_note'] = f":material/warning: {'; '.join(warnings[:2])}. {note}"
    s['shown_uid'] = s['selected_uid'] = uid
    s['clear_new_visit'] = True   # ready for another visit; this one is now an earlier visit


def show_duplicate(rec, mrn, values, message):
    """Predict on a visit that is already in the file: one line under Predict, and that visit is shown."""
    uid = records.find_duplicate(rec, values)
    s[NEW + 'problem'] = message
    if uid is not None:
        s['shown_uid'] = s['selected_uid'] = uid


def ready(rec, ctx, visits):
    """Right column before Predict: what the risk will use, and anything blocking it."""
    section('Ready', ':material/event_repeat:')
    n = ctx['n_earlier']
    st.write(f"Risk will use this patient's {earlier_words(n)} in the file." if n else
             'No earlier visits in the file: the risk will be worked out as a first admission.')
    if ctx.get('last_date') is not None:
        if ctx.get('last_band'):
            st.write(f"Latest visit in the file: {nice_date(ctx['last_date'])}, {ctx['last_percent']}, "
                     f"{ctx['last_band']} risk.")
        else:
            st.write(f"Latest visit in the file: {nice_date(ctx['last_date'])}, not scored.")
    if ctx['blocking']:
        p = ctx['blocking'][0]
        n_fix = visits.loc[p.visit_uid, 'visit_no'] if p.visit_uid in visits.index else '?'
        st.warning(f'Visit {n_fix} in the file needs fixing before its risk can be used: {short_problem(p)}.',
                   icon=':material/warning:')
        if st.button('Edit visit', type='secondary', icon=':material/edit:', key='edit_blocking'):
            s['editing_uid'] = p.visit_uid
            st.rerun()
    else:
        st.write('Fill in the new visit on the left, then click **Predict readmission risk**.')


def choose_earlier_visit(visits):
    """The earlier visit shown: the one clicked, else the latest scored visit, else the latest."""
    uid = s.get('selected_uid')
    if uid in visits.index:
        return uid
    scored = visits[visits['status'] == 'scored']
    return (scored if len(scored) else visits).index[-1] if len(visits) else None


def earlier_visits(rec, mrn, visits, uid):
    """Visit table (newest first), risk over visits, Edit / Delete."""
    if not len(visits):
        st.info('No visits for this patient.')
        return
    shown = visits.iloc[::-1]
    # Fits 1280px without sideways scrolling: % and band share one cell (band word coloured), notes are
    # one or two words (the full note is on the right when the visit is chosen), and the number of
    # earlier visits used is in the status line above the result
    table = pd.DataFrame({
        'Visit': shown['visit_no'].astype(int).values,
        'Admitted': [nice_date(d) for d in shown['admission_date']],
        'Risk': [f'{p} {b}' if isinstance(b, str) and b else '' for p, b in zip(shown['percent'], shown['band'])],
        'Note': [short_note(n) for n in shown['note']],
        'Stay': [days(v) for v in shown['time_in_hospital']],
        'Diagnosis': [diagnosis(d, g) for d, g in zip(shown['diag_1'], shown['primary_group'])],
    })
    order = list(shown.index)
    row = order.index(uid) if uid in order else 0
    key = f"visits_{mrn}_{records.patient_version(rec, mrn)}"

    def choose():
        rows = s[key].selection.rows
        if rows:
            s['selected_uid'] = order[rows[0]]
            s['patient_tab'] = f':material/history: Earlier visits ({len(visits)})'

    st.dataframe(band_styled(table, 'Risk'), hide_index=True, width='stretch', height=min(35 * len(table) + 38, 213),
                 key=key, on_select=choose, selection_mode='single-row-required',
                 selection_default={'selection': {'rows': [row]}},
                 column_config={'Visit': st.column_config.NumberColumn(width=48),
                                'Admitted': st.column_config.TextColumn(width=92),
                                'Risk': st.column_config.TextColumn(width=96),
                                'Note': st.column_config.TextColumn(width=104),
                                'Stay': st.column_config.TextColumn(width=64),
                                'Diagnosis': st.column_config.TextColumn(help='Primary diagnosis (ICD-9) and its group')})
    chart = risk_chart(visits, uid)
    if chart is not None:
        st.altair_chart(chart, width='stretch')
    with st.container(horizontal=True, horizontal_alignment='left', gap='small'):
        if st.button('Edit visit', type='secondary', icon=':material/edit:', key='edit_visit', disabled=uid is None):
            s['editing_uid'] = uid
            st.rerun()
        if st.button('Delete visit', type='secondary', icon=':material/delete:', key='delete_visit',
                     disabled=uid is None):
            confirm_delete(rec, mrn, visits, uid)


def short_note(note):
    """'Not scored: discharged to hospice' -> 'Not scored'; 'Same admission date as visit 3' -> 'Same date'."""
    if not isinstance(note, str) or not note:
        return ''
    if note.startswith('Same admission date'):
        return 'Same date'
    return note.split(':')[0]


def diagnosis(code, group):
    code = code if isinstance(code, str) else ''
    return f'{code} · {group}' if code and isinstance(group, str) and group else code


def risk_chart(visits, uid):
    """Compact risk over visits: grey line, band-coloured points, dashed Medium/High cut-offs."""
    scored = visits[visits['status'] == 'scored']
    if len(scored) < 2:
        return None
    data = pd.DataFrame({'Visit': scored['visit_no'].astype(int), 'Risk': scored['chance'] * 100,
                         'Band': scored['band'], 'Admitted': [nice_date(d) for d in scored['admission_date']],
                         'Shown': [u == uid for u in scored.index], 'Percent': scored['percent']})
    bands = calibration['risk_bands']
    top = max(25.0, float(data['Risk'].max()) + 5)
    x = alt.X('Visit:Q', title=None, axis=alt.Axis(tickMinStep=1, format='d', labelExpr="'Visit ' + datum.label"),
              scale=alt.Scale(domain=[data['Visit'].min() - 0.3, data['Visit'].max() + 0.3]))
    y = alt.Y('Risk:Q', title=None, scale=alt.Scale(domain=[0, top]),
              axis=alt.Axis(tickCount=3, format='.0f', labelExpr="datum.label + '%'", grid=False))
    line = alt.Chart(data).mark_line(color='#9aa5b1', strokeWidth=2).encode(x=x, y=y)
    points = alt.Chart(data).mark_point(filled=True, opacity=1).encode(
        x=x, y=y, size=alt.condition('datum.Shown', alt.value(170), alt.value(60)),
        color=alt.Color('Band:N', legend=None, scale=alt.Scale(domain=list(BAND_COLOURS),
                                                               range=list(BAND_COLOURS.values()))),
        tooltip=[alt.Tooltip('Visit:Q'), alt.Tooltip('Admitted:N'), alt.Tooltip('Percent:N', title='Risk'),
                 alt.Tooltip('Band:N')])
    cuts = pd.DataFrame({'Risk': [bands['medium_from'] * 100, bands['high_from'] * 100], 'Label': ['Medium', 'High'],
                         'Visit': [data['Visit'].max() + 0.3] * 2})
    rules = alt.Chart(cuts).mark_rule(color='#9aa5b1', strokeDash=[4, 4], tooltip=False).encode(y='Risk:Q')
    # Cut-off names at the right end of the dashed lines (grey, small), so the lines explain themselves
    names = alt.Chart(cuts).mark_text(align='right', dy=-6, fontSize=10, color='#52606d', tooltip=False).encode(
        x=x, y='Risk:Q', text='Label:N')
    return (rules + names + line + points).properties(height=110)


def visit_notes(rec, uid):
    """Short warnings about one visit (from the file or from the form): same date, age lower, ..."""
    notes = [short_problem(p) for p in records.visit_problems(rec, uid) if p.level == 'warning']
    notes += [n for n in s.get('visit_notes', {}).get(uid, []) if n not in notes]
    return notes


def status_line(rec, visits, uid):
    """(text, help) of the visit shown on the right; drawn in the header (see ui.common.header), so it
    adds no height. Warnings about the visit are folded in as a count, with the details in the tooltip,
    so the result never gets taller (and the page never scrolls) however many there are."""
    if uid is None:
        return None
    row = visits.loc[uid]
    used = (f"uses {earlier_words(row['n_earlier'])}" if row['status'] == 'scored'
            else 'not scored' if row['status'] == 'not_scored' else 'not scored yet')
    text = (f":material/event: Visit {int(row['visit_no'])} of {len(visits)} · admitted "
            f"{nice_date(row['admission_date'])} · {used}")
    help_text = "The risk uses this patient's earlier visits in the file."
    notes = visit_notes(rec, uid)
    if notes:
        text += f" · :orange[:material/warning: {len(notes)} to check]"
        help_text = 'Check: ' + '; '.join(notes) + '. ' + help_text
    return text, help_text


def visit_answer(rec, mrn, visits, uid, result, editing=False):
    """Right column for one visit: status line, then its result, or why it has none."""
    if uid is None:
        section('No visit chosen', ':material/arrow_back:')
        st.write('Click a visit in the table to see its risk.')
        return
    row = visits.loc[uid]
    status = row['status']
    if status == 'scored' and result is not None:
        result_panel(result, calibration, key=f'factors_{uid}')
    elif status == 'not_scored':
        reason = ALL_DISCHARGE.get(int(row['discharge_disposition_id']), 'death or hospice').lower() \
            if not pd.isna(row['discharge_disposition_id']) else 'death or hospice'
        st.info(f"Not scored: discharged to {reason}. The model wasn't trained on these stays, and they "
                "aren't counted as earlier visits.", icon=':material/info:')
    elif status == 'needs_fixing':
        problems = [p for p in records.visit_problems(rec, uid) if p.level == 'needs_fixing']
        lines = [f'- {short_problem(p)}' for p in problems[:SUMMARY_LINES]]
        more = len(problems) - SUMMARY_LINES
        st.warning('This visit needs fixing before it can be scored:\n' + '\n'.join(lines)
                   + (f'\n- and {more} more' if more > 0 else ''), icon=':material/warning:')
        if not editing and st.button('Edit visit', type='secondary', icon=':material/edit:', key='edit_fix'):
            s['editing_uid'] = uid
            st.rerun()
    else:   # waiting for an earlier visit that needs fixing
        fix = visits[(visits['status'] == 'needs_fixing') & (visits['visit_no'] < row['visit_no'])]
        first = f"visit {int(fix['visit_no'].iloc[0])}" if len(fix) else 'an earlier visit'
        st.info(f"Not scored yet: {first} needs fixing first, because this visit's risk uses it.",
                icon=':material/hourglass_empty:')


def confirm_delete(rec, mrn, visits, uid):
    row = visits.loc[uid]
    n = int(row['visit_no'])

    @st.dialog(f'Delete visit {n}?')
    def ask():
        diag = f" · primary diagnosis {row['diag_1']}" if row['diag_1'] else ''
        st.write(f"Admitted {nice_date(row['admission_date'])} · {days(row['time_in_hospital'])}{diag}. "
                 "Later visits will be re-scored without it. This can't be undone, except by opening "
                 'the original file again.')
        with st.container(horizontal=True, horizontal_alignment='right'):
            if st.button('Cancel', type='secondary', key='delete_cancel'):
                st.rerun()
            if st.button('Delete visit', type='primary', icon=':material/delete:', key='delete_confirm'):
                rescored = records.delete_visit(rec, uid, scorer)
                left = records.patient_visits(rec, mrn) if mrn in set(records.patient_list(rec)['mrn']) else None
                msg = f'Visit {n} deleted.'
                if rescored:
                    msg += f' Risk updated for {visit_span(rescored)}.'
                for k in ('selected_uid', 'shown_uid'):
                    if s.get(k) == uid:
                        s.pop(k)
                if left is None or not len(left):
                    s.pop('selected_mrn', None)
                    s.pop('patient_tab', None)
                    msg = f"Visit {n} deleted. Patient {mrn} has no visits left in this session."
                s['toast'] = msg
                st.rerun()
    ask()


# ---------------------------------------------------------------------------
# Edit an earlier visit
# ---------------------------------------------------------------------------
def edit_screen(rec, mrn, uid):
    visits = records.patient_visits(rec, mrn)
    row = visits.loc[uid]
    n = int(row['visit_no'])
    version = records.patient_version(rec, mrn)
    stored = records.visit_values(rec, uid)
    if s.get('edit_loaded') != (uid, version):
        # Death/hospice visits keep their destination as an option, so editing doesn't change it by accident
        dis = stored.get('discharge_disposition_id')
        options = {**DISCHARGE, **({int(dis): EXCLUDED_DISCHARGE[int(dis)]} if dis is not None and not pd.isna(dis)
                                     and int(dis) in EXCLUDED_DISCHARGE else {})}
        s['edit_options'] = options
        load_into_form(EDIT, clean_for_form(stored, specialties, payers, options))
        s['edit_loaded'] = (uid, version)
        s.pop(EDIT + 'missing', None)
        s.pop(EDIT + 'problem', None)

    result = visit_result(rec, mrn, uid) if row['status'] == 'scored' else None
    with header('Patient records', status=status_line(rec, visits, uid)):
        if st.button('Cancel', type='secondary', icon=':material/close:', key='edit_cancel',
                     help='Close this visit without saving changes.'):
            finish_edit(uid)
            st.rerun()

    left, right = st.columns([1.05, 1], gap='large')
    with left:
        section(f"Edit visit {n} (admitted {nice_date(row['admission_date'])})", ':material/edit:')
        earlier = (f':material/event_repeat: Worked out automatically from the {earlier_words(row["n_earlier"])} '
                   'before this one in the file.' if row['n_earlier'] else
                   ":material/event_repeat: None: this is the patient's first visit in the file.")
        fix = [short_problem(p) for p in records.visit_problems(rec, uid) if p.level == 'needs_fixing']
        if fix:   # which field(s) to fix, before the form (the panel is shorter by the same amount)
            st.warning('To fix: ' + '; '.join(fix[:SUMMARY_LINES]) + (f' and {len(fix) - SUMMARY_LINES} more'
                       if len(fix) > SUMMARY_LINES else '') + '.', icon=':material/warning:')
        form_panel(EDIT, specialties, payers, PANEL_HEIGHT - (130 if fix else 50),
                   record={'mrn': mrn, 'earlier': earlier, 'carried': False, 'button': 'Save changes',
                           'discharge': s.get('edit_options', DISCHARGE)},
                   actions=lambda: edit_actions(rec, mrn, uid))
    with right:
        visit_answer(rec, mrn, visits, uid, result, editing=True)


def edit_actions(rec, mrn, uid):
    st.button('Save changes', type='primary', width='stretch', key='save_visit', on_click=save_edit,
              args=(rec, mrn, uid))
    if s.get(EDIT + 'missing'):
        st.error(missing_message(s[EDIT + 'missing']), icon=':material/error:')
    elif s.get(EDIT + 'problem'):
        st.warning(s[EDIT + 'problem'], icon=':material/warning:')
    else:
        st.caption('Saving re-works out the risk of this visit and every later visit.')


def finish_edit(uid):
    s.pop('editing_uid', None)
    s.pop('edit_loaded', None)
    s['selected_uid'] = uid
    s['patient_tab'] = ':material/history: Earlier visits'   # label count is fixed on the next run


@safe_callback(EDIT + 'problem')
def save_edit(rec, mrn, uid):
    """Save changes (form callback): re-score this visit and every later one."""
    missing = missing_fields(EDIT)
    s.pop(EDIT + 'problem', None)
    if missing:
        s[EDIT + 'missing'] = missing
        return
    s.pop(EDIT + 'missing', None)
    values = {**form_values(EDIT, RECORD_FIELDS), 'mrn': mrn}
    problems = records.validate_visit(values, rec, uid, specialties, payers)
    fixing = [p for p in problems if p.level in ('needs_fixing', 'rejected', 'file')]
    if fixing:
        s[EDIT + 'problem'] = ' '.join(short_problem(p) + '.' for p in fixing[:2])
        return
    rescored = records.update_visit(rec, uid, values, scorer)
    new_no = int(records.patient_visits(rec, mrn).loc[uid, 'visit_no'])
    msg = f'Visit {new_no} saved.'
    if rescored:
        msg += f' Risk updated for {visit_span(rescored)}.'
    s['toast'] = msg
    s.setdefault('visit_notes', {})[uid] = [short_problem(p) for p in problems if p.level == 'warning']
    finish_edit(uid)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def try_again():
    """Back to a clean patient screen after an unexpected error (the file stays open)."""
    for key in ('shown_uid', 'selected_uid', 'editing_uid', 'result_memo', 'patient_tab', 'clear_new_visit',
                NEW + 'problem', NEW + 'missing', EDIT + 'problem', 'edit_loaded'):
        s.pop(key, None)


def show_page():
    rec = s.get('records')
    if rec is None:
        open_file_screen()
        return
    mrns = list(records.patient_list(rec)['mrn'])
    if not mrns:
        close_file()
        st.rerun()
    if s.get('selected_mrn') not in mrns:
        s.pop('selected_mrn', None)
        if len(mrns) == 1:
            s['selected_mrn'] = mrns[0]
    mrn = s.get('selected_mrn')
    editing = s.get('editing_uid')
    if mrn is None:
        list_screen(rec)
    elif editing is not None and editing in records.patient_visits(rec, mrn).index:
        edit_screen(rec, mrn, editing)
    else:
        s.pop('editing_uid', None)
        patient_screen(rec, mrn, several=len(mrns) > 1)


try:
    show_page()
except Exception:   # never a stack trace for the doctor (st.rerun / st.stop are not Exceptions, so they pass)
    st.error("Something went wrong showing this page. Your file and the visits added are still open: "
             "click **Try again**. If it keeps happening, download the updated file and open it again.",
             icon=':material/error:')
    st.button('Try again', type='primary', icon=':material/refresh:', on_click=try_again, key='try_again')
