"""Quick check: one admission typed in, no file. Nothing is saved or added to patient records."""
import pandas as pd
import streamlit as st

from features import build_features
from schema import EMPTY_FORM
from ui.common import PANEL_HEIGHT, header, load_everything, section
from ui.result import compute_result, report_button, report_content, result_panel
from ui.visit_form import form_panel, form_to_raw, form_values, has_entries, load_into_form, missing_fields, missing_message

P = 'in_'
s = st.session_state
for field, value in EMPTY_FORM.items():
    s.setdefault(P + field, value)

scorer, train_scores, specialties, payers, average_rate = load_everything()
calibration = scorer.calibration


def form_has_entries():
    """True if anything was entered or predicted, i.e. there is something a reset would lose."""
    return 'prediction' in s or has_entries(P)


@st.dialog('Reset the form?')
def confirm_reset():
    """Ask before clearing: a reset can't be undone. Esc or the close button cancels."""
    st.write('This clears every detail entered and the result. It can\'t be undone.')
    with st.container(horizontal=True, horizontal_alignment='right'):
        if st.button('Cancel', type='secondary', key='reset_cancel'):
            st.rerun()
        if st.button('Reset form', type='primary', icon=':material/restart_alt:', key='reset_confirm'):
            # Widgets can only be cleared before they are drawn, so flag it and let the next run
            # (top of the page, before the form) do the reset
            s['confirm_reset'] = True
            st.rerun()


def predict_button():
    st.button('Predict readmission risk', type='primary', width='stretch', key='predict', on_click=predict)
    if s.get('missing'):   # one line (missing_message), so the page still fits the screen
        st.error(missing_message(s['missing']), icon=':material/error:')


def predict():
    s['rerun_app'] = True   # the result and header change: redraw the whole page once
    """Predict (button callback, so the result is drawn in the same run): check the required fields,
    then save a copy of the entered values; the result is always built from that copy."""
    missing = missing_fields(P)
    if missing:
        s.pop('prediction', None)   # don't show a result for other details
        s['missing'] = missing      # one line under Predict
        return
    s.pop('missing', None)
    # 'form' keeps the typed values (e.g. HbA1c 9.2%) for the report; 'raw' only has bands
    submitted_form = form_values(P, EMPTY_FORM)
    s['prediction'] = {'raw': form_to_raw(submitted_form), 'when': pd.Timestamp.now(), 'form': submitted_form}


# The saved prediction and its result are worked out before the header, so the header's
# Download report button reads the same result as the panel below
prediction = s.get('prediction')
if prediction is not None and (not {'raw', 'when', 'form'} <= prediction.keys()
                               or not EMPTY_FORM.keys() <= prediction['form'].keys()):
    s.pop('prediction')   # saved by an older version of the page: start over
    prediction = None
result = error = content = None
if prediction is not None:
    try:
        result = compute_result(scorer, train_scores, average_rate, build_features(prediction['raw']))
        content = report_content(result, prediction['form'], prediction['when'], calibration)   # fail here, not in the button
    except Exception as e:   # show a plain message instead of a stack trace
        error = e

buttons = header('Quick check', 'One admission, typed in. Nothing is saved or added to patient records.')
with buttons:
    # Download report only once there is a result; Reset form stays last
    if content is not None:
        report_button(content, f"readmission_risk_report_{prediction['when'].strftime('%Y-%m-%d_%H%M')}.docx")
    reset = st.button('Reset form', type='secondary', icon=':material/restart_alt:')

if reset and form_has_entries():
    confirm_reset()   # asks first; a confirmed reset happens on the next run (below)
if s.pop('confirm_reset', False):
    load_into_form(P, EMPTY_FORM)
    for k in ('prediction', 'missing'):
        s.pop(k, None)
    st.rerun()

left, right = st.columns([1.05, 1], gap='large')
with left:
    # Scroll panel without a frame; tint, visible scrollbar, bottom fade and the "End of form"
    # marker (see PAGE_STYLE) show that it is one section and that it scrolls
    form_panel(P, specialties, payers, PANEL_HEIGHT, actions=predict_button)

with right:
    # No fixed height here: the form is the page's only scrolling element
    with st.container():
        if prediction is not None:   # one status line: time of prediction
            st.caption(f":material/schedule: {prediction['when']:%H:%M}", help='Time of prediction.')
        if prediction is None:
            with st.container():
                section('No prediction yet', ':material/arrow_back:')
                st.write("Fill in the patient's details, then click **Predict readmission risk**.")
                st.markdown('You\'ll see:\n'
                            '- the chance of readmission within 30 days\n'
                            '- whether that is low, medium or high risk\n'
                            '- the factors raising and lowering this patient\'s risk')
        elif error is not None:
            st.error(f"Couldn't calculate the risk for these details ({error}). Check the values on the "
                     'left, or reset the form.', icon=':material/error:')
        else:
            result_panel(result, calibration)
