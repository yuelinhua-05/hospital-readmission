"""Shared page set-up: the only style block, the only script, headings, the model loader and the header.

Caching rule (app/CLAUDE.md §5.7): only the model and reference data from processed_data/ are cached
(st.cache_resource / st.cache_data). Patient data never goes through a cache: it lives only in
st.session_state, i.e. in this browser session.
"""
import os

import numpy as np
import pandas as pd
import streamlit as st

import model as model_lib

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(PROJECT, 'processed_data')

DISCLAIMER_SHORT = ':material/science: **Research prototype: not validated for clinical use.**'
TRAINED_ON = 'Diabetic inpatients, 130 US hospitals, 1999–2008.'
DISCLAIMER = f'{DISCLAIMER_SHORT} {TRAINED_ON}'

# Height of the scrolling form panel. Lowered from 470 when the top navigation bar was added,
# so the page still fits a 1280x800 screen without scrolling.
PANEL_HEIGHT = 420

# The ONLY custom styles in the app (see app/CLAUDE.md), kept in this one block:
# 1. Page padding: Streamlit adds 96px above and 160px below the page, which alone makes it
#    scroll. Trimming it lets the page fit the screen, so the form panel is the only scroller.
# 2. Form panel (key='form_panel'): no border, but a soft tinted background so it reads as one
#    section (input boxes are white via the theme), an always-visible scrollbar (macOS hides it otherwise)
#    and a fade at the bottom edge so it's clear the form continues below.
# 3. Number boxes: hide the -/+ step buttons (doctors type the value).
# 4. Tables and charts: hide the hover toolbar (download, copy, fullscreen).
# 5. Pop-ups: blur the page behind them.
# 6. Earlier-admission details (Quick check): shown only while "Yes" is chosen. Inputs inside st.form
#    can't rerun the page, so the show/hide is done here, from the radio button's checked state.
PAGE_STYLE = """
<style>
[data-testid="stMainBlockContainer"] { padding-top: 1rem; padding-bottom: 0; }

.st-key-form_panel {
    background: #eef3f9;
    border-radius: 0.75rem;
    padding: 0.75rem 1rem 3rem 1rem;
    -webkit-mask-image: linear-gradient(to bottom, #000 calc(100% - 3rem), transparent);
    mask-image: linear-gradient(to bottom, #000 calc(100% - 3rem), transparent);
}
/* Always-visible scrollbar. Streamlit sets scrollbar-width/colour (transparent until hover), and
   Chrome then ignores custom scrollbars; resetting them to auto lets the custom one below draw,
   which stays visible even when macOS is set to hide scrollbars. */
.st-key-form_panel { scrollbar-width: auto !important; scrollbar-color: auto !important; }
.st-key-form_panel::-webkit-scrollbar { width: 8px; }
.st-key-form_panel::-webkit-scrollbar-thumb { background: #8fa6bf; border-radius: 4px; }
.st-key-form_panel::-webkit-scrollbar-track { background: transparent; }

/* Number boxes are typed into: hide Streamlit's -/+ step buttons */
[data-testid="stNumberInputStepUp"], [data-testid="stNumberInputStepDown"] { display: none; }

/* Tables and charts: hide Streamlit's hover toolbar (columns, download, copy, fullscreen);
   doctors only read them, and downloading patient data isn't wanted */
[data-testid="stElementToolbar"] { display: none; }

/* Blur the page behind a pop-up, so attention goes to the pop-up */
[data-testid="stDialog"] { backdrop-filter: blur(6px); -webkit-backdrop-filter: blur(6px); }

/* Earlier-admission details: hidden until "Yes" (the 2nd option, value 1) is chosen. The wrapper
   around each group is hidden too, so no empty gap is left under the question. */
.st-key-form_panel:not(:has(.st-key-in_prior_admissions input[type="radio"][value="1"]:checked))
    :is(div:has(> .st-key-history_all), div:has(> .st-key-history_prev)) { display: none; }
</style>
"""

# The ONLY script in the app (see app/CLAUDE.md): number boxes accept digits only, plus one decimal
# point where the field takes decimals (HbA1c), so a value can never be negative or in "e" notation.
# Browsers otherwise let "e", "+" and "-" into number boxes. Blocks typed keys, pastes, drops and
# the down arrow below the box's minimum (0, or 1 where 0 is impossible); text boxes are not affected.
# There is no upper limit on any number box.
DIGITS_ONLY = """
<script>
if (!window.__digitsOnlyGuard) {
  window.__digitsOnlyGuard = true;
  const isNumberBox = (el) => el && el.matches && el.matches('input[data-testid="stNumberInputField"]');
  const allowsDecimal = (el) => (el.getAttribute('step') || '1').includes('.');
  const isValid = (el, text) => (allowsDecimal(el) ? /^\\d*\\.?\\d*$/ : /^\\d*$/).test(text);
  document.addEventListener('keydown', (e) => {
    if (!isNumberBox(e.target)) return;
    // Down arrow: never step below the minimum (never negative)
    if (e.key === 'ArrowDown') {
      const value = parseFloat(e.target.value), step = parseFloat(e.target.getAttribute('step') || '1');
      const min = Math.max(0, parseFloat(e.target.getAttribute('min') || '0'));
      if (isNaN(value) || value - step < min) e.preventDefault();
      return;
    }
    if (e.ctrlKey || e.metaKey || e.altKey || e.key.length !== 1) return;
    if (/\\d/.test(e.key)) return;
    if (e.key === '.' && allowsDecimal(e.target) && !e.target.dataset.hasDot) return;
    e.preventDefault();
  }, true);
  // Only one decimal point: remember whether the box already has one (the browser hides partial text)
  document.addEventListener('input', (e) => {
    if (isNumberBox(e.target)) e.target.dataset.hasDot = e.target.value.includes('.') ? '1' : '';
  }, true);
  document.addEventListener('paste', (e) => {
    if (!isNumberBox(e.target)) return;
    const text = (e.clipboardData || window.clipboardData).getData('text').trim();
    if (!isValid(e.target, text)) e.preventDefault();
  }, true);
  document.addEventListener('drop', (e) => { if (isNumberBox(e.target)) e.preventDefault(); }, true);
}
</script>
"""


def section(title, icon):
    """Section heading: small blue icon + title. Used instead of cards (no boxes inside boxes)
    and instead of dividers (st.divider adds ~90px of space, which makes the page scroll)."""
    st.markdown(f'##### :blue[{icon}] {title}', anchors=False)   # no link icon / extra Tab stop


def req(label):
    """Label of a required field."""
    return label + ' :red[*]'   # red asterisk = required


# ---------------------------------------------------------------------------
# Model and reference data: loaded once per server (never patient data)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_scorer():
    """Model + calibration (score -> real % chance) + band cut-offs, all from notebook 02."""
    model, calibration = model_lib.load_artifacts(DATA)
    return model_lib.Scorer(model=model, calibration=calibration)


@st.cache_data
def test_band_results():
    """Actual 30-day readmission rate per band on the test set (03_evaluation.ipynb), or None."""
    path = os.path.join(DATA, 'test_band_results.csv')
    return pd.read_csv(path).set_index('band') if os.path.exists(path) else None


@st.cache_data
def training_reference():
    """Training-set scores (to place a patient among others) and category options."""
    scorer = load_scorer()
    X_train = pd.read_pickle(os.path.join(DATA, 'X_train.pkl'))
    scores = np.sort(model_lib.raw_scores(scorer.model, X_train))
    specialties = ['Unknown'] + X_train['medical_specialty'].value_counts().index.tolist()
    payers = ['Unknown'] + X_train['payer_code'].value_counts().index.tolist()
    # Average 30-day readmission rate of the training encounters ("the average diabetic inpatient")
    average_rate = float(pd.read_pickle(os.path.join(DATA, 'y_train.pkl')).mean())
    return scores, specialties, payers, average_rate


def load_everything():
    """(scorer, train_scores, specialties, payers, average_rate), or an error message + Try again."""
    try:
        with st.spinner('Loading model…'):
            scorer = load_scorer()
            return (scorer, *training_reference())
    except FileNotFoundError as e:
        st.error(f"Couldn't find the model file {os.path.basename(e.filename)}. Run notebooks 01 and 02 "
                 'so the model is saved in processed_data/, then try again.', icon=':material/error:')
        if st.button('Try again', type='primary'):
            st.cache_resource.clear()
            st.cache_data.clear()
            st.rerun()
        st.stop()


def header(title, note=None, status=None):
    """Title on the left with the page's buttons on the same row, right-aligned; the disclaimer (+ one
    short note) on one line under it. Returns the button row (a container to draw into).
    status: (text, help) of the answer shown on the right, e.g. which visit it is for. It sits on the
    disclaimer's line, above the right column, so it adds no height. Buttons get the whole rest of
    the title row, so up to four fit on one line at 1280px."""
    # Bottom-aligned: the buttons sit level with the title's baseline, clear of the top navigation bar
    head_left, head_right = st.columns([1, 2.2], vertical_alignment='bottom')
    head_left.title(title, anchor=False)
    if status is None:
        st.caption(DISCLAIMER + (f' {note}' if note else ''))
    else:   # same split as the page body below, so the status line sits right above the answer
        left, right = st.columns([1.05, 1], gap='large')
        # Half width: the disclaimer itself stays visible; where the data came from moves to its tooltip,
        # so the line never wraps at 1280px
        left.caption(DISCLAIMER_SHORT + (f' {note}' if note else ''), help=TRAINED_ON)
        right.caption(status[0], help=status[1])
    # Buttons at their natural width, side by side in one row, right-aligned (never stretched)
    return head_right.container(horizontal=True, horizontal_alignment='right', vertical_alignment='center',
                                gap='small')


FORM_PREFIXES = ('in_', 'rec_', 'ed_')


def remember_form(prefix):
    """Called at the end of every run of a form panel (also the panel's own fragment runs): a plain
    copy of the values now on screen. Widget values of a page that isn't shown are dropped by
    Streamlit (the browser doesn't send them on a page switch), so this copy is what brings them back."""
    s = st.session_state
    kept = {k: v for k, v in s.get('kept_form', {}).items() if not k.startswith(prefix)}
    kept.update({k: s[k] for k in list(s.keys()) if isinstance(k, str) and k.startswith(prefix)})
    s['kept_form'] = kept


def keep_widget_state(page):
    """Typed form values survive switching between Quick check and Patient records, submitted or not.
    On every run the values are written back to themselves (so Streamlit keeps them); after a page
    switch, values Streamlit dropped are put back from the copy made by remember_form(). A Reset or a
    cleared form updates that copy on the same run, so nothing cleared ever comes back."""
    s = st.session_state
    if s.get('shown_page', page) != page:
        for key, value in s.get('kept_form', {}).items():
            if key not in s or s[key] is None:
                s[key] = value
    s['shown_page'] = page
    for key in list(s.keys()):
        if isinstance(key, str) and key.startswith(FORM_PREFIXES):
            s[key] = s[key]
