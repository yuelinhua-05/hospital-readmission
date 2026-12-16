"""
30-day readmission risk: per-patient prediction with reasons, for doctors.
Run from the project folder:  streamlit run app/app.py

This file only sets up the page (title, the one style block, the one script) and the navigation.
Two pages, in the top bar:
  Patient records (default)  views/patients.py     open an Excel file of a patient's earlier visits,
                                                    add a new visit, see its risk (earlier visits used)
  Quick check                views/quick_check.py  one admission typed in, no file

Prediction: the final XGBoost pipeline saved by 02_modelling.ipynb, turned into a real % chance with
            the calibration from 02 (Part 7), plus a Low / Medium / High band (model.py).
Reasons:    SHAP values from XGBoost itself (pred_contribs), so the reasons explain the exact model
            that made the prediction, patient by patient.
"""
import os
import sys

import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ui.common import DIGITS_ONLY, PAGE_STYLE, keep_widget_state

st.set_page_config(page_title='30-day readmission risk', page_icon=':material/local_hospital:', layout='wide')
st.html(PAGE_STYLE)
st.html(DIGITS_ONLY, unsafe_allow_javascript=True)

page = st.navigation([
    st.Page('views/patients.py', title='Patient records', icon=':material/groups:',
            default=True),
    st.Page('views/quick_check.py', title='Quick check', icon=':material/bolt:'),
], position='top')
# Typed form values survive switching between the two pages
keep_widget_state(page.url_path)
page.run()
