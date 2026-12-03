"""EDC surrogate app.   Run:  streamlit run app.py"""
import streamlit as st

import state

st.set_page_config(page_title="EDC Surrogate", page_icon="⚗️", layout="wide")
state.init()

nav = st.navigation([
    st.Page(state.ABOUT_PAGE, title="About", icon="ℹ️", default=True),
    st.Page(state.PREDICT_PAGE, title="Predict Column Outputs", icon="📈"),
    st.Page(state.RECOMMEND_PAGE, title="Recommend & Verify Inputs", icon="🎯"),
])

with st.sidebar:
    st.caption("Surrogate models trained on 14,000 Aspen EDC simulations. "
               "Predictions are trusted only inside the training ranges.")

nav.run()
