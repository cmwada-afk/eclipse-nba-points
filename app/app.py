"""Group E points predictor: the site's entry point.

Run from the repo root:
    python src/train_final.py      # creates app/data/
    streamlit run app/app.py

This file only sets the shared look (app/ui.py) and the menu at the top. The pages:
    app/predictor.py         Predict: pick a player and a game, get a prediction (main page)
    app/pages/accuracy.py    How accurate is it?
    app/pages/about.py       About the data
To add a page, put the file in app/pages/ and add one st.Page line below.
"""
import streamlit as st

from ui import setup_page

setup_page()
st.navigation([
    st.Page("predictor.py", title="Predict", icon=":material/sports_basketball:", default=True),
    st.Page("pages/accuracy.py", title="How accurate is it?", icon=":material/target:"),
    st.Page("pages/about.py", title="About the data", icon=":material/database:"),
], position="top").run()
