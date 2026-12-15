"""Marketing Intelligence Platform — Streamlit app.

Run locally:  streamlit run dashboard/app.py
Multipage app — see dashboard/pages/ for Overview, Channel Performance,
Marketing Impact, What-If Simulator, Budget Optimizer, Model Performance.
"""
import streamlit as st
from common import require_model

st.set_page_config(page_title="Marketing Intelligence Platform", page_icon="📈", layout="wide")

st.title("📈 Marketing Intelligence Platform")
st.caption(
    "Marketing Mix Model evaluating the sales impact of media channels — "
    "direct mail, print, audio, TV, digital video, social, display, and search — "
    "across macro, seasonal, and holiday controls."
)

require_model()

st.success("Connected to API — model loaded and ready.")
st.markdown(
    """
Use the pages in the left sidebar:

- **Overview** — headline KPIs and revenue / spend trends
- **Channel Performance** — spend, contribution, ROAS and mROAS by channel
- **Marketing Impact** — actual vs. baseline vs. marketing-driven sales
- **What-If Simulator** — adjust channel budgets and see the projected revenue impact
- **Budget Optimizer** — find the spend allocation that maximizes expected revenue
- **Model Performance** — accuracy metrics for the trained models
"""
)
