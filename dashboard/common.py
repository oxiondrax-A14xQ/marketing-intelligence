"""Shared helpers imported by app.py and every page in dashboard/pages/."""
import sys
from pathlib import Path

import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import API_BASE_URL  # noqa: E402


@st.cache_data(ttl=60)
def api_get(path: str):
    r = requests.get(f"{API_BASE_URL}{path}", timeout=15)
    r.raise_for_status()
    return r.json()


def api_post(path: str, payload: dict):
    r = requests.post(f"{API_BASE_URL}{path}", json=payload, timeout=30)
    r.raise_for_status()
    return r.json()


def require_model():
    """Call at the top of every page — stops with a friendly message if
    the API isn't reachable or no model has been trained yet."""
    try:
        health = api_get("/health")
    except Exception as e:
        st.error(
            f"Can't reach the API at `{API_BASE_URL}`. Start it with "
            f"`uvicorn api.main:app --port 8000` (or `docker compose up`).\n\n{e}"
        )
        st.stop()
    if not health.get("model_loaded"):
        st.warning("No trained model found. Run `python -m src.train` and reload.")
        st.stop()


def fmt_money(x: float) -> str:
    if abs(x) >= 1_000_000:
        return f"${x/1_000_000:,.2f}M"
    if abs(x) >= 1_000:
        return f"${x/1_000:,.1f}K"
    return f"${x:,.0f}"
