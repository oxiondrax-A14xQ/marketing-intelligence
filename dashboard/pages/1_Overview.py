import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import api_get, fmt_money, require_model  # noqa: E402

st.set_page_config(page_title="Overview", page_icon="📊", layout="wide")
st.title("📊 Executive Dashboard")
require_model()

summary = api_get("/summary")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Revenue", fmt_money(summary["revenue"]))
c2.metric("Marketing Spend", fmt_money(summary["marketing_spend"]))
c3.metric("ROAS", f"{summary['roas']:.2f}x")
c4.metric("Incremental Revenue", fmt_money(summary["incremental_revenue"]))
c5.metric("Best Channel", summary["best_channel"])
st.caption(f"{summary['weeks']} weeks of data — {summary['start_week'][:10]} to {summary['end_week'][:10]}")

st.divider()

contrib = pd.DataFrame(api_get("/contributions"))
contrib["week"] = pd.to_datetime(contrib["week"])
weekly = contrib.groupby("week").agg(spend=("spend", "sum"), contribution=("contribution", "sum")).reset_index()

col1, col2 = st.columns(2)

with col1:
    st.subheader("Marketing Spend Over Time")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=weekly["week"], y=weekly["spend"], mode="lines", name="Weekly Spend", line=dict(color="#4C78A8")))
    fig.update_layout(height=350, margin=dict(t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Marketing-Driven Sales Contribution")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=weekly["week"], y=weekly["contribution"], mode="lines", name="Contribution", line=dict(color="#54A24B")))
    fig.update_layout(height=350, margin=dict(t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Channel Contribution Share")
channels = pd.DataFrame(api_get("/channels")).sort_values("total_contribution", ascending=False)
fig = go.Figure(go.Bar(
    x=channels["total_contribution"], y=channels["channel_label"], orientation="h",
    marker_color="#4C78A8",
))
fig.update_layout(height=420, margin=dict(t=10, b=10), xaxis_title="Total sales contribution")
st.plotly_chart(fig, use_container_width=True)
