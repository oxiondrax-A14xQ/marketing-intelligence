import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import api_get, fmt_money, require_model  # noqa: E402

st.set_page_config(page_title="Channel Performance", page_icon="📡", layout="wide")
st.title("📡 Channel Performance")
require_model()

channels = pd.DataFrame(api_get("/channels")).sort_values("total_contribution", ascending=False)

st.subheader("All Channels")
display_df = channels.copy()
display_df["total_spend"] = display_df["total_spend"].map(fmt_money)
display_df["total_contribution"] = display_df["total_contribution"].map(fmt_money)
display_df["contribution_pct"] = (display_df["contribution_pct"] * 100).round(1).astype(str) + "%"
display_df["roas"] = display_df["roas"].round(2)
display_df["mroas"] = display_df["mroas"].round(2)
st.dataframe(
    display_df[["channel_label", "total_spend", "total_contribution", "contribution_pct", "roas", "mroas"]]
    .rename(columns={
        "channel_label": "Channel", "total_spend": "Spend", "total_contribution": "Contribution",
        "contribution_pct": "% of Sales", "roas": "ROAS", "mroas": "mROAS",
    }),
    use_container_width=True, hide_index=True,
)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Spend vs. Contribution")
    fig = px.scatter(
        channels, x="total_spend", y="total_contribution", text="channel_label",
        size="total_spend", color="roas", color_continuous_scale="Blues",
    )
    fig.update_traces(textposition="top center")
    fig.update_layout(height=420, xaxis_title="Total spend", yaxis_title="Total contribution")
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("ROAS by Channel")
    fig = go.Figure(go.Bar(x=channels["channel_label"], y=channels["roas"], marker_color="#F58518"))
    fig.update_layout(height=420, yaxis_title="ROAS")
    st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("Drill Into a Channel")
selected_label = st.selectbox("Channel", channels["channel_label"].tolist())
selected_code = channels.loc[channels["channel_label"] == selected_label, "channel"].iloc[0]

detail = api_get(f"/channel/{selected_code}")
weekly = pd.DataFrame(detail["weekly"])
weekly["week"] = pd.to_datetime(weekly["week"])

c1, c2, c3 = st.columns(3)
c1.metric("Total Spend", fmt_money(detail["total_spend"]))
c2.metric("Total Contribution", fmt_money(detail["total_contribution"]))
c3.metric("Average ROAS", f"{detail['avg_roas']:.2f}x")

fig = go.Figure()
fig.add_trace(go.Scatter(x=weekly["week"], y=weekly["spend"], name="Spend", line=dict(color="#4C78A8")))
fig.add_trace(go.Scatter(x=weekly["week"], y=weekly["contribution"], name="Contribution", line=dict(color="#54A24B"), yaxis="y2"))
fig.update_layout(
    height=400, margin=dict(t=30, b=10),
    yaxis=dict(title="Spend"),
    yaxis2=dict(title="Contribution", overlaying="y", side="right"),
    legend=dict(orientation="h", y=1.1),
)
st.plotly_chart(fig, use_container_width=True)
