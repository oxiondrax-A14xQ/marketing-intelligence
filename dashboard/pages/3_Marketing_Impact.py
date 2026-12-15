import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import api_get, require_model  # noqa: E402

st.set_page_config(page_title="Marketing Impact", page_icon="🧪", layout="wide")
st.title("🧪 Marketing Impact")
require_model()

contrib = pd.DataFrame(api_get("/contributions"))
contrib["week"] = pd.to_datetime(contrib["week"])

st.markdown(
    "This decomposes actual sales into a **baseline** (what sales would be with "
    "marketing turned off, per the fitted model) and the **incremental contribution** "
    "each channel adds on top."
)

by_week = contrib.groupby("week").agg(contribution=("contribution", "sum")).reset_index()
by_week_channel = contrib.pivot_table(index="week", columns="channel_label", values="contribution", aggfunc="sum").fillna(0)

st.subheader("Sales Contribution Over Time, by Channel")

fig = go.Figure()

for col in by_week_channel.columns:
    fig.add_trace(
        go.Scatter(
            x=by_week_channel.index,
            y=by_week_channel[col],
            stackgroup="one",
            name=col
        )
    )

fig.update_layout(
    height=460,
    margin=dict(t=10, b=10, l=10, r=220),
    yaxis_title="Sales contribution",

    legend=dict(
        orientation="v",
        yanchor="top",
        y=1,
        xanchor="left",
        x=1.02
    )
)

st.plotly_chart(fig, use_container_width=True)

st.subheader("Channel Mix (% of total marketing-driven sales)")
totals = contrib.groupby("channel_label")["contribution"].sum().sort_values(ascending=False)
pct = (totals / totals.sum() * 100).round(1)
mix_df = pd.DataFrame({"Channel": pct.index, "% of Marketing-Driven Sales": pct.values})
fig = go.Figure(go.Pie(labels=mix_df["Channel"], values=mix_df["% of Marketing-Driven Sales"], hole=0.45))
fig.update_layout(height=420)
st.plotly_chart(fig, use_container_width=True)

st.caption(
    "Contributions are computed as a leave-one-out effect: each channel's "
    "saturated/adstocked spend feature is zeroed out and the resulting drop in "
    "predicted sales is attributed to that channel."
)
