import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import api_get, api_post, fmt_money, require_model  # noqa: E402

st.set_page_config(page_title="Budget Optimizer", page_icon="🧮", layout="wide")
st.title("🧮 Budget Optimizer")
require_model()

st.markdown(
    "Given a total marketing budget, this finds the allocation across channels "
    "that maximizes expected incremental revenue, subject to min/max bounds on "
    "how far each channel can move from its recent average spend."
)

channels = pd.DataFrame(api_get("/channels"))
default_budget = float(channels["total_spend"].sum() / 209 * 12)  # ~12 weeks of recent run-rate

c1, c2, c3 = st.columns(3)
total_budget = c1.number_input("Total Budget", min_value=1000.0, value=round(default_budget, -3), step=10000.0)
min_pct = c2.slider("Min spend (% of current)", 0, 100, 30) / 100
max_pct = c3.slider("Max spend (% of current)", 100, 400, 200) / 100

if st.button("Optimize Budget", type="primary"):
    result = api_post("/optimize", {"total_budget": total_budget, "min_pct": min_pct, "max_pct": max_pct})
    allocations = pd.DataFrame(result["allocations"])

    st.metric("Expected Total Incremental Revenue", fmt_money(result["expected_total_incremental_revenue"]))

    st.subheader("Recommended Allocation")
    display_df = allocations.copy()
    for col in ["current_budget", "recommended_budget", "expected_incremental_revenue"]:
        display_df[col] = display_df[col].map(fmt_money)
    display_df["expected_roas"] = display_df["expected_roas"].round(2)
    st.dataframe(
        display_df[["channel_label", "current_budget", "recommended_budget", "expected_incremental_revenue", "expected_roas"]]
        .rename(columns={
            "channel_label": "Channel", "current_budget": "Current", "recommended_budget": "Recommended",
            "expected_incremental_revenue": "Expected Incremental Revenue", "expected_roas": "Expected ROAS",
        }),
        use_container_width=True, hide_index=True,
    )

    st.subheader("Current vs. Recommended Spend")
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Current", x=allocations["channel_label"], y=allocations["current_budget"], marker_color="#B0B0B0"))
    fig.add_trace(go.Bar(name="Recommended", x=allocations["channel_label"], y=allocations["recommended_budget"], marker_color="#4C78A8"))
    fig.update_layout(barmode="group", height=440, yaxis_title="Weekly-equivalent spend")
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Set your budget and bounds, then click **Optimize Budget**.")
