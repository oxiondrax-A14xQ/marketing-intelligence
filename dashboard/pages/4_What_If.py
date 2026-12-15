import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import api_get, api_post, fmt_money, require_model  # noqa: E402

from src.config import CHANNELS, SPEND_CHANNELS  # noqa: E402

st.set_page_config(page_title="What-If Simulator", page_icon="🎛️", layout="wide")
st.title("🎛️ What-If Budget Simulator")
require_model()

st.markdown("Adjust next week's planned spend per channel and see the model's projected revenue impact.")

channels_df = pd.DataFrame(api_get("/channels")).set_index("channel")

st.subheader("Set Weekly Spend")
cols = st.columns(3)
weekly_spend = {}
for i, code in enumerate(SPEND_CHANNELS):
    if code not in channels_df.index:
        continue
    current_avg = float(channels_df.loc[code, "total_spend"]) / 209  # rough weekly avg from history
    with cols[i % 3]:
        weekly_spend[code] = st.slider(
            CHANNELS.get(code, code),
            min_value=0.0, max_value=max(current_avg * 4, 1000.0),
            value=float(current_avg), step=max(current_avg / 50, 10.0),
            format="%.0f",
        )

if st.button("Simulate", type="primary"):
    result = api_post("/simulate", {"weekly_spend": weekly_spend})
    c1, c2, c3 = st.columns(3)
    c1.metric("Current Projected Weekly Revenue", fmt_money(result["current_weekly_revenue"]))
    c2.metric(
        "Simulated Weekly Revenue", fmt_money(result["simulated_weekly_revenue"]),
        delta=f"{result['pct_change']:.1f}%",
    )
    c3.metric("Total Weekly Spend (simulated)", fmt_money(sum(weekly_spend.values())))

    if result["per_channel_expected_revenue"]:
        st.subheader("Expected Revenue if Only That Channel Changed")
        rows = [
            {"Channel": CHANNELS.get(code, code), "Expected Revenue": fmt_money(rev)}
            for code, rev in result["per_channel_expected_revenue"].items()
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
else:
    st.info("Adjust the sliders above and click **Simulate** to see the projected impact.")
