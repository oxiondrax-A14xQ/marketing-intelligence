import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import api_get, require_model  # noqa: E402

st.set_page_config(page_title="Model Performance", page_icon="🛠️", layout="wide")
st.title("🛠️ Model Performance & Monitoring")
require_model()

metrics = pd.DataFrame(api_get("/metrics"))
if not metrics.empty:
    metrics_display = metrics.copy()
    metrics_display["rmse"] = metrics_display["rmse"].round(0)
    metrics_display["mae"] = metrics_display["mae"].round(0)
    metrics_display["r2"] = metrics_display["r2"].round(3)
    st.subheader("Held-Out Test Set Metrics")
    st.dataframe(
        metrics_display[["model_name", "trained_at", "rmse", "mae", "r2", "n_train", "n_test"]]
        .rename(columns={
            "model_name": "Model", "trained_at": "Trained At", "rmse": "RMSE",
            "mae": "MAE", "r2": "R²", "n_train": "Train Rows", "n_test": "Test Rows",
        }),
        use_container_width=True, hide_index=True,
    )
else:
    st.info("No metrics logged yet — run `python -m src.train`.")

st.subheader("Actual vs. Predicted (MMM / Ridge)")
model_choice = st.selectbox("Model", ["mmm_ridge", "xgboost"])
preds = pd.DataFrame(api_get(f"/predictions?model_name={model_choice}"))
if not preds.empty:
    preds["week"] = pd.to_datetime(preds["week"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=preds["week"], y=preds["actual_sales"], name="Actual", line=dict(color="#4C78A8")))
    fig.add_trace(go.Scatter(x=preds["week"], y=preds["predicted_sales"], name="Predicted", line=dict(color="#F58518", dash="dot")))
    fig.add_trace(go.Scatter(x=preds["week"], y=preds["baseline_sales"], name="Baseline (no marketing)", line=dict(color="#B0B0B0", dash="dash")))
    fig.update_layout(height=460, margin=dict(t=10, b=10), legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Prediction Error Over Time")
    preds["residual"] = preds["actual_sales"] - preds["predicted_sales"]
    fig2 = go.Figure(go.Bar(x=preds["week"], y=preds["residual"], marker_color="#E45756"))
    fig2.update_layout(height=300, margin=dict(t=10, b=10), yaxis_title="Actual - Predicted")
    st.plotly_chart(fig2, use_container_width=True)
else:
    st.info("No predictions logged for this model yet.")
