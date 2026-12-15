"""Marketing Intelligence API.

Serves model outputs (predictions, channel contributions, metrics)
already computed by src/train.py and stored in the DB, plus live
what-if simulation and budget optimization using the saved model.

Run locally:  uvicorn api.main:app --reload --port 8000
"""
from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow `import src.*`

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    ChannelSummary,
    OptimizeAllocation,
    OptimizeRequest,
    OptimizeResponse,
    SimulateRequest,
    SimulateResponse,
    SummaryResponse,
)
from src.config import CHANNELS, MODELS_DIR, SPEND_CHANNELS
from src.database import read_sql, table_name
from src.features import DEFAULT_DECAY, DEFAULT_SATURATION_ALPHA
from src.optimize import optimize_budget

_state: dict = {}


def load_models() -> None:
    try:
        ridge_bundle = joblib.load(MODELS_DIR / "mmm_ridge.joblib")
        ft_bundle = joblib.load(MODELS_DIR / "feature_table.joblib")
        _state["model"] = ridge_bundle["model"]
        _state["feat_cols"] = ridge_bundle["feat_cols"]
        _state["feature_table"] = ft_bundle["feature_table"]
    except FileNotFoundError:
        _state["model"] = None
        print("WARNING: no trained model found. Run `python -m src.train` first.")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_models()
    yield
    _state.clear()


app = FastAPI(title="Marketing Intelligence API", version="1.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


def _records(df) -> list[dict]:
    """DataFrame -> JSON-safe records (NaN/inf aren't valid JSON)."""
    clean = df.replace([np.inf, -np.inf], np.nan)
    return clean.astype(object).where(clean.notna(), None).to_dict(orient="records")


def _require_model():
    if _state.get("model") is None:
        raise HTTPException(503, "Model not trained yet. Run `python -m src.train` and restart the API.")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _state.get("model") is not None}


@app.get("/summary", response_model=SummaryResponse)
def summary():
    weekly = read_sql(f"SELECT * FROM {table_name('analytics.weekly_marketing')}")
    if weekly.empty:
        raise HTTPException(404, "No data ingested yet. Run `python -m src.train`.")
    contrib = read_sql(f"SELECT * FROM {table_name('models.channel_contributions')}")

    revenue = float(weekly["sales"].sum())
    spend = float(weekly["total_spend"].sum())
    preds = read_sql(f"SELECT * FROM {table_name('models.predictions')} WHERE model_name = 'mmm_ridge'")
    incremental = float(preds["incremental_sales"].sum()) if not preds.empty else 0.0

    best_channel = "n/a"
    if not contrib.empty:
        by_channel = contrib.groupby("channel_label")["contribution"].sum()
        best_channel = str(by_channel.idxmax())

    return SummaryResponse(
        revenue=revenue,
        marketing_spend=spend,
        roas=round(revenue / spend, 3) if spend else 0.0,
        incremental_revenue=incremental,
        best_channel=best_channel,
        weeks=len(weekly),
        start_week=str(weekly["week"].min()),
        end_week=str(weekly["week"].max()),
    )


@app.get("/channels", response_model=list[ChannelSummary])
def channels():
    contrib = read_sql(f"SELECT * FROM {table_name('models.channel_contributions')}")
    if contrib.empty:
        raise HTTPException(404, "No contribution data yet. Run `python -m src.train`.")
    total_pred = contrib.groupby("channel")["contribution"].sum().sum()
    agg = contrib.groupby(["channel", "channel_label"]).agg(
        total_spend=("spend", "sum"),
        total_contribution=("contribution", "sum"),
        roas=("roas", "mean"),
        mroas=("mroas", "mean"),
    ).reset_index()
    agg["contribution_pct"] = agg["total_contribution"] / (total_pred + 1e-9)
    return [
        ChannelSummary(
            channel=r.channel, channel_label=r.channel_label,
            total_spend=round(r.total_spend, 2), total_contribution=round(r.total_contribution, 2),
            contribution_pct=round(r.contribution_pct, 4),
            roas=round(r.roas, 3) if r.roas == r.roas else 0.0,
            mroas=round(r.mroas, 3) if r.mroas == r.mroas else 0.0,
        )
        for r in agg.itertuples()
    ]


@app.get("/channel/{channel}")
def channel_detail(channel: str):
    if channel not in CHANNELS:
        raise HTTPException(404, f"Unknown channel '{channel}'. Options: {list(CHANNELS)}")
    contrib = read_sql(
        f"SELECT * FROM {table_name('models.channel_contributions')} WHERE channel = :channel",
        {"channel": channel},
    )
    if contrib.empty:
        raise HTTPException(404, f"No data for channel '{channel}' yet.")
    contrib = contrib.sort_values("week")
    return {
        "channel": channel,
        "channel_label": CHANNELS[channel],
        "weekly": _records(contrib[["week", "spend", "contribution", "roas", "mroas"]]),
        "total_spend": round(float(contrib["spend"].sum()), 2),
        "total_contribution": round(float(contrib["contribution"].sum()), 2),
        "avg_roas": round(float(contrib["roas"].mean(skipna=True)), 3),
    }


@app.get("/contributions")
def contributions():
    contrib = read_sql(f"SELECT * FROM {table_name('models.channel_contributions')}")
    return _records(contrib)


@app.get("/metrics")
def metrics():
    m = read_sql(f"SELECT * FROM {table_name('models.metrics')}")
    return _records(m)


@app.get("/predictions")
def predictions(model_name: str = "mmm_ridge"):
    p = read_sql(
        f"SELECT * FROM {table_name('models.predictions')} WHERE model_name = :model_name",
        {"model_name": model_name},
    )
    return _records(p.sort_values("week"))


@app.post("/simulate", response_model=SimulateResponse)
def simulate(req: SimulateRequest):
    _require_model()
    model, feat_cols = _state["model"], _state["feat_cols"]
    ft = _state["feature_table"]

    last_row = ft.iloc[[-1]][feat_cols].fillna(0).copy()
    current_pred = float(model.predict(last_row)[0])

    sim_row = last_row.copy()
    per_channel_expected = {}
    for code, spend in req.weekly_spend.items():
        if code not in SPEND_CHANNELS:
            raise HTTPException(400, f"Unknown channel '{code}'. Options: {SPEND_CHANNELS}")
        sat_col = f"spend_{code}_sat"
        if sat_col not in feat_cols:
            continue
        max_adstock = ft[f"spend_{code}_adstock"].max()
        # treat the proposed budget as sustained weekly spend -> steady-state adstock
        steady = spend / (1.0 - DEFAULT_DECAY.get(code, 0.3))
        x_norm = min(steady / max_adstock, 3.0) if max_adstock > 0 else 0.0
        sim_row[sat_col] = x_norm ** DEFAULT_SATURATION_ALPHA

    simulated_pred = float(model.predict(sim_row)[0])

    for code in req.weekly_spend:
        sat_col = f"spend_{code}_sat"
        if sat_col not in feat_cols:
            continue
        single = last_row.copy()
        single[sat_col] = sim_row[sat_col].values[0]
        per_channel_expected[code] = float(model.predict(single)[0])

    return SimulateResponse(
        current_weekly_revenue=round(current_pred, 2),
        simulated_weekly_revenue=round(simulated_pred, 2),
        pct_change=round(100 * (simulated_pred - current_pred) / current_pred, 2) if current_pred else 0.0,
        per_channel_expected_revenue={k: round(v, 2) for k, v in per_channel_expected.items()},
    )


@app.post("/optimize", response_model=OptimizeResponse)
def optimize(req: OptimizeRequest):
    _require_model()
    model, feat_cols = _state["model"], _state["feat_cols"]
    ft = _state["feature_table"]

    coefs = dict(zip(feat_cols, model.coef_)) if hasattr(model, "coef_") else {}
    channel_coefs = {c: coefs.get(f"spend_{c}_sat", 0.0) for c in SPEND_CHANNELS if f"spend_{c}_sat" in feat_cols}
    channel_max_adstock = {c: float(ft[f"spend_{c}_adstock"].max()) for c in channel_coefs}
    current_spend = {c: float(ft[f"spend_{c}"].tail(12).mean()) for c in channel_coefs}

    result = optimize_budget(
        req.total_budget, channel_coefs, channel_max_adstock, current_spend,
        bounds_pct=(req.min_pct, req.max_pct),
    )
    allocations = [
        OptimizeAllocation(channel=c, **v) for c, v in result.items()
    ]
    total_incremental = sum(a.expected_incremental_revenue for a in allocations)
    return OptimizeResponse(
        total_budget=req.total_budget, allocations=allocations,
        expected_total_incremental_revenue=round(total_incremental, 2),
    )
