"""Trains the models and writes predictions / channel contributions /
metrics back to the database, plus saves fitted models to models/*.joblib.

Run: python -m src.ingest && python -m src.train
"""
from __future__ import annotations

import datetime as dt

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from src.config import CHANNELS, MODELS_DIR, RANDOM_STATE, SPEND_CHANNELS
from src.database import write_df
from src.features import DEFAULT_SATURATION_ALPHA, build_feature_table, feature_columns
from src.ingest import run as ingest_run


def _split(df: pd.DataFrame, feat_cols: list[str]):
    X = df[feat_cols].fillna(0)
    y = df["sales"]
    return train_test_split(X, y, df["week"], test_size=0.2, shuffle=False)


def train_ridge_mmm(df: pd.DataFrame, feat_cols: list[str]):
    X_train, X_test, y_train, y_test, wk_train, wk_test = _split(df, feat_cols)
    model = Ridge(alpha=1.0, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    return model, (X_train, X_test, y_train, y_test, wk_train, wk_test)


def train_xgboost(df: pd.DataFrame, feat_cols: list[str]):
    X_train, X_test, y_train, y_test, wk_train, wk_test = _split(df, feat_cols)
    model = XGBRegressor(
        n_estimators=300, max_depth=3, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9, random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    return model, (X_train, X_test, y_train, y_test, wk_train, wk_test)


def eval_and_log(model_name: str, model, split, metrics_rows: list):
    X_train, X_test, y_train, y_test, wk_train, wk_test = split
    preds = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    mae = float(mean_absolute_error(y_test, preds))
    r2 = float(r2_score(y_test, preds))
    metrics_rows.append({
        "model_name": model_name, "trained_at": dt.datetime.now(dt.timezone.utc),
        "rmse": rmse, "mae": mae, "r2": r2,
        "n_train": len(X_train), "n_test": len(X_test),
    })
    print(f"[{model_name}] RMSE={rmse:,.0f}  MAE={mae:,.0f}  R2={r2:.3f}")
    return preds


def compute_predictions_table(df: pd.DataFrame, feat_cols: list[str], model, model_name: str) -> pd.DataFrame:
    """Full-history predictions + a naive baseline (marketing features
    zeroed out) so we can report incremental sales = predicted - baseline.
    """
    X_full = df[feat_cols].fillna(0)
    predicted = model.predict(X_full)

    sat_cols = [c for c in feat_cols if c.endswith("_sat")]
    X_baseline = X_full.copy()
    X_baseline[sat_cols] = 0.0
    baseline = model.predict(X_baseline)

    return pd.DataFrame({
        "week": df["week"],
        "model_name": model_name,
        "actual_sales": df["sales"],
        "predicted_sales": predicted,
        "baseline_sales": baseline,
        "incremental_sales": predicted - baseline,
    })


def compute_channel_contributions(df: pd.DataFrame, feat_cols: list[str], model, model_name: str) -> pd.DataFrame:
    """Contribution per channel = predicted sales with that channel's
    saturated-adstock feature zeroed out, subtracted from full prediction
    (a standard "leave-one-out" attribution, works for linear or tree
    models alike). ROAS = contribution / actual spend. mROAS = contribution
    from a marginal (+10%) bump in that channel's spend, per unit spend.
    """
    X_full = df[feat_cols].fillna(0)
    full_pred = model.predict(X_full)

    rows = []
    for code in SPEND_CHANNELS:
        sat_col = f"spend_{code}_sat"
        spend_col = f"spend_{code}"
        if sat_col not in feat_cols or spend_col not in df.columns:
            continue

        X_wo = X_full.copy()
        X_wo[sat_col] = 0.0
        pred_wo = model.predict(X_wo)
        contribution = np.clip(full_pred - pred_wo, a_min=0, a_max=None)

        # marginal ROAS: +10% spend. Adstock is linear in spend, so the
        # saturated feature scales by 1.1 ** alpha (not by 1.1).
        X_bump = X_full.copy()
        X_bump[sat_col] = X_bump[sat_col] * 1.10 ** DEFAULT_SATURATION_ALPHA
        pred_bump = model.predict(X_bump)
        marginal_revenue = pred_bump - full_pred
        spend = df[spend_col].to_numpy()
        marginal_spend = spend * 0.10 + 1e-6
        mroas = marginal_revenue / marginal_spend

        rows.append(pd.DataFrame({
            "week": df["week"],
            "channel": code,
            "channel_label": CHANNELS.get(code, code),
            "spend": spend,
            "contribution": contribution,
            "contribution_pct": contribution / (full_pred + 1e-9),
            "roas": np.where(spend > 0, contribution / np.where(spend == 0, np.nan, spend), np.nan),
            "mroas": mroas,
        }))

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def run():
    weekly = ingest_run()
    df = build_feature_table(weekly)
    feat_cols = feature_columns(df)

    metrics_rows: list[dict] = []
    all_preds = []
    all_contribs = []

    ridge, ridge_split = train_ridge_mmm(df, feat_cols)
    eval_and_log("mmm_ridge", ridge, ridge_split, metrics_rows)
    all_preds.append(compute_predictions_table(df, feat_cols, ridge, "mmm_ridge"))
    all_contribs.append(compute_channel_contributions(df, feat_cols, ridge, "mmm_ridge"))
    joblib.dump({"model": ridge, "feat_cols": feat_cols}, MODELS_DIR / "mmm_ridge.joblib")

    xgb, xgb_split = train_xgboost(df, feat_cols)
    eval_and_log("xgboost", xgb, xgb_split, metrics_rows)
    all_preds.append(compute_predictions_table(df, feat_cols, xgb, "xgboost"))
    joblib.dump({"model": xgb, "feat_cols": feat_cols}, MODELS_DIR / "xgboost.joblib")

    predictions = pd.concat(all_preds, ignore_index=True)
    contributions = pd.concat([c for c in all_contribs if not c.empty], ignore_index=True)
    metrics = pd.DataFrame(metrics_rows)

    write_df(predictions, "predictions", schema="models")
    write_df(contributions, "channel_contributions", schema="models")
    write_df(metrics, "metrics", schema="models")

    # also keep a flat feature table around for the API / notebooks
    joblib.dump({"feature_table": df, "feat_cols": feat_cols}, MODELS_DIR / "feature_table.joblib")

    print("\nTraining complete. Models saved to /models, results written to DB.")


if __name__ == "__main__":
    run()
