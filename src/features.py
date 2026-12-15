"""Feature engineering for the MMM: adstock (carry-over), saturation
(diminishing returns), lag features, and seasonality dummies.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import SPEND_CHANNELS


def adstock(series: pd.Series, decay: float = 0.5) -> np.ndarray:
    """Geometric adstock: this week's effective exposure = spend this
    week + decayed carry-over from prior weeks.
        adstock[t] = x[t] + decay * adstock[t-1]
    `decay` in [0, 1) — higher means the channel's effect lingers longer
    (e.g. TV ~0.5-0.7, search/SEM ~0.1-0.3).
    """
    x = series.fillna(0).to_numpy(dtype=float)
    out = np.zeros_like(x)
    carry = 0.0
    for t in range(len(x)):
        out[t] = x[t] + decay * carry
        carry = out[t]
    return out


def saturate(x: np.ndarray, alpha: float = 0.6) -> np.ndarray:
    """Hill-style saturation curve modeling diminishing returns:
        saturated = x^alpha  (alpha < 1 -> concave, diminishing returns)
    Applied to *normalized* adstocked spend so the exponent is meaningful
    across channels with very different spend scales.
    """
    x = np.asarray(x, dtype=float)
    x_norm = x / (x.max() + 1e-9)
    return np.power(x_norm, alpha)


# Rough decay priors per channel type — TV/radio linger, search/email don't.
DEFAULT_DECAY = {
    "dm": 0.3, "inst": 0.2, "nsp": 0.2, "auddig": 0.3, "audtr": 0.4,
    "vidtr": 0.6, "viddig": 0.4, "so": 0.3, "on": 0.3, "sem": 0.15,
}
DEFAULT_SATURATION_ALPHA = 0.6


def build_feature_table(weekly: pd.DataFrame) -> pd.DataFrame:
    """Takes analytics.weekly_marketing and returns the model-ready
    feature table: adstocked + saturated spend per channel, lag features,
    rolling sales, and simple seasonality dummies.
    """
    df = weekly.sort_values("week").reset_index(drop=True).copy()

    for code in SPEND_CHANNELS:
        col = f"spend_{code}"
        if col not in df.columns:
            continue
        ads = adstock(df[col], decay=DEFAULT_DECAY.get(code, 0.3))
        df[f"{col}_adstock"] = ads
        df[f"{col}_sat"] = saturate(ads, alpha=DEFAULT_SATURATION_ALPHA)
        df[f"{col}_lag1"] = df[col].shift(1).fillna(0)

    # rolling sales baseline signal
    df["sales_rolling_4wk"] = df["sales"].rolling(4, min_periods=1).mean()

    # simple seasonality: month + week-of-year sine/cosine
    df["month"] = df["week"].dt.month
    df["weekofyear"] = df["week"].dt.isocalendar().week.astype(int)
    df["season_sin"] = np.sin(2 * np.pi * df["weekofyear"] / 52)
    df["season_cos"] = np.cos(2 * np.pi * df["weekofyear"] / 52)

    df["consumer_sentiment"] = df["consumer_sentiment"].ffill().bfill()
    df["gas_price"] = df["gas_price"].ffill().bfill()

    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    """The saturated-adstock columns are the model's marketing features;
    controls are macro/seasonality/holiday."""
    sat_cols = [c for c in df.columns if c.endswith("_sat")]
    control_cols = ["is_holiday_week", "consumer_sentiment", "gas_price", "season_sin", "season_cos"]
    return sat_cols + [c for c in control_cols if c in df.columns]
