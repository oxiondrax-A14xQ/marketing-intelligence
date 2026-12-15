"""Load the raw CSV into the database, then build the cleaned
`staging.marketing_clean` and aggregated `analytics.weekly_marketing`
tables.

Run: python -m src.ingest
"""
from __future__ import annotations

import pandas as pd

from src.config import DATA_RAW_DIR, SPEND_CHANNELS
from src.database import write_df

HOLIDAY_PREFIX = "hldy_"


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(DATA_RAW_DIR / "data.csv")
    df["wk_strt_dt"] = pd.to_datetime(df["wk_strt_dt"])
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """staging.marketing_clean: drop incomplete rows, standardize names."""
    df = df.dropna(subset=["sales"]).copy()
    df = df.sort_values("wk_strt_dt").reset_index(drop=True)
    df = df.rename(columns={"wk_strt_dt": "week"})
    # numeric columns: fill small gaps with 0 spend/impressions (channel wasn't used that week)
    media_cols = [c for c in df.columns if c.startswith(("mdip_", "mdsp_"))]
    df[media_cols] = df[media_cols].fillna(0.0)
    return df


def build_weekly_marketing(df: pd.DataFrame) -> pd.DataFrame:
    """analytics.weekly_marketing: one row per week with sales, total
    spend, and macro controls — the main modeling table."""
    spend_cols = [f"mdsp_{c}" for c in SPEND_CHANNELS if f"mdsp_{c}" in df.columns]
    holiday_cols = [c for c in df.columns if c.startswith(HOLIDAY_PREFIX)]

    out = pd.DataFrame({"week": df["week"]})
    out["sales"] = df["sales"]
    out["total_spend"] = df[spend_cols].sum(axis=1)
    out["consumer_sentiment"] = df.get("me_ics_all")
    out["gas_price"] = df.get("me_gas_dpg")
    if holiday_cols:
        out["is_holiday_week"] = (df[holiday_cols].sum(axis=1) > 0).astype(int)
    else:
        out["is_holiday_week"] = 0

    # keep per-channel spend + impressions alongside for feature engineering
    for code in SPEND_CHANNELS:
        if f"mdsp_{code}" in df.columns:
            out[f"spend_{code}"] = df[f"mdsp_{code}"]
        if f"mdip_{code}" in df.columns:
            out[f"imp_{code}"] = df[f"mdip_{code}"]
    return out


def run() -> pd.DataFrame:
    raw = load_raw()
    write_df(raw, "marketing_raw", schema="raw")

    cleaned = clean(raw)
    write_df(cleaned, "marketing_clean", schema="staging")

    weekly = build_weekly_marketing(cleaned)
    write_df(weekly, "weekly_marketing", schema="analytics")

    print(f"Ingested {len(raw)} raw rows -> {len(weekly)} weekly rows "
          f"({weekly['week'].min().date()} to {weekly['week'].max().date()})")
    print(f"Channels with spend data: {[c for c in SPEND_CHANNELS if f'spend_{c}' in weekly.columns]}")
    return weekly


if __name__ == "__main__":
    run()
