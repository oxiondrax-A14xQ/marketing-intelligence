-- Core tables. Columns follow the raw dataset (weekly grain, 13 media
-- channels with impressions + spend, macro/holiday/seasonality controls).
-- The pipeline (src/ingest.py, src/train.py) also creates/replaces
-- staging/analytics/models tables programmatically via pandas.to_sql —
-- this file documents the intended shape and is safe to run up front.

CREATE TABLE IF NOT EXISTS raw.marketing_raw (
    wk_strt_dt      DATE,
    yr_nbr          INT,
    qtr_nbr         INT,
    mdip_dm         DOUBLE PRECISION,
    mdip_inst       DOUBLE PRECISION,
    mdip_nsp        DOUBLE PRECISION,
    mdip_auddig     DOUBLE PRECISION,
    mdip_audtr      DOUBLE PRECISION,
    mdip_vidtr      DOUBLE PRECISION,
    mdip_viddig     DOUBLE PRECISION,
    mdip_so         DOUBLE PRECISION,
    mdip_on         DOUBLE PRECISION,
    mdip_em         DOUBLE PRECISION,
    mdip_sms        DOUBLE PRECISION,
    mdip_aff        DOUBLE PRECISION,
    mdip_sem        DOUBLE PRECISION,
    mdsp_dm         DOUBLE PRECISION,
    mdsp_inst       DOUBLE PRECISION,
    mdsp_nsp        DOUBLE PRECISION,
    mdsp_auddig     DOUBLE PRECISION,
    mdsp_audtr      DOUBLE PRECISION,
    mdsp_vidtr      DOUBLE PRECISION,
    mdsp_viddig     DOUBLE PRECISION,
    mdsp_so         DOUBLE PRECISION,
    mdsp_on         DOUBLE PRECISION,
    mdsp_sem        DOUBLE PRECISION,
    sales           DOUBLE PRECISION,
    me_ics_all      DOUBLE PRECISION,
    me_gas_dpg      DOUBLE PRECISION,
    st_ct           DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS analytics.weekly_marketing (
    week            DATE PRIMARY KEY,
    sales           DOUBLE PRECISION,
    total_spend     DOUBLE PRECISION,
    consumer_sentiment DOUBLE PRECISION,
    gas_price       DOUBLE PRECISION,
    is_holiday_week INT
);

CREATE TABLE IF NOT EXISTS models.predictions (
    week                DATE,
    model_name          TEXT,
    actual_sales        DOUBLE PRECISION,
    predicted_sales     DOUBLE PRECISION,
    baseline_sales      DOUBLE PRECISION,
    incremental_sales   DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS models.channel_contributions (
    week            DATE,
    channel         TEXT,
    channel_label   TEXT,
    spend           DOUBLE PRECISION,
    contribution    DOUBLE PRECISION,
    contribution_pct DOUBLE PRECISION,
    roas            DOUBLE PRECISION,
    mroas           DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS models.optimization_results (
    run_id                      TEXT,
    channel                     TEXT,
    current_budget              DOUBLE PRECISION,
    recommended_budget          DOUBLE PRECISION,
    expected_incremental_revenue DOUBLE PRECISION,
    expected_roas               DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS models.metrics (
    model_name  TEXT,
    trained_at  TIMESTAMP,
    rmse        DOUBLE PRECISION,
    mae         DOUBLE PRECISION,
    r2          DOUBLE PRECISION,
    n_train     INT,
    n_test      INT
);
