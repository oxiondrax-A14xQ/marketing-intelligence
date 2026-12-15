-- Reference analytical SQL. These are the kinds of queries the SQL layer
-- is responsible for: cleaning, aggregation, and feature creation via
-- window functions. The Python pipeline (src/ingest.py, src/features.py)
-- runs equivalent logic so the project works on SQLite too, but this file
-- shows the "real" Postgres SQL these correspond to.

-- 1) Basic cleaning: drop rows with no sales recorded
-- SELECT * FROM raw.marketing_raw WHERE sales IS NOT NULL;

-- 2) Monthly aggregation across all channels
CREATE OR REPLACE VIEW analytics.monthly_marketing AS
SELECT
    DATE_TRUNC('month', week) AS month,
    SUM(sales)       AS sales,
    SUM(total_spend) AS total_spend
FROM analytics.weekly_marketing
GROUP BY 1
ORDER BY 1;

-- 3) 4-week rolling sales (trailing window)
CREATE OR REPLACE VIEW analytics.weekly_marketing_rolling AS
SELECT
    week,
    sales,
    AVG(sales) OVER (
        ORDER BY week
        ROWS BETWEEN 3 PRECEDING AND CURRENT ROW
    ) AS rolling_4wk_sales,
    total_spend,
    AVG(total_spend) OVER (
        ORDER BY week
        ROWS BETWEEN 3 PRECEDING AND CURRENT ROW
    ) AS rolling_4wk_spend
FROM analytics.weekly_marketing;

-- 4) Lag features per channel spend (example for search / SEM spend)
-- Used as a template — src/features.py generates this for every channel.
-- SELECT
--     week,
--     mdsp_sem,
--     LAG(mdsp_sem, 1) OVER (ORDER BY week) AS mdsp_sem_lag_1,
--     LAG(mdsp_sem, 2) OVER (ORDER BY week) AS mdsp_sem_lag_2
-- FROM analytics.weekly_marketing_channel_spend;

-- 5) Week-over-week sales growth
CREATE OR REPLACE VIEW analytics.weekly_marketing_growth AS
SELECT
    week,
    sales,
    sales - LAG(sales, 1) OVER (ORDER BY week) AS sales_wow_change,
    ROUND(
        100.0 * (sales - LAG(sales, 1) OVER (ORDER BY week))
        / NULLIF(LAG(sales, 1) OVER (ORDER BY week), 0), 2
    ) AS sales_wow_pct
FROM analytics.weekly_marketing;
