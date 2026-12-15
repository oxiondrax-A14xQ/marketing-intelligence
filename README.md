# Marketing Intelligence Platform

[![CI](https://github.com/oxiondrax-A14xQ/marketing-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/oxiondrax-A14xQ/marketing-intelligence/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-ML-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B)

A local, end-to-end **Marketing Mix Model (MMM)** platform that evaluates
how different marketing channels (and other business factors) drive sales
— and lets you simulate budget changes and get an optimized allocation.

```
PostgreSQL  →  Python (Pandas/Sklearn/XGBoost/SciPy)  →  FastAPI  →  Streamlit
```

## What it does

- Ingests real weekly marketing data (spend + impressions across 10 paid
  channels, plus macro/holiday/seasonality controls) into PostgreSQL.
- Cleans and aggregates it with SQL (window functions, lag features,
  rolling averages — see `sql/`).
- Engineers MMM features in Python: **adstock** (carry-over effect) and
  **saturation** (diminishing returns) per channel.
- Trains two models — a **Ridge regression MMM** (interpretable,
  coefficient-based attribution) and an **XGBoost** model (nonlinear
  benchmark) — and evaluates them on a held-out time period.
- Computes **channel contribution, ROAS, and marginal ROAS (mROAS)** per
  channel per week using leave-one-out attribution.
- Serves everything through a **FastAPI** backend, including live
  **what-if simulation** and **budget optimization** (SciPy SLSQP).
- Visualizes it all in a 6-page **Streamlit** dashboard.
- Runs anywhere with `docker compose up`.

## Dataset

`data/raw/data.csv` — 209 weeks (2014–2018) of real-world-style marketing
data across 13 channels (direct mail, print/insert, newspaper, traditional
& digital audio, traditional & digital video/TV, social, online display,
email, SMS, affiliates, search/SEM), with media **impressions and spend**,
weekly **sales**, and macro controls (consumer sentiment index, gas
price) and holiday flags. Source: [sibylhe/mmm_stan](https://github.com/sibylhe/mmm_stan)
(a widely used, realistically-structured public MMM dataset built for the
same modeling task this project implements).

`data/raw/mmm_simple.csv` is included as a second, simpler quickstart
dataset (weekly TV/Radio/Banner spend vs. sales, ~200 weeks) if you want
to test the pipeline against something smaller — source:
[Garve/datasets](https://github.com/Garve/datasets).

## Quickstart (Docker — recommended)

```bash
cp .env.example .env
docker compose up --build
```

This boots Postgres, then the API (which ingests the data, trains the
models, and writes results to the DB on startup), then the dashboard.

- Dashboard: http://localhost:8501
- API docs (Swagger): http://localhost:8000/docs

First boot takes ~1-2 minutes while the models train. Re-running
`docker compose up` is fast (Postgres and models persist in volumes /
the `models/` folder).

## Quickstart (local, no Docker)

Requires Python 3.12+. Without a `DATABASE_URL` set, everything falls back
to a local SQLite file (`data/processed/marketing.db`) — no Postgres
needed to try it out.

```bash
pip install -r requirements.txt

# Ingest + train (writes to DB, saves models/*.joblib)
python -m src.train

# In one terminal: API
uvicorn api.main:app --reload --port 8000

# In another terminal: dashboard
streamlit run dashboard/app.py
```

To point at a real local Postgres instead of SQLite, set `DATABASE_URL`
in `.env` (see `.env.example`) before running the commands above.

## Project structure

```
marketing-intelligence/
├── data/raw/              real datasets (data.csv, mmm_simple.csv)
├── sql/                   schema + reference analytical SQL (window fns, lags, views)
├── src/
│   ├── config.py          central config, channel list
│   ├── database.py        SQLAlchemy engine, works with Postgres or SQLite
│   ├── ingest.py          raw CSV -> raw / staging / analytics tables
│   ├── features.py        adstock, saturation, lag/seasonality features
│   ├── train.py           trains Ridge MMM + XGBoost, computes contributions/ROAS/mROAS
│   └── optimize.py        SciPy budget allocation optimizer
├── api/
│   ├── main.py             FastAPI app (see endpoints below)
│   └── schemas.py          Pydantic request/response models
├── dashboard/
│   ├── app.py               Streamlit entrypoint
│   ├── common.py            shared API-client helpers
│   └── pages/                Overview · Channel Performance · Marketing Impact ·
│                              What-If Simulator · Budget Optimizer · Model Performance
├── tests/
│   ├── test_pipeline.py     unit tests for adstock/saturation/optimizer
│   └── test_api.py          end-to-end FastAPI tests against SQLite
├── .github/workflows/ci.yml lint + pytest workflow
├── pyproject.toml
├── Dockerfile.api / Dockerfile.dashboard / docker-compose.yml
└── requirements.txt
```

## Model results

Evaluated on a chronological 20% holdout split (newest weeks held out, no shuffling):

| Model | R² | RMSE | MAE |
|---|---:|---:|---:|
| Ridge MMM (used for attribution & optimization) | **0.573** | 36.6M | 29.0M |
| XGBoost (nonlinear benchmark) | 0.515 | 39.0M | 28.6M |

## API endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | service + model-loaded status |
| GET | `/summary` | headline KPIs (revenue, spend, ROAS, incremental revenue) |
| GET | `/channels` | per-channel spend, contribution, ROAS, mROAS |
| GET | `/channel/{code}` | weekly time series for one channel |
| GET | `/contributions` | full weekly x channel contribution table |
| GET | `/metrics` | model evaluation metrics (RMSE/MAE/R²) |
| GET | `/predictions?model_name=` | actual vs. predicted vs. baseline sales, by week |
| POST | `/simulate` | project revenue for a hypothetical weekly spend mix |
| POST | `/optimize` | recommend a budget allocation for a given total budget |

## How the model works

1. **Adstock** — each channel's raw spend is transformed into an
   "effective exposure" that carries over from prior weeks
   (`adstock[t] = spend[t] + decay * adstock[t-1]`), with decay rates
   set per channel type (TV lingers more than search).
2. **Saturation** — adstocked spend is passed through a concave power
   curve (`x^0.6`) to model diminishing returns at high spend levels.
3. **Regression** — a Ridge regression is fit on the saturated-adstock
   features plus macro/holiday/seasonality controls to predict weekly
   sales. An XGBoost model is trained on the same features as a
   nonlinear benchmark.
4. **Attribution** — each channel's **contribution** is the drop in
   predicted sales when that channel's feature is zeroed out.
   **ROAS** = contribution ÷ spend. **mROAS** = incremental revenue from
   a +10% spend bump, per unit of that incremental spend.
5. **Optimization** — given a total budget and per-channel bounds, SciPy
   maximizes total expected response across channels' fitted response
   curves.

## Notes / honest limitations

- This is a portfolio-scale MVP, not a production MMM: 209 weekly
  observations is a fairly small sample for 10+ channels, so treat the
  precise ROAS/mROAS numbers as illustrative rather than decision-grade.
- Adstock decay and saturation exponents use reasonable fixed priors
  rather than being fit per channel (a natural next step: grid-search or
  Bayesian-fit these, e.g. with `Meridian` or `Robyn`).
- The training step re-runs on every API container start for simplicity;
  in a real deployment, training would be a separate scheduled job.

## Tests

```bash
pip install pytest httpx
pytest -q
```

## License

MIT

