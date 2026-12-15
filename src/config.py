"""Central configuration for the marketing intelligence platform.

Reads everything from environment variables (see .env.example) so the
exact same code runs whether it's invoked locally, inside Docker Compose,
or in the API / Streamlit containers.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env", override=False)

# Falls back to a local SQLite file if no DATABASE_URL is set, so the
# pipeline can be exercised without standing up Postgres first.
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    f"sqlite:///{ROOT_DIR / 'data' / 'processed' / 'marketing.db'}",
)

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

MODELS_DIR = ROOT_DIR / "models"
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
SQL_DIR = ROOT_DIR / "sql"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Channels present in the primary dataset (data/raw/data.csv), keyed by
# their short code. mdip_ = media impressions, mdsp_ = media spend.
CHANNELS = {
    "dm": "Direct Mail",
    "inst": "Insert",
    "nsp": "Newspaper",
    "auddig": "Digital Audio",
    "audtr": "Traditional Audio",
    "vidtr": "Traditional Video (TV)",
    "viddig": "Digital Video",
    "so": "Social Media",
    "on": "Online Display",
    "em": "Email",
    "sms": "SMS",
    "aff": "Affiliates",
    "sem": "Search (SEM)",
}

# Channels that have both impressions AND spend in the raw data — these
# are the ones we can compute ROAS / mROAS / optimize a budget for.
SPEND_CHANNELS = ["dm", "inst", "nsp", "auddig", "audtr", "vidtr", "viddig", "so", "on", "sem"]

RANDOM_STATE = 42
