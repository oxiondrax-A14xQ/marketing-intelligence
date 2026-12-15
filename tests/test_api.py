"""End-to-end API test: ingest + train into a throwaway SQLite DB, then
hit every endpoint the dashboard depends on."""
import importlib

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(tmp_path_factory, monkeypatch_module):
    tmp = tmp_path_factory.mktemp("mmm")
    monkeypatch_module.setenv("DATABASE_URL", f"sqlite:///{tmp / 'test.db'}")

    import src.config
    import src.database
    importlib.reload(src.config)
    monkeypatch_module.setattr(src.config, "MODELS_DIR", tmp)
    importlib.reload(src.database)

    import src.train
    importlib.reload(src.train)
    src.train.run()

    import api.main
    importlib.reload(api.main)
    with TestClient(api.main.app) as c:
        yield c


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_health_reports_model_loaded(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_summary_and_channels(client):
    summary = client.get("/summary").json()
    assert summary["weeks"] > 100
    channels = client.get("/channels").json()
    assert {c["channel"] for c in channels} <= {"dm", "inst", "nsp", "auddig", "audtr", "vidtr", "viddig", "so", "on", "sem"}


def test_contributions_are_json_safe(client):
    resp = client.get("/contributions")
    assert resp.status_code == 200
    assert len(resp.json()) > 0


def test_simulate_and_optimize(client):
    sim = client.post("/simulate", json={"weekly_spend": {"sem": 20000}}).json()
    assert "simulated_weekly_revenue" in sim

    opt = client.post("/optimize", json={"total_budget": 100000}).json()
    total = sum(a["recommended_budget"] for a in opt["allocations"])
    assert abs(total - 100000) < 5
