import pytest
from fastapi.testclient import TestClient

from stocksense import db


@pytest.fixture
def client(sample_db, monkeypatch):
    monkeypatch.setattr(db, "DEFAULT_DB", sample_db)
    from stocksense.api import app

    return TestClient(app)


def test_health(client):
    assert client.get("/health").json() == {"ok": True}


def test_run_and_fetch(client):
    res = client.post("/runs", json={"limit": 10, "forecaster": "baseline"}).json()
    assert res["status"] == "auto" and len(res["results"]) == 10
    saved = client.get(f"/runs/{res['run_id']}").json()
    assert len(saved) == 10


def test_approval_flow(client):
    res = client.post("/runs", json={"forecaster": "baseline", "require_approval": True}).json()
    assert res["status"] == "pending_approval" and res["orders"]
    done = client.post(f"/runs/{res['run_id']}/decision", json={"approve": True}).json()
    assert done["status"] == "approved"
    assert client.post(f"/runs/{res['run_id']}/decision", json={"approve": True}).status_code == 404


def test_inventory_lookup(client):
    item = db.query_inventory(db.connect(), "CA_1", db.latest_date(db.connect()))[0]["item_id"]
    assert client.get(f"/inventory/{item}").json()["item_id"] == item
    assert client.get("/inventory/NOPE").status_code == 404
