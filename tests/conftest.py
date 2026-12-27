import os

import pytest

os.environ["LLM_PROVIDER"] = "scripted"
# blank so load_dotenv doesn't fill them from .env
os.environ["GEMINI_API_KEY"] = ""
os.environ["GOOGLE_API_KEY"] = ""

from stocksense import db, simulate  # noqa: E402


@pytest.fixture(scope="session")
def sample_data(tmp_path_factory):
    raw = simulate.write_sample_m5(tmp_path_factory.mktemp("m5"), n_items=24, n_days=200, seed=1)
    return db.load_m5(raw, n_items=24, history_days=200)


@pytest.fixture(scope="session")
def sample_db(sample_data, tmp_path_factory):
    items, sales, calendar = sample_data
    items, inventory, orders = simulate.simulate_inventory(items, sales, seed=3)
    path = tmp_path_factory.mktemp("db") / "test.db"
    db.write_tables(db.connect(path), items, sales, calendar, inventory, orders, simulate.suppliers_table())
    return str(path)


@pytest.fixture(autouse=True)
def no_saved_model(monkeypatch, tmp_path):
    monkeypatch.setenv("STOCKSENSE_MODEL", str(tmp_path / "missing.pkl"))
