import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

DEFAULT_DB = os.getenv("STOCKSENSE_DB", "data/stocksense.db")

RESULTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS recommendations (
    run_id TEXT,
    store_id TEXT,
    as_of TEXT,
    item_id TEXT,
    risk TEXT,
    on_hand REAL,
    on_order REAL,
    lead_time_days INTEGER,
    forecast_lead_time REAL,
    reorder_point REAL,
    safety_stock REAL,
    stockout_day INTEGER,
    order_qty INTEGER,
    order_cost REAL,
    explanation TEXT,
    policy_checked INTEGER,
    used_fallback INTEGER,
    tokens INTEGER,
    status TEXT,
    created_at TEXT
)
"""


def connect(path=None):
    path = Path(path or DEFAULT_DB)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


def load_m5(raw_dir, store="CA_1", cats=("FOODS", "HOUSEHOLD"), n_items=300, history_days=730, seed=7):
    raw_dir = Path(raw_dir)
    sales_file = raw_dir / "sales_train_evaluation.csv"
    if not sales_file.exists():
        sales_file = raw_dir / "sales_train_validation.csv"

    wide = pd.read_csv(sales_file)
    wide = wide[(wide.store_id == store) & (wide.cat_id.isin(cats))]
    if len(wide) > n_items:
        wide = wide.sample(n_items, random_state=seed)

    day_cols = [c for c in wide.columns if c.startswith("d_")][-history_days:]
    sales = wide.melt(
        id_vars=["item_id", "dept_id", "cat_id", "store_id"],
        value_vars=day_cols,
        var_name="d",
        value_name="units",
    )

    cal = pd.read_csv(raw_dir / "calendar.csv")
    sales = sales.merge(cal[["d", "date", "wm_yr_wk"]], on="d")

    prices = pd.read_csv(raw_dir / "sell_prices.csv")
    prices = prices[(prices.store_id == store) & prices.item_id.isin(wide.item_id)]
    sales = sales.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
    sales = sales.sort_values(["item_id", "date"])
    sales["sell_price"] = sales.groupby("item_id")["sell_price"].transform(lambda s: s.ffill().bfill())

    state = store.split("_")[0]
    calendar = cal[["date", "event_name_1", f"snap_{state}"]].rename(
        columns={f"snap_{state}": "snap", "event_name_1": "event"}
    )
    items = wide[["item_id", "dept_id", "cat_id", "store_id"]].reset_index(drop=True)
    sales = sales[["store_id", "item_id", "date", "units", "sell_price"]].reset_index(drop=True)
    return items, sales, calendar


def write_tables(con, items, sales, calendar, inventory, open_orders, suppliers):
    items.to_sql("items", con, if_exists="replace", index=False)
    sales.to_sql("sales", con, if_exists="replace", index=False)
    calendar.to_sql("calendar", con, if_exists="replace", index=False)
    inventory.to_sql("inventory", con, if_exists="replace", index=False)
    open_orders.to_sql("open_orders", con, if_exists="replace", index=False)
    suppliers.to_sql("suppliers", con, if_exists="replace", index=False)
    con.execute("CREATE INDEX IF NOT EXISTS ix_sales ON sales(store_id, item_id, date)")
    con.execute("DROP TABLE IF EXISTS recommendations")
    con.execute(RESULTS_SCHEMA)
    con.commit()


def latest_date(con, store="CA_1"):
    return con.execute("SELECT MAX(as_of) FROM inventory WHERE store_id = ?", (store,)).fetchone()[0]


def get_sales(con, store="CA_1", until=None, item_ids=None):
    sql = "SELECT item_id, date, units, sell_price FROM sales WHERE store_id = ?"
    params = [store]
    if until:
        sql += " AND date <= ?"
        params.append(until)
    if item_ids:
        sql += f" AND item_id IN ({','.join('?' * len(item_ids))})"
        params += list(item_ids)
    return pd.read_sql(sql, con, params=params)


def get_calendar(con):
    return pd.read_sql("SELECT date, event, snap FROM calendar", con)


def query_inventory(con, store, as_of, item_ids=None):
    sql = """
    WITH orders AS (
        SELECT store_id, item_id, SUM(qty) AS on_order
        FROM open_orders
        WHERE eta > :as_of
        GROUP BY store_id, item_id
    ),
    last_price AS (
        SELECT item_id, sell_price,
               ROW_NUMBER() OVER (PARTITION BY item_id ORDER BY date DESC) AS rn
        FROM sales
        WHERE store_id = :store AND date <= :as_of
    )
    SELECT i.item_id, i.dept_id, i.supplier, i.lead_time_days, i.lead_time_std, i.unit_cost,
           inv.on_hand, COALESCE(o.on_order, 0) AS on_order, p.sell_price
    FROM items i
    JOIN inventory inv ON inv.item_id = i.item_id AND inv.store_id = i.store_id AND inv.as_of = :as_of
    LEFT JOIN orders o ON o.item_id = i.item_id AND o.store_id = i.store_id
    LEFT JOIN last_price p ON p.item_id = i.item_id AND p.rn = 1
    WHERE i.store_id = :store
    """
    params = {"store": store, "as_of": as_of}
    rows = [dict(r) for r in con.execute(sql, params)]
    if item_ids:
        wanted = set(item_ids)
        rows = [r for r in rows if r["item_id"] in wanted]

    arrivals = pd.read_sql(
        "SELECT item_id, qty, eta FROM open_orders WHERE store_id = ? AND eta > ?", con, params=[store, as_of]
    )
    by_item = {k: list(zip(g.eta, g.qty)) for k, g in arrivals.groupby("item_id")}
    for r in rows:
        r["arrivals"] = by_item.get(r["item_id"], [])
    return rows


def get_supplier(con, name):
    row = con.execute("SELECT * FROM suppliers WHERE name = ?", (name,)).fetchone()
    return dict(row) if row else None


def save_recommendations(con, run_id, store, as_of, rows, status):
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    cols = [
        "item_id", "risk", "on_hand", "on_order", "lead_time_days", "forecast_lead_time", "reorder_point",
        "safety_stock", "stockout_day", "order_qty", "order_cost", "explanation", "policy_checked",
        "used_fallback", "tokens",
    ]
    con.execute("DELETE FROM recommendations WHERE run_id = ?", (run_id,))
    con.executemany(
        f"INSERT INTO recommendations (run_id, store_id, as_of, {', '.join(cols)}, status, created_at) "
        f"VALUES (?, ?, ?, {', '.join('?' * len(cols))}, ?, ?)",
        [[run_id, store, as_of] + [r.get(c) for c in cols] + [status, now] for r in rows],
    )
    con.commit()


def get_recommendations(con, run_id):
    return pd.read_sql("SELECT * FROM recommendations WHERE run_id = ? ORDER BY order_qty DESC", con, params=[run_id])
