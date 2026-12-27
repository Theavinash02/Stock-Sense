"""M5 has no inventory data, so stock levels, lead times, open orders and costs are simulated here."""
import math
from pathlib import Path

import numpy as np
import pandas as pd

# keep in sync with data/supplier_docs
SUPPLIERS = {
    "PantryCo": {"depts": ["FOODS_1", "FOODS_2"], "moq": 24, "case_pack": 12, "lead_time": (3, 7), "order_days": [0, 3]},
    "FreshWay Foods": {"depts": ["FOODS_3"], "moq": 12, "case_pack": 6, "lead_time": (2, 4), "order_days": [0, 2, 4]},
    "CleanHome Supply": {"depts": ["HOUSEHOLD_1", "HOUSEHOLD_2"], "moq": 20, "case_pack": 10, "lead_time": (4, 7), "order_days": [1]},
}


def supplier_for(dept):
    for name, s in SUPPLIERS.items():
        if dept in s["depts"]:
            return name
    raise ValueError(f"no supplier for dept {dept}")


def review_period(supplier):
    return 7 / len(SUPPLIERS[supplier]["order_days"])


def suppliers_table():
    return pd.DataFrame([
        {"name": name, "moq": s["moq"], "case_pack": s["case_pack"]} for name, s in SUPPLIERS.items()
    ])


def round_to_case(qty, moq, case_pack):
    qty = max(qty, moq)
    return int(math.ceil(qty / case_pack) * case_pack)


def simulate_inventory(items, sales, as_of=None, warmup_days=120, seed=42):
    """Replay recent sales with a reorder level that is too low for some items, so some end up short."""
    rng = np.random.default_rng(seed)
    sales = sales.copy()
    sales["date"] = pd.to_datetime(sales["date"])
    as_of = pd.Timestamp(as_of) if as_of else sales["date"].max()
    start = as_of - pd.Timedelta(days=warmup_days - 1)

    items = items.copy()
    params, inv_rows, order_rows = [], [], []

    for item in items.itertuples():
        supplier = supplier_for(item.dept_id)
        s_cfg = SUPPLIERS[supplier]
        lt = int(rng.integers(s_cfg["lead_time"][0], s_cfg["lead_time"][1] + 1))
        lt_std = round(float(rng.uniform(0.3, 1.0)), 1)

        hist = sales[(sales.item_id == item.item_id) & (sales.date >= start) & (sales.date <= as_of)].sort_values("date")
        units = hist["units"].to_numpy()
        price = float(hist["sell_price"].iloc[-1]) if len(hist) else 1.0
        unit_cost = round(price * float(rng.uniform(0.55, 0.75)), 2)

        avg = max(units[:28].mean() if len(units) else 0.0, 0.1)
        r = review_period(supplier)
        tuning = rng.uniform(0.6, 2.0)
        s_level = avg * (lt + r) * tuning
        big_s = s_level + avg * r * 1.5
        stock = float(math.ceil(big_s * rng.uniform(0.5, 1.0)))
        pipeline = []  # (eta, qty)

        for day, demand in zip(hist["date"], units):
            arrived = sum(q for eta, q in pipeline if eta == day)
            pipeline = [(eta, q) for eta, q in pipeline if eta > day]
            stock += arrived
            stock -= min(stock, demand)

            if day.weekday() in s_cfg["order_days"]:
                position = stock + sum(q for _, q in pipeline)
                if position <= s_level:
                    qty = round_to_case(big_s - position, s_cfg["moq"], s_cfg["case_pack"])
                    actual_lt = max(1, int(round(rng.normal(lt, lt_std))))
                    pipeline.append((day + pd.Timedelta(days=actual_lt), qty))

        params.append({"supplier": supplier, "lead_time_days": lt, "lead_time_std": lt_std, "unit_cost": unit_cost})
        inv_rows.append({"store_id": item.store_id, "item_id": item.item_id, "as_of": as_of.strftime("%Y-%m-%d"), "on_hand": stock})
        for eta, qty in pipeline:
            order_rows.append({"store_id": item.store_id, "item_id": item.item_id, "qty": qty, "eta": eta.strftime("%Y-%m-%d")})

    items = pd.concat([items.reset_index(drop=True), pd.DataFrame(params)], axis=1)
    open_orders = pd.DataFrame(order_rows, columns=["store_id", "item_id", "qty", "eta"])
    return items, pd.DataFrame(inv_rows), open_orders


def write_sample_m5(out_dir, n_items=60, n_days=500, seed=0):
    """Small fake dataset in the M5 file format, for tests and the Docker demo."""
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dates = pd.date_range("2015-01-01", periods=n_days + 28, freq="D")
    weeks = 11500 + ((dates - dates[0]).days // 7)
    events = np.where(rng.random(len(dates)) < 0.03, "SomeEvent", None)
    cal = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "wm_yr_wk": weeks,
        "weekday": dates.day_name(),
        "wday": (dates.day_of_week + 2) % 7 + 1,
        "month": dates.month,
        "year": dates.year,
        "d": [f"d_{i + 1}" for i in range(len(dates))],
        "event_name_1": events,
        "event_type_1": np.where(events == None, None, "Cultural"),  # noqa: E711
        "event_name_2": None,
        "event_type_2": None,
        "snap_CA": (dates.day <= 10).astype(int),
        "snap_TX": (dates.day <= 10).astype(int),
        "snap_WI": (dates.day <= 10).astype(int),
    })
    cal.to_csv(out_dir / "calendar.csv", index=False)

    depts = ["FOODS_1", "FOODS_2", "FOODS_3", "FOODS_3", "HOUSEHOLD_1", "HOUSEHOLD_2"]
    rows, price_rows = [], []
    hist_dates = dates[:n_days]
    dow_effect = np.array([0.9, 0.85, 0.85, 0.9, 1.05, 1.3, 1.25])

    for i in range(n_items):
        dept = depts[i % len(depts)]
        item_id = f"{dept}_{i + 1:03d}"
        base = rng.lognormal(mean=0.8 if dept.startswith("HOUSE") else 1.4, sigma=0.7)
        price = round(float(rng.uniform(1, 12)), 2)

        week_prices = {}
        for w in np.unique(weeks):
            promo = rng.random() < 0.08
            week_prices[w] = round(price * (0.8 if promo else 1.0), 2)
            price_rows.append({"store_id": "CA_1", "item_id": item_id, "wm_yr_wk": w, "sell_price": week_prices[w]})

        mu = base * dow_effect[hist_dates.day_of_week]
        mu *= 1 + 0.15 * np.sin(2 * np.pi * hist_dates.day_of_year / 365)
        if dept.startswith("FOODS"):
            mu *= np.where(hist_dates.day <= 10, 1.1, 1.0)
        promo_mult = np.array([1.4 if week_prices[w] < price else 1.0 for w in weeks[:n_days]])
        mu *= promo_mult
        demand = rng.poisson(rng.gamma(4.0, mu / 4.0))

        row = {"id": f"{item_id}_CA_1_evaluation", "item_id": item_id, "dept_id": dept,
               "cat_id": dept.rsplit("_", 1)[0], "store_id": "CA_1", "state_id": "CA"}
        row.update({f"d_{d + 1}": int(v) for d, v in enumerate(demand)})
        rows.append(row)

    pd.DataFrame(rows).to_csv(out_dir / "sales_train_evaluation.csv", index=False)
    pd.DataFrame(price_rows).to_csv(out_dir / "sell_prices.csv", index=False)
    return out_dir
