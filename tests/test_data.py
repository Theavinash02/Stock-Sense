from stocksense import db, simulate


def test_load_m5_shapes(sample_data):
    items, sales, calendar = sample_data
    assert len(items) == 24
    assert len(sales) == 24 * 200
    assert set(items.cat_id) <= {"FOODS", "HOUSEHOLD"}
    assert sales.sell_price.notna().all()
    assert {"date", "event", "snap"} <= set(calendar.columns)


def test_simulation_is_seeded(sample_data):
    items, sales, _ = sample_data
    a = simulate.simulate_inventory(items, sales, seed=5)
    b = simulate.simulate_inventory(items, sales, seed=5)
    assert a[1].equals(b[1]) and a[2].equals(b[2])


def test_simulated_lead_times_within_supplier_range(sample_data):
    items, sales, _ = sample_data
    params, inventory, _ = simulate.simulate_inventory(items, sales, seed=5)
    for r in params.itertuples():
        lo, hi = simulate.SUPPLIERS[r.supplier]["lead_time"]
        assert lo <= r.lead_time_days <= hi
    assert (inventory.on_hand >= 0).all()


def test_query_inventory_sums_open_orders(sample_db):
    con = db.connect(sample_db)
    as_of = db.latest_date(con)
    rows = db.query_inventory(con, "CA_1", as_of)
    assert len(rows) == 24
    for r in rows:
        assert r["on_order"] == sum(q for _, q in r["arrivals"])
        assert r["sell_price"] > 0
