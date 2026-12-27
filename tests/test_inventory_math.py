import math

import pytest

from stocksense import inventory_math as im


def test_safety_stock_matches_formula():
    # z(0.95) * sqrt(4 * 3^2) = 1.6449 * 6
    assert im.safety_stock(10, 3, 4, service_level=0.95) == pytest.approx(1.6449 * 6, rel=1e-3)


def test_safety_stock_includes_lead_time_variability():
    without = im.safety_stock(10, 3, 4)
    with_lt = im.safety_stock(10, 3, 4, lead_time_std=1)
    assert with_lt == pytest.approx(1.6449 * math.sqrt(36 + 100), rel=1e-3)
    assert with_lt > without


def test_reorder_point_uses_lead_time_plus_review_period():
    r = im.reorder_point(10, 0, lead_time=3, review_period=2)
    assert r["protection_days"] == 5
    assert r["reorder_point"] == 50


def test_days_until_stockout_with_arrival():
    assert im.days_until_stockout(25, [10] * 5) == 3
    assert im.days_until_stockout(25, [10] * 5, {2: 30}) is None
    assert im.days_until_stockout(5, [10, 10]) == 1


def test_order_quantity_applies_moq_and_case_pack():
    assert im.order_quantity(position=90, order_up_to=100, moq=24, case_pack=12)["order_qty"] == 24
    assert im.order_quantity(position=0, order_up_to=100, moq=24, case_pack=12)["order_qty"] == 108
    assert im.order_quantity(position=120, order_up_to=100, moq=24, case_pack=12)["order_qty"] == 0


def test_assess_item_risk_levels():
    item = {"lead_time_days": 4, "lead_time_std": 0, "on_hand": 10, "on_order": 0, "arrivals": []}
    high = im.assess_item(item, [5] * 14, [1] * 14, "2016-01-01", review_period=3)
    assert high["risk"] == "high" and high["stockout_day"] == 2

    item["on_hand"] = 30
    assert im.assess_item(item, [5] * 14, [1] * 14, "2016-01-01", review_period=3)["risk"] == "medium"

    item["on_hand"] = 200
    assert im.assess_item(item, [5] * 14, [1] * 14, "2016-01-01", review_period=3)["risk"] == "low"


def test_allocate_budget_respects_budget_and_moq():
    orders = [
        dict(item_id="a", order_qty=48, unit_cost=2, sell_price=4, moq=24, case_pack=12, risk="high"),
        dict(item_id="b", order_qty=30, unit_cost=3, sell_price=4, moq=20, case_pack=10, risk="medium"),
    ]
    alloc = im.allocate_budget(orders, budget=100)
    spend = sum(alloc[o["item_id"]] * o["unit_cost"] for o in orders)
    assert spend <= 100
    for o in orders:
        q = alloc[o["item_id"]]
        assert q == 0 or (q >= o["moq"] and q % o["case_pack"] == 0)


def test_allocate_budget_keeps_everything_when_affordable():
    orders = [dict(item_id="a", order_qty=24, unit_cost=1, sell_price=2, moq=24, case_pack=12, risk="high")]
    assert im.allocate_budget(orders, budget=1000) == {"a": 24}
