"""Safety stock, reorder point and order quantity.

P   = lead time + review period
SS  = z * sqrt(P * sigma_d^2 + d^2 * sigma_L^2)
ROP = d * P + SS
Q   = ROP - inventory position, then MOQ and case pack rounding
"""
import math
from datetime import date, timedelta
from statistics import NormalDist

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def z_score(service_level):
    return NormalDist().inv_cdf(service_level)


def safety_stock(daily_mean, daily_sigma, period_days, lead_time_std=0.0, service_level=0.95):
    variance = period_days * daily_sigma**2 + (daily_mean * lead_time_std) ** 2
    return z_score(service_level) * math.sqrt(variance)


def reorder_point(daily_mean, daily_sigma, lead_time, review_period=0.0, lead_time_std=0.0, service_level=0.95):
    period = lead_time + review_period
    ss = safety_stock(daily_mean, daily_sigma, period, lead_time_std, service_level)
    return {
        "protection_days": round(period, 2),
        "demand_over_period": round(daily_mean * period, 2),
        "safety_stock": round(ss, 2),
        "reorder_point": round(daily_mean * period + ss, 2),
    }


def days_until_stockout(on_hand, daily_demand, arrivals_by_day=None):
    arrivals_by_day = arrivals_by_day or {}
    stock = on_hand
    for day, demand in enumerate(daily_demand, start=1):
        stock += arrivals_by_day.get(day, 0)
        stock -= demand
        if stock <= 0:
            return day
    return None


def arrivals_to_days(arrivals, as_of):
    start = date.fromisoformat(as_of)
    out = {}
    for eta, qty in arrivals:
        d = (date.fromisoformat(eta) - start).days
        out[d] = out.get(d, 0) + qty
    return out


def assess_item(item, daily_mean, daily_sigma, as_of, review_period, service_level=0.95):
    lead_time = item["lead_time_days"]
    d = sum(daily_mean) / len(daily_mean)
    sigma = math.sqrt(sum(s * s for s in daily_sigma) / len(daily_sigma))

    rop = reorder_point(d, sigma, lead_time, review_period, item.get("lead_time_std", 0), service_level)
    position = item["on_hand"] + item["on_order"]
    stockout_day = days_until_stockout(item["on_hand"], daily_mean, arrivals_to_days(item["arrivals"], as_of))

    if stockout_day is not None and stockout_day <= lead_time:
        risk = "high"
    elif position < rop["reorder_point"]:
        risk = "medium"
    else:
        risk = "low"

    return {
        "daily_mean": round(d, 3),
        "daily_sigma": round(sigma, 3),
        "forecast_lead_time": round(sum(daily_mean[:lead_time]), 2),
        "position": position,
        "stockout_day": stockout_day,
        "review_period": review_period,
        "risk": risk,
        **rop,
    }


def order_quantity(position, order_up_to, moq, case_pack):
    raw = order_up_to - position
    if raw <= 0:
        return {"raw_qty": round(raw, 2), "order_qty": 0, "rule": "position already above order-up-to level"}
    qty = max(raw, moq)
    qty = int(math.ceil(qty / case_pack) * case_pack)
    rule = "raised to MOQ" if raw < moq else "rounded up to case pack"
    return {"raw_qty": round(raw, 2), "order_qty": qty, "rule": rule}


def allocate_budget(orders, budget):
    """Cut orders to fit the budget, keeping the ones with the most margin (high risk counts double)."""
    total = sum(o["order_qty"] * o["unit_cost"] for o in orders)
    if total <= budget:
        return {o["item_id"]: o["order_qty"] for o in orders}

    # variables: cases to order for each item, then a 0/1 keep flag for each item
    n = len(orders)
    max_cases = np.array([o["order_qty"] // o["case_pack"] for o in orders], float)
    pack = np.array([o["case_pack"] for o in orders], float)
    moq = np.array([o["moq"] for o in orders], float)
    cost = np.array([o["unit_cost"] for o in orders], float)
    urgency = np.array([2.0 if o["risk"] == "high" else 1.0 for o in orders])
    margin = np.array([max(o["sell_price"] - o["unit_cost"], 0.01) for o in orders])

    c = np.concatenate([-(pack * margin * urgency), np.zeros(n)])  # milp minimises
    eye = np.eye(n)
    constraints = [
        LinearConstraint(np.hstack([pack * cost, np.zeros(n)])[None, :], -np.inf, budget),
        LinearConstraint(np.hstack([eye * pack, -eye * moq]), 0, np.inf),  # MOQ if kept
        LinearConstraint(np.hstack([eye, -eye * max_cases]), -np.inf, 0),  # zero if dropped
    ]
    res = milp(
        c,
        constraints=constraints,
        integrality=np.ones(2 * n),
        bounds=Bounds(np.zeros(2 * n), np.concatenate([max_cases, np.ones(n)])),
    )
    if not res.success:
        return {o["item_id"]: 0 for o in orders}
    return {o["item_id"]: int(round(res.x[k])) * o["case_pack"] for k, o in enumerate(orders)}


def next_dates(as_of, horizon):
    start = date.fromisoformat(as_of)
    return [(start + timedelta(days=k)).isoformat() for k in range(1, horizon + 1)]
