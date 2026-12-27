"""50 made-up scenarios with known answers, run through the full graph.

stockout - runs out before an order placed today could arrive
reorder  - lasts past the lead time but not until the next order would land
safe     - plenty of stock
"""
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from stocksense import db
from stocksense.graph import run_agent
from stocksense.llm import provider
from stocksense.simulate import SUPPLIERS, review_period, round_to_case, suppliers_table

AS_OF = "2016-03-31"
Z95 = 1.6449


def make_scenarios(n=50, seed=123):
    rng = np.random.default_rng(seed)
    kinds = ["stockout"] * 20 + ["reorder"] * 15 + ["safe"] * 15
    names = list(SUPPLIERS)
    out = []
    for k, kind in enumerate(kinds[:n]):
        supplier = names[k % len(names)]
        cfg = SUPPLIERS[supplier]
        dept = cfg["depts"][k % len(cfg["depts"])]
        m = float(rng.uniform(4, 30))
        lt = int(rng.integers(cfg["lead_time"][0], cfg["lead_time"][1] + 1))
        r = review_period(supplier)
        on_order, eta_day = 0, None

        if kind == "stockout":
            on_hand = math.floor(m * lt * rng.uniform(0.2, 0.55))
        elif kind == "reorder":
            on_hand = math.ceil(m * (lt + rng.uniform(0.4, 0.6) * r))
        else:
            target = m * (lt + r) * rng.uniform(1.8, 2.5)
            if rng.random() < 0.5:
                on_order, eta_day = math.ceil(target * 0.4), 1
            on_hand = math.ceil(target) - on_order

        position = on_hand + on_order
        s_true = m * (lt + r) + Z95 * math.sqrt((lt + r) * m)
        qty_true = round_to_case(s_true - position, cfg["moq"], cfg["case_pack"]) if kind != "safe" else 0
        out.append({
            "item_id": f"{dept}_9{k:02d}", "dept_id": dept, "supplier": supplier, "kind": kind, "mean": round(m, 2),
            "lead_time_days": lt, "on_hand": on_hand, "on_order": on_order, "eta_day": eta_day,
            "expected_flag": kind != "safe", "expected_stockout": kind == "stockout", "expected_qty": qty_true,
            "moq": cfg["moq"], "case_pack": cfg["case_pack"],
        })
    return out


def build_db(scenarios, path, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=AS_OF, periods=60).strftime("%Y-%m-%d")
    future = pd.date_range(start=AS_OF, periods=30).strftime("%Y-%m-%d")
    items, sales, inv, orders = [], [], [], []
    for s in scenarios:
        items.append({"item_id": s["item_id"], "dept_id": s["dept_id"], "cat_id": s["dept_id"].split("_")[0],
                      "store_id": "CA_1", "supplier": s["supplier"], "lead_time_days": s["lead_time_days"],
                      "lead_time_std": 0.0, "unit_cost": 2.0})
        for d, u in zip(dates, rng.poisson(s["mean"], len(dates))):
            sales.append({"store_id": "CA_1", "item_id": s["item_id"], "date": d, "units": int(u), "sell_price": 3.5})
        inv.append({"store_id": "CA_1", "item_id": s["item_id"], "as_of": AS_OF, "on_hand": s["on_hand"]})
        if s["on_order"]:
            eta = (pd.Timestamp(AS_OF) + pd.Timedelta(days=s["eta_day"])).strftime("%Y-%m-%d")
            orders.append({"store_id": "CA_1", "item_id": s["item_id"], "qty": s["on_order"], "eta": eta})

    calendar = pd.DataFrame({"date": list(dates) + list(future[1:]), "event": None, "snap": 0})
    con = db.connect(path)
    db.write_tables(con, pd.DataFrame(items), pd.DataFrame(sales), calendar, pd.DataFrame(inv),
                    pd.DataFrame(orders, columns=["store_id", "item_id", "qty", "eta"]), suppliers_table())


def numbers_in(text):
    return {float(x) for x in re.findall(r"\d+(?:\.\d+)?", text.replace(",", ""))}


def score(scenarios, results):
    by_id = {r["item_id"]: r for r in results}
    rows = []
    for s in scenarios:
        r = by_id[s["item_id"]]
        flagged = r["risk"] != "low"
        row = {
            "item_id": s["item_id"], "kind": s["kind"], "flag_ok": flagged == s["expected_flag"],
            "stockout_ok": (r["risk"] == "high") == s["expected_stockout"],
            "expected_qty": s["expected_qty"], "order_qty": r["order_qty"],
        }
        if s["expected_flag"] and flagged:
            tol = max(s["case_pack"], 0.25 * s["expected_qty"])
            row["qty_ok"] = abs(r["order_qty"] - s["expected_qty"]) <= tol
            row["policy_ok"] = r["order_qty"] >= s["moq"] and r["order_qty"] % s["case_pack"] == 0
            nums = numbers_in(r["explanation"])
            # fallback text is not written by the LLM
            row["grounded"] = not r["used_fallback"] and float(r["order_qty"]) in nums and float(r["on_hand"]) in nums
            row["policy_checked"] = bool(r["policy_checked"])
            row["fallback"] = bool(r["used_fallback"])
            row["tokens"] = r.get("tokens", 0)
            row["seconds"] = r.get("seconds", 0)
        rows.append(row)
    df = pd.DataFrame(rows)
    inv = df.dropna(subset=["qty_ok"])

    tp = int(((df.kind != "safe") & df.flag_ok).sum())
    fp = int(((df.kind == "safe") & ~df.flag_ok).sum())
    fn = int(((df.kind != "safe") & ~df.flag_ok).sum())
    summary = {
        "scenarios": len(df),
        "flag_accuracy": round(df.flag_ok.mean(), 3),
        "flag_precision": round(tp / max(tp + fp, 1), 3),
        "flag_recall": round(tp / max(tp + fn, 1), 3),
        "stockout_accuracy": round(df.stockout_ok.mean(), 3),
        "order_qty_within_tolerance": round(inv.qty_ok.mean(), 3),
        "moq_case_pack_compliance": round(inv.policy_ok.mean(), 3),
        "explanations_cite_numbers": round(inv.grounded.mean(), 3),
        "policy_lookup_rate": round(inv.policy_checked.mean(), 3),
        "fallback_rate": round(inv.fallback.mean(), 3),
        "avg_tokens_per_flagged_item": round(inv.tokens.mean(), 1),
        "avg_seconds_per_flagged_item": round(inv.seconds.mean(), 2),
    }
    return summary, df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--db", default="data/eval.db")
    p.add_argument("--out", default="evals/results")
    args = p.parse_args()

    scenarios = make_scenarios(args.n)
    build_db(scenarios, args.db)
    start = time.time()
    _, out = run_agent(as_of=AS_OF, forecaster="baseline", db_path=args.db)
    summary, df = score(scenarios, out["results"])
    summary["llm_provider"] = provider()
    summary["total_seconds"] = round(time.time() - start, 1)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(f"{args.out}.json").write_text(json.dumps(summary, indent=2))
    df.to_csv(f"{args.out}_detail.csv", index=False)
    lines = ["| metric | value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in summary.items()]
    Path(f"{args.out}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    misses = df[~df.flag_ok | (df.get("qty_ok") == False)]  # noqa: E712
    if len(misses):
        print("\nmisses:\n" + misses.to_string(index=False))
    return 0 if summary["flag_accuracy"] >= 0.8 else 1


if __name__ == "__main__":
    sys.exit(main())
