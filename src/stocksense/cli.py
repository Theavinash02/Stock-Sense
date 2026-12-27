import argparse
import json
import os
from pathlib import Path

import pandas as pd

from . import db, forecast, simulate
from .rag import PolicyIndex


def prepare(args):
    raw = Path(args.raw_dir)
    if args.sample:
        raw = simulate.write_sample_m5(Path("data/sample_m5"))
        print(f"wrote synthetic M5-format sample to {raw} (not real Walmart data)")
    elif not (raw / "calendar.csv").exists():
        raise SystemExit(f"M5 files not found in {raw}. Download them from Kaggle or use --sample.")

    items, sales, calendar = db.load_m5(raw, store=args.store, n_items=args.n_items, history_days=args.history_days)
    print(f"loaded {len(items)} items, {len(sales):,} daily rows, {sales.date.min()} to {sales.date.max()}")

    items, inventory, open_orders = simulate.simulate_inventory(items, sales, seed=args.seed)
    con = db.connect(args.db)
    db.write_tables(con, items, sales, calendar, inventory, open_orders, simulate.suppliers_table())
    print(f"simulated inventory as of {inventory.as_of.iloc[0]}, {len(open_orders)} open orders -> {args.db}")

    as_of = inventory.as_of.iloc[0]
    cutoff = (pd.Timestamp(as_of) - pd.Timedelta(days=forecast.MAX_HORIZON)).strftime("%Y-%m-%d")
    result = forecast.backtest(sales, calendar, cutoff)
    forecast.save_metrics(result)
    print("backtest:", json.dumps({k: result[k] for k in ("lightgbm", "moving_average_28d")}, indent=2))

    forecast.Forecaster.train(sales, calendar).save()
    print(f"saved forecaster to {forecast.MODEL_PATH}")

    index = PolicyIndex.build()
    index.save()
    print(f"indexed {len(index.chunks)} policy chunks with {index.kind} embeddings")


def run(args):
    from .graph import run_agent

    item_ids = args.items.split(",") if args.items else None
    run_id, out = run_agent(store=args.store, as_of=args.as_of, item_ids=item_ids, limit=args.limit,
                            forecaster=args.forecaster, budget=args.budget, db_path=args.db)
    df = pd.DataFrame(out["results"])
    cols = ["item_id", "risk", "on_hand", "on_order", "reorder_point", "stockout_day", "order_qty", "order_cost"]
    print(f"run {run_id} as of {out['as_of']}")
    print(df[cols].sort_values("order_qty", ascending=False).to_string(index=False))
    for r in out["results"]:
        if r["order_qty"] > 0:
            print(f"\n{r['item_id']}: {r['explanation']}")


def main():
    p = argparse.ArgumentParser(prog="stocksense")
    p.add_argument("--db", default=os.getenv("STOCKSENSE_DB", "data/stocksense.db"))
    p.add_argument("--store", default="CA_1")
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("prepare", help="load M5, simulate inventory, train forecaster, index supplier docs")
    pp.add_argument("--raw-dir", default="data/raw")
    pp.add_argument("--sample", action="store_true", help="use a small synthetic dataset instead of Kaggle M5")
    pp.add_argument("--n-items", type=int, default=300)
    pp.add_argument("--history-days", type=int, default=730)
    pp.add_argument("--seed", type=int, default=42)
    pp.set_defaults(func=prepare)

    pr = sub.add_parser("run", help="run the agent")
    pr.add_argument("--as-of")
    pr.add_argument("--items", help="comma separated item ids")
    pr.add_argument("--limit", type=int, default=20)
    pr.add_argument("--budget", type=float)
    pr.add_argument("--forecaster", choices=["lightgbm", "baseline"], default="lightgbm")
    pr.set_defaults(func=run)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
