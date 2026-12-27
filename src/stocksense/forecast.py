"""LightGBM demand forecast and a moving-average baseline.

Lags are at least 14 days, so one model covers the whole 14-day horizon.
"""
import json
import math
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .inventory_math import next_dates

MAX_HORIZON = 14
MODEL_PATH = Path("data/forecaster.pkl")
FEATURES = [
    "item_id", "dept_id", "lag_14", "lag_21", "lag_28", "rmean_7", "rmean_28", "rstd_28",
    "dow", "dom", "month", "snap", "event", "price", "price_ratio",
]
PARAMS = {
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "verbose": -1,
    "seed": 0,
}


def add_features(df, calendar):
    df = df.merge(calendar, on="date", how="left").sort_values(["item_id", "date"]).reset_index(drop=True)
    g = df.groupby("item_id")["units"]
    for lag in (14, 21, 28):
        df[f"lag_{lag}"] = g.shift(lag)
    df["rmean_7"] = g.transform(lambda s: s.shift(14).rolling(7).mean())
    df["rmean_28"] = g.transform(lambda s: s.shift(14).rolling(28).mean())
    df["rstd_28"] = g.transform(lambda s: s.shift(14).rolling(28).std())

    dates = pd.to_datetime(df["date"])
    df["dow"] = dates.dt.day_of_week
    df["dom"] = dates.dt.day
    df["month"] = dates.dt.month
    df["event"] = df["event"].notna().astype(int)
    df["snap"] = df["snap"].fillna(0).astype(int)
    df["price"] = df["sell_price"]
    df["price_ratio"] = df["price"] / df.groupby("item_id")["price"].transform("mean")
    df["dept_id"] = df["item_id"].str.rsplit("_", n=1).str[0]
    return df


class Forecaster:
    def __init__(self, models, items, depts):
        self.models = models
        self.items = items
        self.depts = depts

    def _cats(self, df):
        df = df.copy()
        df["item_id"] = pd.Categorical(df["item_id"], categories=self.items)
        df["dept_id"] = pd.Categorical(df["dept_id"], categories=self.depts)
        return df[FEATURES]

    @classmethod
    def train(cls, sales, calendar, until=None, rounds=300):
        if until:
            sales = sales[sales.date <= until]
        df = add_features(sales, calendar).dropna(subset=["lag_28", "rmean_28"])
        model = cls(None, sorted(sales.item_id.unique()), sorted(df.dept_id.unique()))
        X, y = model._cats(df), df["units"]
        model.models = {}
        for name, extra in {
            "mean": {"objective": "tweedie", "tweedie_variance_power": 1.2},
            "p10": {"objective": "quantile", "alpha": 0.1},
            "p90": {"objective": "quantile", "alpha": 0.9},
        }.items():
            model.models[name] = lgb.train({**PARAMS, **extra}, lgb.Dataset(X, y), num_boost_round=rounds)
        return model

    def predict(self, sales, calendar, as_of, horizon=MAX_HORIZON):
        if horizon > MAX_HORIZON:
            raise ValueError(f"horizon must be <= {MAX_HORIZON}")
        hist = sales[sales.date <= as_of]
        hist = hist[hist.date > (pd.Timestamp(as_of) - pd.Timedelta(days=90)).strftime("%Y-%m-%d")]
        last_price = hist.sort_values("date").groupby("item_id")["sell_price"].last()
        future = pd.DataFrame(
            [(i, d) for i in last_price.index for d in next_dates(as_of, horizon)], columns=["item_id", "date"]
        )
        future["units"] = np.nan
        future["sell_price"] = future["item_id"].map(last_price)

        df = add_features(pd.concat([hist, future], ignore_index=True), calendar)
        df = df[df.date > as_of]
        X = self._cats(df)
        out = df[["item_id", "date"]].copy()
        for name, m in self.models.items():
            out[name] = np.clip(m.predict(X), 0, None)
        out["p10"] = np.minimum(out["p10"], out["mean"])
        out["p90"] = np.maximum(out["p90"], out["mean"])
        return out.reset_index(drop=True)

    def save(self, path=MODEL_PATH):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path=MODEL_PATH):
        with open(path, "rb") as f:
            return pickle.load(f)


def baseline_forecast(sales, as_of, horizon=MAX_HORIZON, window=28):
    hist = sales[sales.date <= as_of].sort_values("date").groupby("item_id").tail(window)
    stats = hist.groupby("item_id")["units"].agg(["mean", "std"]).fillna(0)
    rows = []
    for item_id, r in stats.iterrows():
        for d in next_dates(as_of, horizon):
            rows.append((item_id, d, r["mean"], max(r["mean"] - 1.2816 * r["std"], 0), r["mean"] + 1.2816 * r["std"]))
    return pd.DataFrame(rows, columns=["item_id", "date", "mean", "p10", "p90"])


def daily_sigma(fc):
    # p10 to p90 is about 2.563 standard deviations for a normal distribution
    return ((fc["p90"] - fc["p10"]) / 2.5631).clip(lower=0.05)


def metrics(actual, pred):
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    nz = actual > 0
    return {
        "rmse": round(float(np.sqrt(np.mean((actual - pred) ** 2))), 3),
        "mae": round(float(np.mean(np.abs(actual - pred))), 3),
        "wape": round(float(np.abs(actual - pred).sum() / max(actual.sum(), 1e-9)), 3),
        "mape_nonzero": round(float(np.mean(np.abs(actual[nz] - pred[nz]) / actual[nz])), 3) if nz.any() else math.nan,
    }


def backtest(sales, calendar, cutoff, horizon=MAX_HORIZON, rounds=300):
    actual = sales[(sales.date > cutoff) & (sales.date <= next_dates(cutoff, horizon)[-1])][["item_id", "date", "units"]]

    lgbm = Forecaster.train(sales, calendar, until=cutoff, rounds=rounds).predict(sales, calendar, cutoff, horizon)
    base = baseline_forecast(sales, cutoff, horizon)

    result = {"cutoff": cutoff, "horizon_days": horizon, "items": int(actual.item_id.nunique())}
    for name, fc in [("lightgbm", lgbm), ("moving_average_28d", base)]:
        merged = actual.merge(fc, on=["item_id", "date"])
        m = metrics(merged["units"], merged["mean"])
        m["p10_p90_coverage"] = round(float(((merged.units >= merged.p10) & (merged.units <= merged.p90)).mean()), 3)
        result[name] = m
    return result


def save_metrics(result, path="data/forecast_metrics.json"):
    Path(path).write_text(json.dumps(result, indent=2))
