import pandas as pd

from stocksense import forecast


def test_lag_features_do_not_leak(sample_data):
    _, sales, calendar = sample_data
    df = forecast.add_features(sales, calendar)
    one = df[df.item_id == df.item_id.iloc[0]].reset_index(drop=True)
    assert one.loc[30, "lag_14"] == one.loc[16, "units"]
    assert one.loc[60, "rmean_7"] == one.loc[40:46, "units"].mean()


def test_lightgbm_predicts_horizon(sample_data):
    _, sales, calendar = sample_data
    as_of = sales.date.max()
    model = forecast.Forecaster.train(sales, calendar, rounds=30)
    fc = model.predict(sales, calendar, as_of, horizon=7)
    assert len(fc) == sales.item_id.nunique() * 7
    assert (fc["mean"] >= 0).all()
    assert (fc.p10 <= fc["mean"]).all() and (fc["mean"] <= fc.p90).all()
    assert fc.date.min() > as_of


def test_baseline_is_recent_average(sample_data):
    _, sales, _ = sample_data
    as_of = sales.date.max()
    fc = forecast.baseline_forecast(sales, as_of, horizon=3)
    item = sales.item_id.iloc[0]
    expected = sales[sales.item_id == item].sort_values("date").tail(28).units.mean()
    assert fc[fc.item_id == item]["mean"].iloc[0] == expected


def test_backtest_reports_both_models(sample_data):
    _, sales, calendar = sample_data
    cutoff = (pd.Timestamp(sales.date.max()) - pd.Timedelta(days=14)).strftime("%Y-%m-%d")
    res = forecast.backtest(sales, calendar, cutoff, rounds=30)
    for name in ("lightgbm", "moving_average_28d"):
        assert {"rmse", "mae", "wape", "mape_nonzero", "p10_p90_coverage"} <= set(res[name])
