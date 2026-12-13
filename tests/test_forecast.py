import numpy as np
import pandas as pd
import pytest

from energy import config, forecast


def _frame(clean: dict[int, float]) -> pd.DataFrame:
    years = sorted(clean)
    f = pd.DataFrame(index=pd.Index(years, name="year"))
    f["clean_share"] = [clean[y] for y in years]
    f["wind_solar_share"] = f["clean_share"] / 2
    f["hydro_share"] = f["clean_share"] / 2
    f["nuclear_share"] = 0.0
    f["coal_share"] = 100 - f["clean_share"]
    f["generation_twh"] = 100.0
    return f


def test_local_models_on_a_straight_line():
    y = pd.Series(np.arange(10, 30, 2, dtype=float), index=range(2010, 2020))
    assert forecast.naive(y, 3).tolist() == [28, 28, 28]
    assert forecast.linear(y, 2) == pytest.approx([30, 32])


def test_contiguous_tail_drops_years_before_a_gap():
    y = pd.Series([1.0, 2.0, 3.0, 4.0], index=[2000, 2001, 2005, 2006])
    assert forecast.contiguous_tail(y).index.tolist() == [2005, 2006]


def test_training_table_target_is_future_change():
    frames = {"A": _frame({y: float(y - 2000) for y in range(2000, 2012)})}
    table = forecast.training_table(frames, max_horizon=3)
    row = table[(table["t"] == 2005) & (table["horizon"] == 3)].iloc[0]
    assert row["target"] == pytest.approx(3)
    assert row["d5"] == pytest.approx(1)


def test_backtest_never_scores_training_years():
    rng = np.random.default_rng(1)
    frames = {
        f"C{i}": _frame({y: float(np.clip(20 + (y - 2000) * rng.uniform(0, 2), 0, 100)) for y in range(2000, 2025)})
        for i in range(12)
    }
    bt = forecast.backtest(frames, origins=(2012, 2016))
    assert (bt["year"] > bt["origin"]).all()
    assert (bt["horizon"] == bt["year"] - bt["origin"]).all()
    assert set(bt["model"]) == set(forecast.MODEL_ORDER)
    # every model scored on exactly the same cells
    assert bt.groupby("model").size().nunique() == 1


def test_forecast_band_contains_point_and_stays_in_range():
    frame = _frame({y: 20 + 2.0 * (y - 2000) for y in range(2000, 2025)})
    q = pd.DataFrame({0.1: [-2.0, -3.0], 0.9: [2.0, 3.0]}, index=pd.Index([1, 2], name="horizon"))
    out = forecast.forecast(frame, "linear", q, to_year=2030)
    assert out.index.tolist() == list(range(2025, 2031))
    assert (out["low"] <= out["point"]).all() and (out["point"] <= out["high"]).all()
    assert out.values.min() >= 0 and out.values.max() <= 100
    assert out["point"].iloc[-1] == pytest.approx(80)


def test_constants_are_consistent():
    assert config.START_YEAR < config.END_YEAR < config.FORECAST_TO
    assert len(config.SOURCE_KEYS) == len(set(config.SOURCE_KEYS)) == 8
