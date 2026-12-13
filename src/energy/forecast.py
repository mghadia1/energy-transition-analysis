"""Forecast clean-power share (nuclear + renewables, % of electricity) to 2035.

Four methods compete in the same rolling-origin backtest:

* naive   - next years look like the last observed year
* linear  - straight-line trend through the last 10 observed years
* damped  - Holt's linear trend with damping (statsmodels): the trend flattens
            the further ahead it projects
* global  - one gradient-boosted model trained on every country at once. It
            predicts the h-year change in clean share from where a country is
            now (its clean, wind+solar, hydro, nuclear and coal shares) and how
            it has been moving (1/3/5-year changes, demand growth). Because it
            sees 100+ countries, it can learn that wind/solar build-outs tend to
            keep going while hydro-driven swings tend to reverse - something a
            per-country trend line cannot know.

The winner is the method with the lowest mean absolute error averaged over
horizons 1-10 years. Its prediction band comes from the same backtest: the
10th-90th percentile of its own past errors at each horizon.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from . import config

# ── Inputs ──────────────────────────────────────────────────────────────────

VARS = ["clean_share", "wind_solar_share", "hydro_share", "nuclear_share", "coal_share", "generation_twh"]


def entity_frames(panel: pd.DataFrame, countries: list[str]) -> dict[str, pd.DataFrame]:
    """country -> years x VARS frame."""
    sub = panel[panel["country"].isin(countries)]
    return {c: g.set_index("year")[VARS].sort_index() for c, g in sub.groupby("country")}


def contiguous_tail(y: pd.Series) -> pd.Series:
    """The longest run of consecutive years that ends at the last observation."""
    y = y.dropna()
    years = y.index.to_numpy()
    breaks = np.where(np.diff(years) != 1)[0]
    return y.iloc[breaks[-1] + 1 :] if len(breaks) else y


def _clip(a) -> np.ndarray:
    return np.clip(np.asarray(a, dtype=float), 0, 100)


# ── Local (per-series) models ───────────────────────────────────────────────

def naive(y: pd.Series, h: int) -> np.ndarray:
    return np.repeat(float(y.iloc[-1]), h)


def linear(y: pd.Series, h: int, window: int = 10) -> np.ndarray:
    tail = y.iloc[-window:]
    x = tail.index.to_numpy(dtype=float)
    slope, intercept = np.polyfit(x, tail.to_numpy(dtype=float), 1)
    return slope * (x[-1] + np.arange(1, h + 1)) + intercept


def damped(y: pd.Series, h: int) -> np.ndarray:
    if y.nunique() <= 1:
        return naive(y, h)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fit = ExponentialSmoothing(
                y.to_numpy(dtype=float), trend="add", damped_trend=True, initialization_method="estimated"
            ).fit()
            return np.asarray(fit.forecast(h), dtype=float)
        except Exception:  # optimiser failures on very short or flat series
            return linear(y, h)


LOCAL_MODELS: dict[str, Callable[[pd.Series, int], np.ndarray]] = {
    "naive": naive,
    "linear": linear,
    "damped": damped,
}
MODEL_NAMES = {
    "naive": "Naive (last value)",
    "linear": "Linear trend",
    "damped": "Damped trend",
    "global": "Global gradient boosting",
}
MODEL_ORDER = ["naive", "linear", "damped", "global"]


# ── Global model ────────────────────────────────────────────────────────────

FEATURES = ["horizon", "clean", "d1", "d3", "d5", "ws", "ws_d5", "hydro", "nuclear", "coal", "gen_g5"]
FEATURE_LABELS = {
    "horizon": "Years ahead",
    "clean": "Clean share now",
    "d1": "Clean share, 1-yr change",
    "d3": "Clean share, 3-yr trend",
    "d5": "Clean share, 5-yr trend",
    "ws": "Wind + solar share now",
    "ws_d5": "Wind + solar, 5-yr trend",
    "hydro": "Hydro share now",
    "nuclear": "Nuclear share now",
    "coal": "Coal share now",
    "gen_g5": "Demand growth, 5 yrs",
}


def state_at(frame: pd.DataFrame, t: int) -> dict[str, float] | None:
    """Features describing an entity in year t (None if t itself is missing)."""
    if t not in frame.index or pd.isna(frame.at[t, "clean_share"]):
        return None

    def g(col: str, year: int) -> float:
        return frame.at[year, col] if year in frame.index else np.nan

    c = g("clean_share", t)
    return {
        "clean": c,
        "d1": c - g("clean_share", t - 1),
        "d3": (c - g("clean_share", t - 3)) / 3,
        "d5": (c - g("clean_share", t - 5)) / 5,
        "ws": g("wind_solar_share", t),
        "ws_d5": (g("wind_solar_share", t) - g("wind_solar_share", t - 5)) / 5,
        "hydro": g("hydro_share", t),
        "nuclear": g("nuclear_share", t),
        "coal": g("coal_share", t),
        "gen_g5": (g("generation_twh", t) / g("generation_twh", t - 5) - 1) * 100,
    }


def training_table(frames: dict[str, pd.DataFrame], max_horizon: int = 11) -> pd.DataFrame:
    """One row per (entity, year t, horizon h): features at t, target = clean(t+h) - clean(t)."""
    rows = []
    for name, frame in frames.items():
        clean = frame["clean_share"]
        for t in frame.index:
            if t < config.TRAIN_FROM:
                continue
            s = state_at(frame, t)
            if s is None:
                continue
            for h in range(1, max_horizon + 1):
                future = clean.get(t + h, np.nan)
                if pd.isna(future):
                    continue
                rows.append({"entity": name, "t": t, "horizon": h, "target": future - s["clean"], **s})
    return pd.DataFrame(rows)


class GlobalModel:
    def __init__(self, seed: int = 0):
        self.model = HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=40,
            l2_regularization=1.0,
            random_state=seed,
        )

    def fit(self, table: pd.DataFrame) -> "GlobalModel":
        self.model.fit(table[FEATURES], table["target"])
        return self

    def predict_path(self, frame: pd.DataFrame, origin: int, h: int) -> np.ndarray:
        state = state_at(frame, origin)
        X = pd.DataFrame([{**state, "horizon": step} for step in range(1, h + 1)])[FEATURES]
        return _clip(state["clean"] + self.model.predict(X))


def importance(table: pd.DataFrame, split_year: int = 2018, seed: int = 0) -> pd.Series:
    """Permutation importance on a time-based holdout (train: t+h <= split, test: later)."""
    end = table["t"] + table["horizon"]
    train, test = table[end <= split_year], table[(table["t"] <= split_year) & (end > split_year)]
    gm = GlobalModel(seed).fit(train)
    r = permutation_importance(
        gm.model, test[FEATURES], test["target"], scoring="neg_mean_absolute_error",
        n_repeats=10, random_state=seed,
    )
    return pd.Series(r.importances_mean, index=FEATURES).sort_values(ascending=False)


# ── Backtest ────────────────────────────────────────────────────────────────

def backtest(
    frames: dict[str, pd.DataFrame],
    origins: tuple[int, ...] = (2008, 2010, 2012, 2014, 2016, 2018),
    last_year: int = config.END_YEAR,
    min_train: int = 8,
) -> pd.DataFrame:
    """Rolling-origin evaluation. Every method is scored on the same (country, origin, year) cells.

    The global model for origin o is trained only on (t, h) pairs with t + h <= o,
    so it never sees a year it is later scored on.
    """
    table = training_table(frames)
    rows = []
    for origin in origins:
        known = table[table["t"] + table["horizon"] <= origin]
        gm = GlobalModel().fit(known)
        for country, frame in frames.items():
            full = frame["clean_share"].loc[config.TRAIN_FROM : last_year]
            train = contiguous_tail(full.loc[:origin])
            if len(train) < min_train or train.index[-1] != origin:
                continue
            test = full.loc[origin + 1 :].dropna()
            if test.empty:
                continue
            h = int(test.index.max() - origin)
            preds = {name: _clip(fn(train, h)) for name, fn in LOCAL_MODELS.items()}
            preds["global"] = gm.predict_path(frame, origin, h)
            for name, pred in preds.items():
                for year, actual in test.items():
                    p = pred[year - origin - 1]
                    rows.append(
                        {
                            "country": country,
                            "origin": origin,
                            "model": name,
                            "horizon": int(year - origin),
                            "year": int(year),
                            "actual": actual,
                            "pred": p,
                            "error": p - actual,
                        }
                    )
    return pd.DataFrame(rows)


def score(bt: pd.DataFrame, max_horizon: int = 10) -> pd.DataFrame:
    """MAE per horizon (rows) and model (columns)."""
    sub = bt[bt["horizon"] <= max_horizon]
    return sub.assign(abs_error=sub["error"].abs()).pivot_table(
        index="horizon", columns="model", values="abs_error", aggfunc="mean"
    )[MODEL_ORDER]


def bias(bt: pd.DataFrame, max_horizon: int = 10) -> pd.Series:
    """Mean signed error (negative = forecasts came in too low)."""
    return bt[bt["horizon"] <= max_horizon].groupby("model")["error"].mean()[MODEL_ORDER]


def best_model(mae: pd.DataFrame) -> str:
    return str(mae.mean().idxmin())


def error_quantiles(bt: pd.DataFrame, model: str, lo: float = 0.1, hi: float = 0.9) -> pd.DataFrame:
    return bt[bt["model"] == model].groupby("horizon")["error"].quantile([lo, hi]).unstack()


# ── Final forecasts ─────────────────────────────────────────────────────────

def point_path(model: str, frame: pd.DataFrame, h: int, gm: GlobalModel | None = None) -> np.ndarray:
    y = contiguous_tail(frame["clean_share"].loc[config.TRAIN_FROM :])
    if model == "global":
        if gm is None:
            raise ValueError("global model needs a fitted GlobalModel")
        return gm.predict_path(frame, int(y.index[-1]), h)
    return _clip(LOCAL_MODELS[model](y, h))


def forecast(
    frame: pd.DataFrame,
    model: str,
    quantiles: pd.DataFrame,
    gm: GlobalModel | None = None,
    to_year: int = config.FORECAST_TO,
) -> pd.DataFrame:
    """Point forecast plus an 80 % band built from backtest errors.

    Horizons longer than any seen in the backtest reuse the longest one,
    widened by sqrt(h / h_max). That is an assumption, and the report says so.
    """
    last = int(contiguous_tail(frame["clean_share"]).index[-1])
    h = to_year - last
    if h <= 0:
        raise ValueError(f"Series already reaches {to_year}")
    point = point_path(model, frame, h, gm)
    h_max = int(quantiles.index.max())
    lows, highs = [], []
    for step in range(1, h + 1):
        q = quantiles.loc[min(step, h_max)]
        widen = np.sqrt(step / h_max) if step > h_max else 1.0
        # error = pred - actual, so actual = pred - error
        lows.append(point[step - 1] - q.iloc[1] * widen)
        highs.append(point[step - 1] - q.iloc[0] * widen)
    return pd.DataFrame(
        {"point": point, "low": _clip(lows), "high": _clip(highs)},
        index=pd.Index(range(last + 1, to_year + 1), name="year"),
    )
