"""Descriptive analysis: who is leaving fossil power fastest and what replaced it."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def _series(panel: pd.DataFrame, country: str, column: str, start: int, end: int) -> pd.Series:
    rows = panel[(panel["country"] == country) & panel["year"].between(start, end)]
    return rows.set_index("year")[column].sort_index()


def trend(series: pd.Series) -> tuple[float, float]:
    """OLS slope (units per year) and R² of a yearly series."""
    x = series.index.to_numpy(dtype=float)
    y = series.to_numpy(dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    ss_tot = ((y - y.mean()) ** 2).sum()
    r2 = 1 - (resid**2).sum() / ss_tot if ss_tot > 0 else float("nan")
    return float(slope), float(r2)


def fossil_trends(
    panel: pd.DataFrame,
    countries: list[str],
    start: int = config.START_YEAR,
    end: int = config.END_YEAR,
) -> pd.DataFrame:
    """Per-country change in fossil share over the window.

    The ranking uses the OLS slope across every year, not just the two
    endpoints, so one unusual year (a drought, a reactor outage) at either end
    cannot decide a country's place.
    """
    rows = []
    for country in countries:
        fossil = _series(panel, country, "fossil_share", start, end)
        slope, r2 = trend(fossil)
        gen = _series(panel, country, "generation_twh", start, end)
        rows.append(
            {
                "country": country,
                "fossil_start": fossil.iloc[0],
                "fossil_end": fossil.iloc[-1],
                "change_pp": fossil.iloc[-1] - fossil.iloc[0],
                "slope_pp_per_year": slope,
                "r2": r2,
                "generation_twh_end": gen.iloc[-1],
                "generation_growth_pct": (gen.iloc[-1] / gen.iloc[0] - 1) * 100,
            }
        )
    return pd.DataFrame(rows).sort_values("slope_pp_per_year").reset_index(drop=True)


def source_contributions(
    panel: pd.DataFrame,
    countries: list[str],
    start: int = config.START_YEAR,
    end: int = config.END_YEAR,
) -> pd.DataFrame:
    """Change in each source's share (percentage points), start to end.

    Rows sum to zero: whatever fossil lost, some clean source gained.
    """
    cols = [f"{k}_share" for k in config.SOURCE_KEYS]
    sub = panel[panel["country"].isin(countries) & panel["year"].isin([start, end])]
    pivot = sub.pivot(index="country", columns="year", values=cols)
    delta = pd.DataFrame(
        {k: pivot[(f"{k}_share", end)] - pivot[(f"{k}_share", start)] for k in config.SOURCE_KEYS}
    )
    return delta.loc[countries]


def world_headlines(world: pd.DataFrame, base_year: int = 2015) -> dict:
    last = int(world.index.max())
    b, l = world.loc[base_year], world.loc[last]
    return {
        "base_year": base_year,
        "last_year": last,
        "fossil_share_base": b["fossil_share"],
        "fossil_share_last": l["fossil_share"],
        "wind_solar_share_base": b["wind_solar_share"],
        "wind_solar_share_last": l["wind_solar_share"],
        "clean_share_base": b["clean_share"],
        "clean_share_last": l["clean_share"],
        "generation_twh_base": b["generation_twh"],
        "generation_twh_last": l["generation_twh"],
        "carbon_intensity_base": b["carbon_intensity"],
        "carbon_intensity_last": l["carbon_intensity"],
    }


def world_growth_by_source(world: pd.DataFrame, start: int, end: int) -> pd.Series:
    """How the change in world generation (TWh) between two years splits across sources."""
    cols = [f"{k}_twh" for k in config.SOURCE_KEYS]
    delta = world.loc[end, cols] - world.loc[start, cols]
    delta.index = list(config.SOURCE_KEYS)
    return delta.astype(float)


def nuclear_share_decomposition(world: pd.DataFrame) -> dict:
    """Why world nuclear share fell from its peak: less nuclear, or more of everything else?

    share = N / T, so ln(share) changes by ln(N1/N0) - ln(T1/T0). The two
    counterfactual shares make the split concrete: hold one term at its peak
    value and see what the share would be today.
    """
    share = world["nuclear_twh"] / world["generation_twh"] * 100
    peak = int(share.idxmax())
    last = int(world.index.max())
    n0, n1 = world.loc[peak, "nuclear_twh"], world.loc[last, "nuclear_twh"]
    t0, t1 = world.loc[peak, "generation_twh"], world.loc[last, "generation_twh"]
    numerator = np.log(n1 / n0)
    denominator = -np.log(t1 / t0)
    return {
        "peak_year": peak,
        "last_year": last,
        "share_peak": share.loc[peak],
        "share_last": share.loc[last],
        "nuclear_twh_peak": n0,
        "nuclear_twh_last": n1,
        "total_twh_peak": t0,
        "total_twh_last": t1,
        "nuclear_growth_pct": (n1 / n0 - 1) * 100,
        "total_growth_pct": (t1 / t0 - 1) * 100,
        "share_if_total_frozen": n1 / t0 * 100,
        "share_if_nuclear_frozen": n0 / t1 * 100,
        "log_change_from_nuclear_output": numerator,
        "log_change_from_total_growth": denominator,
    }


def nuclear_country_changes(
    panel: pd.DataFrame, start: int = config.START_YEAR, end: int = config.END_YEAR
) -> pd.DataFrame:
    sub = panel[panel["year"].isin([start, end])].pivot(
        index="country", columns="year", values="nuclear_twh"
    )
    sub = sub.dropna()
    sub = sub[(sub[start] > 0) | (sub[end] > 0)]
    out = pd.DataFrame(
        {"nuclear_twh_start": sub[start], "nuclear_twh_end": sub[end], "change_twh": sub[end] - sub[start]}
    )
    return out.sort_values("change_twh", ascending=False)
