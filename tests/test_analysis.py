import numpy as np
import pandas as pd
import pytest

from energy import analysis, clustering, config


def _panel(country: str, fossil_by_year: dict[int, float]) -> pd.DataFrame:
    rows = []
    for year, fossil in fossil_by_year.items():
        row = {"country": country, "year": year, "generation_twh": 100.0, "fossil_share": fossil}
        for k in config.SOURCE_KEYS:
            row[f"{k}_share"] = 0.0
        row["coal_share"] = fossil
        row["solar_share"] = 100 - fossil
        rows.append(row)
    return pd.DataFrame(rows)


def test_trend_recovers_slope():
    s = pd.Series([10.0, 8.0, 6.0, 4.0], index=[2020, 2021, 2022, 2023])
    slope, r2 = analysis.trend(s)
    assert slope == pytest.approx(-2)
    assert r2 == pytest.approx(1)


def test_fossil_trends_ranks_fastest_decline_first():
    panel = pd.concat(
        [
            _panel("Slow", {2020: 50, 2021: 49, 2022: 48}),
            _panel("Fast", {2020: 80, 2021: 70, 2022: 60}),
        ]
    )
    out = analysis.fossil_trends(panel, ["Slow", "Fast"], start=2020, end=2022)
    assert list(out["country"]) == ["Fast", "Slow"]
    assert out.iloc[0]["change_pp"] == pytest.approx(-20)


def test_source_contributions_sum_to_zero():
    panel = _panel("A", {2020: 70, 2024: 40})
    out = analysis.source_contributions(panel, ["A"], start=2020, end=2024)
    assert out.loc["A"].sum() == pytest.approx(0)
    assert out.at["A", "solar"] == pytest.approx(30)


def test_nuclear_decomposition_identity():
    world = pd.DataFrame(
        {"nuclear_twh": [100.0, 120.0], "generation_twh": [500.0, 1200.0]}, index=[2000, 2020]
    )
    d = analysis.nuclear_share_decomposition(world)
    assert d["peak_year"] == 2000
    total = np.log(d["share_last"] / d["share_peak"])
    assert d["log_change_from_nuclear_output"] + d["log_change_from_total_growth"] == pytest.approx(total)
    assert d["share_if_total_frozen"] == pytest.approx(24)   # 120 / 500
    assert d["share_if_nuclear_frozen"] == pytest.approx(100 / 1200 * 100)


def test_archetype_names():
    c = pd.Series(0.0, index=list(config.SOURCE_KEYS))
    assert clustering.name_centroid(c.copy().where(c.index != "hydro", 80)) == "Hydro-led"
    mix = c.copy()
    mix[["nuclear", "wind", "gas", "solar"]] = [40, 25, 20, 15]
    assert clustering.name_centroid(mix) == "Diversified: Nuclear, Wind, Gas"


def test_clustering_separates_obvious_groups():
    rng = np.random.default_rng(0)
    rows, names = [], []
    for group, key in enumerate(["coal", "hydro", "gas"]):
        for i in range(10):
            r = pd.Series(0.0, index=list(config.SOURCE_KEYS))
            r[key] = 90 + rng.normal(0, 1)
            r["solar"] = 100 - r[key]
            rows.append(r)
            names.append(f"{key}{i}")
    X = pd.DataFrame(rows, index=names)
    res = clustering.fit_archetypes(X, k=3)
    assert res.labels.groupby(res.labels.index.str[:-1]).nunique().eq(1).all()
    assert set(res.centroids.index) == {"Coal-led", "Hydro-led", "Gas-led"}
