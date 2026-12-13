import numpy as np
import pytest

from energy import config, data


def test_is_country_keeps_countries_and_kosovo(raw_small):
    kept = set(raw_small.loc[data.is_country(raw_small), "country"])
    assert kept == {"Aland", "Bland", "Cland", "Kosovo"}


def test_shares_add_to_100_and_sources_fold(raw_small):
    tidy = data.tidy_mix(raw_small).set_index("country")
    shares = tidy[[f"{k}_share" for k in config.SOURCE_KEYS]]
    complete = tidy["mix_complete"]
    assert np.allclose(shares[complete].sum(axis=1), 100)
    assert tidy.at["Aland", "fossil_share"] == pytest.approx(60)
    assert tidy.at["Aland", "clean_share"] == pytest.approx(40)
    assert tidy.at["Bland", "other_renewables_share"] == pytest.approx(50)


def test_incomplete_mix_is_dropped_from_panel(raw_small):
    assert not data.tidy_mix(raw_small).set_index("country").at["Cland", "mix_complete"]
    assert "Cland" not in set(data.country_panel(raw_small)["country"])


def test_universe_requires_full_window_and_size(raw_small):
    panel = data.country_panel(raw_small)
    assert data.analysis_universe(panel, start=2020, end=2020, min_twh=10) == ["Aland", "Bland"]


# ── Checks against the real file ────────────────────────────────────────────

def test_real_file_matches_pinned_release(real_raw):
    assert data.sha256(config.RAW_CSV) == config.SOURCE_SHA256


def test_real_world_fossil_share_matches_owid(real_raw):
    world = data.world_series(real_raw)
    owid = real_raw[real_raw["country"] == "World"].set_index("year")["fossil_fuels_electricity_share_pct"]
    both = world["fossil_share"].to_frame().join(owid).dropna()
    assert np.allclose(both["fossil_share"], both["fossil_fuels_electricity_share_pct"], atol=1e-3)


def test_real_universe_is_sizeable(real_raw):
    panel = data.country_panel(real_raw)
    universe = data.analysis_universe(panel)
    assert len(universe) > 80
    assert {"China", "United States", "India", "Germany"} <= set(universe)
