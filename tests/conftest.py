import numpy as np
import pandas as pd
import pytest

from energy import config


def make_raw(rows: list[dict]) -> pd.DataFrame:
    """Minimal OWID-shaped frame: every source column present, missing values as NaN."""
    cols = {"country", "iso_code", "year", "population", "electricity_generation_twh",
            "electricity_carbon_intensity_gco2eq_per_kwh"}
    for s in config.SOURCES:
        cols.update(s.columns)
    df = pd.DataFrame(rows)
    for c in cols:
        if c not in df:
            df[c] = np.nan
    return df


@pytest.fixture
def raw_small() -> pd.DataFrame:
    return make_raw(
        [
            # A country with coal + wind, adding up to its total.
            {"country": "Aland", "iso_code": "ALA", "year": 2020, "electricity_generation_twh": 100.0,
             "coal_electricity_twh": 60.0, "wind_electricity_twh": 40.0},
            # Bioenergy and "other renewables" fold into one source.
            {"country": "Bland", "iso_code": "BLA", "year": 2020, "electricity_generation_twh": 50.0,
             "gas_electricity_twh": 25.0, "bioenergy_electricity_twh": 15.0,
             "other_renewables_excluding_bioenergy_electricity_twh": 10.0},
            # Sources do not add up: should be flagged, not kept.
            {"country": "Cland", "iso_code": "CLA", "year": 2020, "electricity_generation_twh": 100.0,
             "coal_electricity_twh": 50.0},
            # Aggregates and income groups are not countries.
            {"country": "World", "iso_code": "OWID_WRL", "year": 2020, "electricity_generation_twh": 150.0,
             "coal_electricity_twh": 60.0, "gas_electricity_twh": 25.0, "wind_electricity_twh": 40.0,
             "bioenergy_electricity_twh": 25.0},
            {"country": "High-income countries", "iso_code": None, "year": 2020,
             "electricity_generation_twh": 10.0, "coal_electricity_twh": 10.0},
            {"country": "Kosovo", "iso_code": None, "year": 2020, "electricity_generation_twh": 6.0,
             "coal_electricity_twh": 6.0},
        ]
    )


@pytest.fixture(scope="session")
def real_raw():
    if not config.RAW_CSV.exists():
        pytest.skip("raw OWID file not downloaded; run scripts/run_pipeline.py first")
    from energy import data

    return data.load_raw()
