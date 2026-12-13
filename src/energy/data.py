"""Download, verify and tidy the Our World in Data energy dataset.

The raw file has one row per country-year and ~130 columns. Everything
downstream works from a tidy frame with one row per country-year and, for each
of the eight sources in ``config.SOURCES``, its generation (TWh) and its share
of the country's electricity (percent).
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

import pandas as pd

from . import config

MIX_TOLERANCE = 0.02  # sources must add up to total generation within 2 %


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_raw(path: Path = config.RAW_CSV, force: bool = False) -> Path:
    """Fetch the pinned OWID release once and check it against the known checksum."""
    if path.exists() and not force:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(delete=False, dir=path.parent, suffix=".part") as tmp:
        with urllib.request.urlopen(config.SOURCE_URL, timeout=120) as resp:
            shutil.copyfileobj(resp, tmp)
    tmp_path = Path(tmp.name)
    got = sha256(tmp_path)
    if got != config.SOURCE_SHA256:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(f"Checksum mismatch for {config.SOURCE_URL}: got {got}")
    tmp_path.replace(path)
    return path


def load_raw(path: Path = config.RAW_CSV, verify: bool = True) -> pd.DataFrame:
    if not path.exists():
        download_raw(path)
    if verify and sha256(path) != config.SOURCE_SHA256:
        raise ValueError(f"{path} does not match the pinned OWID release; re-download it.")
    return pd.read_csv(path)


def is_country(raw: pd.DataFrame) -> pd.Series:
    """True for sovereign countries/territories, False for regions and income groups."""
    iso = raw["iso_code"].fillna("")
    return ((iso.str.len() == 3) & ~iso.str.startswith("OWID")) | raw["country"].isin(
        config.EXTRA_COUNTRIES
    )


def tidy_mix(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per entity-year with TWh and % share for each source.

    A missing source column means that source produced nothing, so it is filled
    with 0. Rows where the sources do not add up to total generation are
    flagged ``mix_complete == False`` rather than silently kept.
    """
    out = raw[["country", "iso_code", "year", "population"]].copy()
    gen = raw["electricity_generation_twh"]
    out["generation_twh"] = gen
    for src in config.SOURCES:
        out[f"{src.key}_twh"] = raw[list(src.columns)].fillna(0).sum(axis=1)

    twh_cols = [f"{k}_twh" for k in config.SOURCE_KEYS]
    total = out[twh_cols].sum(axis=1)
    out = out[gen.notna() & (gen > 0)].copy()
    total = total.loc[out.index]
    out["mix_complete"] = (total / out["generation_twh"] - 1).abs() <= MIX_TOLERANCE

    for key in config.SOURCE_KEYS:
        out[f"{key}_share"] = out[f"{key}_twh"] / out["generation_twh"] * 100
    out["fossil_share"] = out[[f"{k}_share" for k in config.FOSSIL_KEYS]].sum(axis=1)
    out["clean_share"] = out[[f"{k}_share" for k in config.CLEAN_KEYS]].sum(axis=1)
    out["wind_solar_share"] = out["wind_share"] + out["solar_share"]
    out["carbon_intensity"] = raw.loc[out.index, "electricity_carbon_intensity_gco2eq_per_kwh"]
    return out.reset_index(drop=True)


def country_panel(raw: pd.DataFrame) -> pd.DataFrame:
    """Tidy mix for countries only, keeping rows whose sources add up."""
    tidy = tidy_mix(raw[is_country(raw)])
    return tidy[tidy["mix_complete"]].drop(columns="mix_complete").reset_index(drop=True)


def world_series(raw: pd.DataFrame) -> pd.DataFrame:
    tidy = tidy_mix(raw[raw["country"] == "World"])
    return tidy.drop(columns="mix_complete").set_index("year").sort_index()


def analysis_universe(
    panel: pd.DataFrame,
    start: int = config.START_YEAR,
    end: int = config.END_YEAR,
    min_twh: float = config.MIN_GENERATION_TWH,
) -> list[str]:
    """Countries with at least ``min_twh`` of generation in ``end`` and every year start..end."""
    window = panel[panel["year"].between(start, end)]
    years_present = window.groupby("country")["year"].nunique()
    full = years_present[years_present == end - start + 1].index
    big = panel[(panel["year"] == end) & (panel["generation_twh"] >= min_twh)]["country"]
    return sorted(set(full) & set(big))


def wide(panel: pd.DataFrame, value: str) -> pd.DataFrame:
    """Pivot to years x countries for one column."""
    return panel.pivot(index="year", columns="country", values=value).sort_index()


def coverage_summary(raw: pd.DataFrame) -> dict:
    countries = raw[is_country(raw)]
    has_gen = countries[countries["electricity_generation_twh"].notna()]
    per_year = has_gen.groupby("year")["country"].nunique()
    return {
        "rows": int(len(raw)),
        "countries": int(countries["country"].nunique()),
        "countries_with_generation_2024": int(per_year.get(2024, 0)),
        "countries_with_generation_2025": int(per_year.get(2025, 0)),
        "first_year": int(raw["year"].min()),
        "last_year": int(raw["year"].max()),
        "sha256": config.SOURCE_SHA256,
        "source_url": config.SOURCE_URL,
    }


__all__ = [
    "analysis_universe",
    "country_panel",
    "coverage_summary",
    "download_raw",
    "is_country",
    "load_raw",
    "sha256",
    "tidy_mix",
    "wide",
    "world_series",
]
