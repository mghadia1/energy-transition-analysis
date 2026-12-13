"""Paths, analysis windows and the fixed list of electricity sources."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "raw" / "owid_energy.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Same release your nuclear-power draft used, so numbers line up across projects.
SOURCE_URL = (
    "https://catalog.ourworldindata.org/garden/energy/2026-09-10/owid_energy/owid_energy.csv"
)
SOURCE_SHA256 = "238177564d56b21fd40caaf9572ad8f8382421899462c68952294fcce4f2eea9"

# 2025 is only reported for ~90 countries in this release; 2024 covers ~195.
# Cross-country comparisons therefore end in 2024. World-level series run to 2025.
START_YEAR = 2014
END_YEAR = 2024
TRAIN_FROM = 2000          # first year used by the forecasting models
FORECAST_TO = 2035
MIN_GENERATION_TWH = 10.0  # keeps tiny grids (where one plant swings the mix) out of rankings

# Territories OWID lists without an ISO code but that are countries in their own right.
EXTRA_COUNTRIES = {"Kosovo"}


@dataclass(frozen=True)
class Source:
    key: str
    label: str
    columns: tuple[str, ...]   # OWID *_electricity_twh columns summed into this source
    fossil: bool
    color: str                 # light-mode categorical colour


# Order matters: it is the stacking order in every chart, and the colour
# assignment was checked for colour-blind separation between neighbours in it.
SOURCES: tuple[Source, ...] = (
    Source("coal", "Coal", ("coal_electricity_twh",), True, "#ec4647"),
    Source("gas", "Gas", ("gas_electricity_twh",), True, "#00b894"),
    Source("oil", "Oil", ("oil_electricity_twh",), True, "#f47230"),
    Source("nuclear", "Nuclear", ("nuclear_electricity_twh",), False, "#6a4ce2"),
    Source("hydro", "Hydro", ("hydro_electricity_twh",), False, "#008a17"),
    Source("wind", "Wind", ("wind_electricity_twh",), False, "#257de0"),
    Source("solar", "Solar", ("solar_electricity_twh",), False, "#f2a600"),
    Source(
        "other_renewables",
        "Bioenergy & other",
        ("bioenergy_electricity_twh", "other_renewables_excluding_bioenergy_electricity_twh"),
        False,
        "#ee7fac",
    ),
)
SOURCE_KEYS = tuple(s.key for s in SOURCES)
FOSSIL_KEYS = tuple(s.key for s in SOURCES if s.fossil)
CLEAN_KEYS = tuple(s.key for s in SOURCES if not s.fossil)
