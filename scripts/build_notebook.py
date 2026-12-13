"""Write and execute notebooks/energy_transition.ipynb.

    python scripts/build_notebook.py

The notebook walks through the same analysis as run_pipeline.py, one question
at a time, using the code in src/energy. Run run_pipeline.py first so the
figures it displays exist.
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "energy_transition.ipynb"

md = nbformat.v4.new_markdown_cell
code = nbformat.v4.new_code_cell

cells = [
    md("""# Energy transition: who is leaving fossil power, what replaces it, where it goes next

Data: Our World in Data energy dataset (2026-09-10 release), the same source as the nuclear-power visual.
Code lives in `src/energy/`; this notebook calls it step by step. `scripts/run_pipeline.py` runs the same
steps end to end and writes `reports/REPORT.md`.

**Questions**
1. Which countries are cutting fossil power fastest?
2. What replaced it?
3. Why did nuclear's share of world electricity halve?
4. What kinds of power grid exist?
5. Where is clean-power share heading by 2035, and which forecasting method should we trust?"""),
    code("""import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from IPython.display import Image, display

from energy import analysis, clustering, config, data, forecast

pd.set_option("display.precision", 1)
FIG = config.FIGURES_DIR"""),
    md("## Load and check the data"),
    code("""raw = data.load_raw()          # verifies the SHA-256 against the pinned release
panel = data.country_panel(raw)  # countries only, sources checked to add up to total generation
world = data.world_series(raw)
universe = data.analysis_universe(panel)

print(raw.shape)
print(data.coverage_summary(raw))
print(f"{len(universe)} countries with >= {config.MIN_GENERATION_TWH:.0f} TWh and a full "
      f"{config.START_YEAR}-{config.END_YEAR} record")"""),
    code("""# How many countries report electricity data each year: 2025 is still partial,
# which is why country comparisons stop at 2024.
countries = raw[data.is_country(raw) & raw["electricity_generation_twh"].notna()]
countries.groupby("year")["country"].nunique().loc[2015:]"""),
    code("""panel[panel["year"] == config.END_YEAR][["generation_twh", "fossil_share", "clean_share",
                                         "wind_solar_share", "carbon_intensity"]].describe()"""),
    code("""display(Image(FIG / "01_world_mix.png", width=850))
analysis.world_headlines(world)"""),
    md("""## 1. Who is cutting fossil power fastest?

Ranking uses the OLS slope across all years 2014–2024 rather than the two endpoints, so a single drought
year or reactor outage at either end can't decide the order."""),
    code("""trends = analysis.fossil_trends(panel, universe)
display(Image(FIG / "02_fastest_fossil_decline.png", width=700))
trends.head(15)"""),
    code("""# Where fossil share rose
trends.sort_values("slope_pp_per_year", ascending=False).head(5)"""),
    md("## 2. What replaced it?"),
    code("""contrib = analysis.source_contributions(panel, list(trends.head(15)["country"]))
display(Image(FIG / "03_what_replaced_fossil.png", width=850))
contrib.rename(columns=clustering.LABELS)"""),
    code("""# Across every country in the universe: which clean source gained the most share?
all_contrib = analysis.source_contributions(panel, universe)
all_contrib[list(config.CLEAN_KEYS)].idxmax(axis=1).map(clustering.LABELS).value_counts()"""),
    code("""# World: how the growth in generation since 2015 split across sources (TWh)
analysis.world_growth_by_source(world, 2015, int(world.index.max())).rename(clustering.LABELS).sort_values()"""),
    md("""## 3. Nuclear: a smaller share, not less power

share = nuclear / total, so the change in log share splits exactly into a nuclear-output term and a
total-growth term."""),
    code("""nuc = analysis.nuclear_share_decomposition(world)
display(Image(FIG / "04_nuclear_share.png", width=900))
pd.Series(nuc)"""),
    code("""analysis.nuclear_country_changes(panel).head(5), analysis.nuclear_country_changes(panel).tail(5)"""),
    md("""## 4. Kinds of power grid

k-means on the eight source shares in 2024. Shares are left unscaled: they are parts of the same whole,
so ten points of coal and ten points of solar should count the same."""),
    code("""X = clustering.mix_matrix(panel, universe)
arche = clustering.fit_archetypes(X)
print("silhouette by k:", arche.silhouette.round(3).to_dict())
display(Image(FIG / "05_grid_archetypes.png", width=850))
arche.centroids.rename(columns=clustering.LABELS)"""),
    code("""arche.labels.sort_values().groupby(arche.labels.sort_values()).apply(lambda s: ", ".join(s.index[:12]))"""),
    md("""## 5. Where is clean power heading?

Four methods, one rolling-origin backtest (origins 2008–2018, every country in the universe). The global
gradient-boosting model is retrained at each origin on data up to that origin only."""),
    code("""frames = forecast.entity_frames(panel, universe)
bt = forecast.backtest(frames)
mae = forecast.score(bt)
best = forecast.best_model(mae)
print("best:", best)
display(Image(FIG / "06_forecast_backtest.png", width=750))
pd.DataFrame({"mean abs error": mae.mean(), "bias": forecast.bias(bt)})"""),
    code("""table = forecast.training_table(frames)
imp = forecast.importance(table)
display(Image(FIG / "08_model_inputs.png", width=750))
imp.rename(forecast.FEATURE_LABELS)"""),
    code("""gm = forecast.GlobalModel().fit(table)
q = forecast.error_quantiles(bt, best)
focus = {"World": world[forecast.VARS], **{c: frames[c] for c in ["China", "United States", "India"]}}
display(Image(FIG / "07_clean_share_forecast.png", width=900))
pd.DataFrame({k: forecast.forecast(f, best, q, gm).loc[config.FORECAST_TO] for k, f in focus.items()}).T"""),
    md("""## Caveats

- These forecasts extrapolate patterns; they know nothing about policy, prices or plants under construction.
- The 80% band uses errors pooled across all countries, so it is wide for a smooth aggregate like World.
- A falling fossil share is not always a clean build-out: Venezuela's generation fell 30% over the decade."""),
]

nb = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
OUT.parent.mkdir(parents=True, exist_ok=True)
NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(OUT.parent)}}).execute()
nbformat.write(nb, OUT)
print(f"wrote {OUT}")
