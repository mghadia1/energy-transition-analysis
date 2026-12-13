"""Run the whole analysis: data -> tables -> figures -> reports/REPORT.md.

    python scripts/run_pipeline.py
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

# Import from src/ without relying on an editable install (macOS can hide the
# .pth file that `pip install -e .` writes, and Python 3.14 then ignores it).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from energy import analysis, clustering, config, data, forecast, plots  # noqa: E402

FOCUS = ["World", "China", "United States", "India", "Russia", "Japan", "Brazil", "Germany", "United Kingdom"]


def fmt(x: float, d: int = 1) -> str:
    return f"{x:,.{d}f}"


def md_table(df: pd.DataFrame, floatfmt: int = 1) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = [fmt(v, floatfmt) if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    plots.apply_style()
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # ── Data ────────────────────────────────────────────────────────────────
    raw = data.load_raw()
    panel = data.country_panel(raw)
    world = data.world_series(raw)
    universe = data.analysis_universe(panel)
    panel.to_csv(config.PROCESSED_DIR / "country_mix.csv", index=False)
    world.to_csv(config.PROCESSED_DIR / "world_mix.csv")
    coverage = data.coverage_summary(raw)
    print(f"{len(universe)} countries in the analysis universe")

    # ── Q1 / Q2: who is moving fastest, and what replaced fossil ───────────
    trends = analysis.fossil_trends(panel, universe)
    trends.to_csv(config.PROCESSED_DIR / "fossil_trends.csv", index=False)
    top15 = trends.head(15)
    contrib = analysis.source_contributions(panel, list(top15["country"]))
    contrib_all = analysis.source_contributions(panel, universe)
    headlines = analysis.world_headlines(world)
    growth = analysis.world_growth_by_source(world, 2015, headlines["last_year"])

    # ── Q3: nuclear ─────────────────────────────────────────────────────────
    nuc = analysis.nuclear_share_decomposition(world)
    nuc_changes = analysis.nuclear_country_changes(panel)

    # ── Q4: archetypes ──────────────────────────────────────────────────────
    X = clustering.mix_matrix(panel, universe)
    arche = clustering.fit_archetypes(X)
    gen_end = panel[panel["year"] == config.END_YEAR].set_index("country")["generation_twh"]
    arche.labels.to_csv(config.PROCESSED_DIR / "archetypes.csv")

    # ── Q5: forecast ────────────────────────────────────────────────────────
    frames = forecast.entity_frames(panel, universe)
    bt = forecast.backtest(frames)
    bt.to_csv(config.PROCESSED_DIR / "backtest.csv", index=False)
    mae = forecast.score(bt)
    bias = forecast.bias(bt)
    best = forecast.best_model(mae)
    q = forecast.error_quantiles(bt, best)
    table = forecast.training_table(frames)
    gm = forecast.GlobalModel().fit(table)
    imp = forecast.importance(table)
    focus_frames = {"World": world[forecast.VARS]}
    focus_frames.update({c: frames[c] for c in FOCUS[1:]})
    history = {k: forecast.contiguous_tail(f["clean_share"]) for k, f in focus_frames.items()}
    fc = {k: forecast.forecast(f, best, q, gm) for k, f in focus_frames.items()}
    world_h = config.FORECAST_TO - int(history["World"].index[-1])
    world_all_models = {
        m: float(forecast.point_path(m, focus_frames["World"], world_h, gm)[-1]) for m in forecast.MODEL_ORDER
    }

    # ── Figures ─────────────────────────────────────────────────────────────
    F = config.FIGURES_DIR
    plots.world_mix(world, F / "01_world_mix.png")
    plots.fossil_dumbbell(trends, F / "02_fastest_fossil_decline.png")
    lead_clean = contrib[list(config.CLEAN_KEYS)].idxmax(axis=1)
    n_ws = int(lead_clean.isin(["wind", "solar"]).sum())
    plots.replacement_bars(
        contrib,
        f"Wind or solar was the biggest clean gainer in {n_ws} of these {len(contrib)} countries",
        F / "03_what_replaced_fossil.png",
    )
    plots.nuclear_share(world, nuc, F / "04_nuclear_share.png")
    plots.archetype_bars(arche.centroids, arche.labels, gen_end, F / "05_grid_archetypes.png")
    plots.backtest_mae(mae, best, forecast.MODEL_NAMES, F / "06_forecast_backtest.png")
    plots.forecast_grid(history, fc, forecast.MODEL_NAMES[best].lower(), F / "07_clean_share_forecast.png")
    plots.importance_bars(imp, forecast.FEATURE_LABELS, F / "08_model_inputs.png")

    # ── Results JSON ────────────────────────────────────────────────────────
    falling = int((trends["slope_pp_per_year"] < 0).sum())
    clean_cols = list(config.CLEAN_KEYS)
    driver = contrib_all[clean_cols].clip(lower=0)
    main_driver = driver.idxmax(axis=1).map(clustering.LABELS).value_counts()
    results = {
        "generated": date.today().isoformat(),
        "coverage": coverage,
        "universe_size": len(universe),
        "window": [config.START_YEAR, config.END_YEAR],
        "countries_with_falling_fossil_share": falling,
        "world_headlines": headlines,
        "world_growth_by_source_twh": growth.round(1).to_dict(),
        "main_driver_counts": main_driver.to_dict(),
        "top_movers": trends.head(15).round(2).to_dict(orient="records"),
        "rising_fossil": trends.tail(5).round(2).to_dict(orient="records"),
        "nuclear": {k: (float(v) if not isinstance(v, int) else v) for k, v in nuc.items()},
        "archetypes": {
            "k": arche.k,
            "silhouette": arche.silhouette.round(3).to_dict(),
            "sizes": arche.sizes.to_dict(),
            "centroids": arche.centroids.round(1).to_dict(orient="index"),
        },
        "forecast": {
            "best_model": best,
            "mae_by_horizon": mae.round(2).to_dict(),
            "mae_mean": mae.mean().round(2).to_dict(),
            "bias": bias.round(2).to_dict(),
            "permutation_importance": imp.round(3).to_dict(),
            "n_backtest_points": int(len(bt[bt["model"] == best])),
            "clean_share_2035": {k: v.loc[config.FORECAST_TO].round(1).to_dict() for k, v in fc.items()},
            "world_2035_by_model": {k: round(v, 1) for k, v in world_all_models.items()},
        },
    }
    (config.REPORTS_DIR / "results.json").write_text(json.dumps(results, indent=2, default=float))

    # ── Report ──────────────────────────────────────────────────────────────
    h = headlines
    total_growth = growth.sum()
    ws_growth = growth["wind"] + growth["solar"]
    fossil_growth = growth[list(config.FOSSIL_KEYS)].sum()
    t5 = trends.head(5)
    risers = trends[trends["slope_pp_per_year"] > 0].sort_values("slope_pp_per_year", ascending=False).head(5)
    top_table = top15[["country", "fossil_start", "fossil_end", "slope_pp_per_year", "r2"]].rename(
        columns={
            "country": "Country",
            "fossil_start": f"Fossil % {config.START_YEAR}",
            "fossil_end": f"Fossil % {config.END_YEAR}",
            "slope_pp_per_year": "Trend (pts/yr)",
            "r2": "R²",
        }
    )
    top_table["R²"] = top_table["R²"].map(lambda v: f"{v:.2f}")
    top_table["Biggest gainer"] = [clustering.LABELS[contrib.loc[c].idxmax()] for c in top15["country"]]
    top_table["Generation change"] = [f"{v:+.0f}%" for v in top15["generation_growth_pct"]]
    shrinking = top15[top15["generation_growth_pct"] <= -25]
    fc_table = pd.DataFrame(
        {
            "Entity": list(fc),
            "Latest observed %": [float(history[k].iloc[-1]) for k in fc],
            "Latest year": [str(int(history[k].index[-1])) for k in fc],
            f"{config.FORECAST_TO} forecast %": [float(fc[k].loc[config.FORECAST_TO, "point"]) for k in fc],
            "80% range": [
                f"{fc[k].loc[config.FORECAST_TO, 'low']:.0f}–{fc[k].loc[config.FORECAST_TO, 'high']:.0f}"
                for k in fc
            ],
        }
    )
    mae_table = mae.copy()
    mae_table.index.name = "Years ahead"
    mae_table = mae_table.reset_index()
    mae_table["Years ahead"] = mae_table["Years ahead"].astype(str)
    adders = nuc_changes.head(5)
    retirers = nuc_changes.tail(5).iloc[::-1]
    dist = ((X - arche.centroids.loc[arche.labels].set_axis(X.index)) ** 2).sum(axis=1) ** 0.5
    outliers = list(dist.sort_values(ascending=False).index[:5])
    arche_lines = []
    for name, row in arche.centroids.iterrows():
        members = arche.labels[arche.labels == name].index
        ex = gen_end.reindex(members).sort_values(ascending=False).index[:5]
        top3 = row.sort_values(ascending=False).head(3)
        mix = ", ".join(f"{clustering.LABELS[k]} {v:.0f}%" for k, v in top3.items())
        fossil = X.loc[members, list(config.FOSSIL_KEYS)].sum(axis=1)
        arche_lines.append(
            f"- **{name}** ({len(members)} countries; avg {mix}; fossil share {fossil.min():.0f}–"
            f"{fossil.max():.0f}%) — e.g. {', '.join(ex)}"
        )

    report = f"""# Energy transition: who is leaving fossil power, what replaces it, where it goes next

_Generated {results['generated']} by `scripts/run_pipeline.py` from the Our World in Data energy
dataset (release 2026-09-10, SHA-256 `{coverage['sha256'][:12]}…`)._

## Headlines

- **The world is still {fmt(h['fossil_share_last'], 0)}% fossil-powered** ({h['last_year']}), down from
  {fmt(h['fossil_share_base'], 0)}% in {h['base_year']}. Wind + solar went from
  {fmt(h['wind_solar_share_base'])}% to {fmt(h['wind_solar_share_last'])}% of world electricity.
- **Wind and solar covered {fmt(ws_growth / total_growth * 100, 0)}% of the growth in world electricity**
  between {h['base_year']} and {h['last_year']} ({fmt(ws_growth, 0)} of {fmt(total_growth, 0)} TWh added).
  Fossil generation still grew by {fmt(fossil_growth, 0)} TWh.
- **{falling} of {len(universe)} countries** (all with ≥ {config.MIN_GENERATION_TWH:.0f} TWh of generation)
  lowered their fossil share between {config.START_YEAR} and {config.END_YEAR}. The fastest:
  {', '.join(f"{r.country} ({r.slope_pp_per_year:+.1f} pts/yr)" for r in t5.itertuples())}.
- **Nuclear's world share fell from {fmt(nuc['share_peak'])}% ({nuc['peak_year']}) to {fmt(nuc['share_last'])}%
  ({nuc['last_year']})**, yet nuclear output *rose* {fmt(nuc['nuclear_growth_pct'], 0)}%. Total generation
  rose {fmt(nuc['total_growth_pct'], 0)}%. Had world demand stayed at its {nuc['peak_year']} level, today's
  reactors would supply {fmt(nuc['share_if_total_frozen'], 0)}% of it.
- **Forecast:** the best-performing method in backtesting ({best}) puts world clean-power share at
  {fmt(fc['World'].loc[config.FORECAST_TO, 'point'], 0)}% in {config.FORECAST_TO}
  (80% range {fmt(fc['World'].loc[config.FORECAST_TO, 'low'], 0)}–{fmt(fc['World'].loc[config.FORECAST_TO, 'high'], 0)}%).

## Data

- {coverage['rows']:,} rows covering {coverage['countries']} countries/territories plus regional aggregates.
- Country comparisons end in **{config.END_YEAR}**: {coverage['countries_with_generation_2024']} countries report
  generation for 2024 but only {coverage['countries_with_generation_2025']} for 2025. World totals run to
  {h['last_year']}.
- Analysis universe: **{len(universe)} countries** with ≥ {config.MIN_GENERATION_TWH:.0f} TWh in {config.END_YEAR}
  and a complete record {config.START_YEAR}–{config.END_YEAR}. Smaller grids are excluded because one plant can
  swing their mix by tens of points.
- Eight sources: coal, gas, oil, nuclear, hydro, wind, solar, and bioenergy & other renewables. A missing
  source value is treated as zero; every country-year's sources were checked to add up to total generation
  (within 2%).

## 1. Who is cutting fossil power fastest?

Ranked by the slope of a straight line through every year {config.START_YEAR}–{config.END_YEAR}, not by the
two endpoints, so one unusual year can't decide a country's rank. R² shows how steady the decline was.

![Fastest decline](figures/02_fastest_fossil_decline.png)

{md_table(top_table)}

Not every drop is a clean-energy build-out. The biggest gainer is sometimes gas replacing oil, and
{"; ".join(f"{r.country}'s total generation fell {abs(r.generation_growth_pct):.0f}%" for r in shrinking.itertuples()) or "no country's generation fell sharply"}
over the decade, so part of that decline is fossil plants going idle rather than being replaced.

Fossil share **rose** fastest in: {', '.join(f"{r.country} ({r.slope_pp_per_year:+.1f} pts/yr)" for r in risers.itertuples())}.

## 2. What replaced it?

![What replaced fossil](figures/03_what_replaced_fossil.png)

Across all {len(universe)} countries, the clean source that gained the most share was:
{', '.join(f"{k} in {v}" for k, v in main_driver.items())}.

World generation change {h['base_year']}–{h['last_year']} by source (TWh):
{', '.join(f"{clustering.LABELS[k]} {v:+,.0f}" for k, v in growth.sort_values(ascending=False).items())}.

![World mix](figures/01_world_mix.png)

## 3. Nuclear: a smaller share, not less power

![Nuclear share](figures/04_nuclear_share.png)

| | {nuc['peak_year']} | {nuc['last_year']} | Change |
|---|---|---|---|
| Nuclear output (TWh) | {fmt(nuc['nuclear_twh_peak'], 0)} | {fmt(nuc['nuclear_twh_last'], 0)} | {nuc['nuclear_growth_pct']:+.0f}% |
| All electricity (TWh) | {fmt(nuc['total_twh_peak'], 0)} | {fmt(nuc['total_twh_last'], 0)} | {nuc['total_growth_pct']:+.0f}% |
| Nuclear share | {fmt(nuc['share_peak'])}% | {fmt(nuc['share_last'])}% | {nuc['share_last'] - nuc['share_peak']:+.1f} pts |

Since share = nuclear ÷ total, its log-change splits exactly into a nuclear-output term
({nuc['log_change_from_nuclear_output']:+.2f}) and a total-growth term ({nuc['log_change_from_total_growth']:+.2f}).
Growth in everything else explains the entire decline; nuclear output itself pushed the share up.

Biggest nuclear additions {config.START_YEAR}–{config.END_YEAR}:
{', '.join(f"{c} {v:+,.0f} TWh" for c, v in adders['change_twh'].items())}.
Biggest reductions: {', '.join(f"{c} {v:+,.0f} TWh" for c, v in retirers['change_twh'].items())}.

## 4. Kinds of power grid

k-means on each country's {config.END_YEAR} mix (eight source shares, unscaled because they are all shares of the
same whole). k = {arche.k} had the best silhouette score
({', '.join(f"k={k}: {v:.2f}" for k, v in arche.silhouette.items())}).

![Archetypes](figures/05_grid_archetypes.png)

{chr(10).join(arche_lines)}

The groups are loose (silhouette {arche.silhouette.max():.2f}; 1.0 would be perfectly separated). Least typical
members, furthest from their group's average mix: {', '.join(f"{c} ({arche.labels[c]})" for c in outliers)}.
Oil-burning island grids are too few to form a group of their own at k = {arche.k}.

## 5. Where is clean power heading?

Target: clean share (nuclear + renewables) of electricity. Four methods were backtested from six forecast
origins (2008–2018) across all {len(universe)} countries, {results['forecast']['n_backtest_points']:,} scored
forecasts per method. At each origin the global model was retrained using only years up to that origin.

| Method | How it forecasts |
|---|---|
| Naive | Every future year equals the last observed year |
| Linear trend | Straight line through the last 10 years |
| Damped trend | Holt's exponential smoothing with a trend that flattens out |
| Global gradient boosting | One model trained on all countries at once: predicts the h-year change from current mix and recent momentum |

![Backtest](figures/06_forecast_backtest.png)

Mean absolute error (percentage points):

{md_table(mae_table, 2)}

| | {' | '.join(forecast.MODEL_NAMES[m] for m in forecast.MODEL_ORDER)} |
|---|{'|'.join('---' for _ in forecast.MODEL_ORDER)}|
| Mean error, all horizons (pts) | {' | '.join(f"{mae[m].mean():.2f}" for m in forecast.MODEL_ORDER)} |
| Bias (pts; negative = too low) | {' | '.join(f"{bias[m]:+.2f}" for m in forecast.MODEL_ORDER)} |

**{forecast.MODEL_NAMES[best]}** has the lowest average error. Two things stand out. First, the per-country trend
lines lose to "nothing changes": a straight line through a hydro country's wet and dry years extrapolates noise.
Second, every per-country method forecasts too low on average. Clean power has grown faster than each country's
own past implied. The global model fixes much of both, because it learns from 100+ countries which patterns tend
to persist (wind and solar build-outs) and which tend to reverse (hydro swings).

![Model inputs](figures/08_model_inputs.png)

![Forecasts](figures/07_clean_share_forecast.png)

{md_table(fc_table)}

World {config.FORECAST_TO} under each method: {', '.join(f"{m} {v:.0f}%" for m, v in world_all_models.items())}.

**Caveats.** These are trend extrapolations, not energy-system models: they know nothing about policy, prices or
plants under construction. The 80% bands come from errors pooled across all countries, so they are wide for smooth
aggregates like World and may be narrow for volatile small grids. Beyond the longest backtested horizon
(10 years) the band is widened by √(h/10), an assumption.
"""
    (config.REPORTS_DIR / "REPORT.md").write_text(report)
    print(f"Best model: {best}; wrote {config.REPORTS_DIR / 'REPORT.md'}")


if __name__ == "__main__":
    main()
