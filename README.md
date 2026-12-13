# Energy transition analysis

**Who is moving off fossil power fastest, what is replacing it, and where clean power is heading by 2035.**
Uses 108 countries and 40 years of Our World in Data electricity data. It includes a forecasting comparison in which
a single gradient-boosted model trained on all countries beats per-country trend lines.

![World electricity mix](reports/figures/01_world_mix.png)

## Key findings

| | |
|---|---|
| **57%** | of world electricity still came from coal, gas and oil in 2025 (66% in 2015) |
| **57%** | of the growth in world electricity since 2015 was covered by wind and solar |
| **87 of 108** | countries lowered their fossil share 2014–2024. Fastest: Netherlands, Venezuela, Belarus, UAE, Denmark |
| **+17% vs +130%** | world nuclear output vs total generation since 1996. Nuclear's share halved because demand outgrew it, not because reactors shut |
| **5.4 vs 6.1 pts** | 10-year-average forecast error: global ML model vs "nothing changes". Per-country trend lines did worse than both |
| **58%** | projected world clean-power share in 2035 (80% range 49–74%), up from 43% in 2025 |

The full write-up with every table and chart is in [`reports/REPORT.md`](reports/REPORT.md). A step-by-step
walkthrough is in [`notebooks/energy_transition.ipynb`](notebooks/energy_transition.ipynb).

## Questions and methods

| # | Question | Method |
|---|---|---|
| 1 | Who is cutting fossil power fastest? | OLS slope of fossil share across every year 2014–2024, so one odd year can't decide a rank |
| 2 | What replaced it? | Change in each source's share; the eight changes per country sum to zero |
| 3 | Why did nuclear's share halve? | Exact log decomposition of share = nuclear ÷ total, plus counterfactual shares |
| 4 | What kinds of grid exist? | k-means on 2024 source shares, k chosen by silhouette; least-typical members reported |
| 5 | Where is clean power heading? | Rolling-origin backtest of 4 methods (naive, linear, damped Holt, global gradient boosting), 7,128 scored forecasts each. Prediction bands come from each method's own past errors |

### Why the global model wins

Per-country trend lines extrapolate noise. A hydro-heavy grid's wet and dry years look like a trend, so a straight
line through them overshoots. They also come in **too low** on average, because clean power has grown faster than
each country's own history implied. The global model learns from all 108 countries at once which patterns persist
and which reverse. Its strongest inputs are current hydro share (signals mean reversion) and the 5-year wind + solar
trend (signals momentum).

![Backtest](reports/figures/06_forecast_backtest.png)

## Project layout

```
data/raw/            pinned OWID download (checksum-verified)
data/processed/      tidy country and world panels, trends, clusters, backtest results
src/energy/
  config.py          paths, analysis window, source definitions and colours
  data.py            download, checksum, tidy, country/aggregate filtering
  analysis.py        fossil trends, source contributions, nuclear decomposition
  clustering.py      k-means power-grid archetypes
  forecast.py        local models, global gradient boosting, backtest, prediction bands
  plots.py           all figures
scripts/
  run_pipeline.py    data → tables → figures → reports/REPORT.md + results.json
  build_notebook.py  writes and executes the walkthrough notebook
tests/               19 tests: unit tests on synthetic data + checks against the real file
reports/             REPORT.md, results.json, figures/
```

## Run it

Needs Python 3.11 or later.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/run_pipeline.py      # downloads the data on first run (~15 MB), ~20 s
.venv/bin/python -m pytest -q
.venv/bin/python scripts/build_notebook.py    # optional: re-executes the notebook
```

## Data

[Our World in Data energy dataset](https://catalog.ourworldindata.org/energy/owid_energy/), release 2026-09-10.
It compiles Ember, the Energy Institute Statistical Review and others; original producer licenses apply. Country
comparisons end in 2024 because only 91 countries report 2025 so far. World totals run to 2025.

## Limitations

- Forecasts extrapolate patterns. They know nothing about policy, prices or plants under construction.
- Prediction bands pool errors across countries: wide for smooth aggregates like World, possibly narrow for small
  volatile grids. Beyond 10 years ahead the band is widened by √(h/10), an assumption.
- A falling fossil share is not always a build-out of clean power. Venezuela's total generation fell 30% over the
  decade.
- k-means groups are loose (silhouette 0.39). Oil-burning islands such as Cuba and Puerto Rico have no group of
  their own.
