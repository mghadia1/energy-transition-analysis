# Energy transition: who is leaving fossil power, what replaces it, where it goes next

_Generated 2026-12-12 by `scripts/run_pipeline.py` from the Our World in Data energy
dataset (release 2026-09-10, SHA-256 `238177564d56…`)._

## Headlines

- **The world is still 57% fossil-powered** (2025), down from
  66% in 2015. Wind + solar went from
  4.5% to 17.3% of world electricity.
- **Wind and solar covered 57% of the growth in world electricity**
  between 2015 and 2025 (4,406 of 7,770 TWh added).
  Fossil generation still grew by 2,278 TWh.
- **87 of 108 countries** (all with ≥ 10 TWh of generation)
  lowered their fossil share between 2014 and 2024. The fastest:
  Netherlands (-4.2 pts/yr), Venezuela (-4.0 pts/yr), Belarus (-3.5 pts/yr), United Arab Emirates (-3.2 pts/yr), Denmark (-3.1 pts/yr).
- **Nuclear's world share fell from 17.4% (1996) to 8.8%
  (2025)**, yet nuclear output *rose* 17%. Total generation
  rose 130%. Had world demand stayed at its 1996 level, today's
  reactors would supply 20% of it.
- **Forecast:** the best-performing method in backtesting (global) puts world clean-power share at
  58% in 2035
  (80% range 49–74%).

## Data

- 19,494 rows covering 221 countries/territories plus regional aggregates.
- Country comparisons end in **2024**: 197 countries report
  generation for 2024 but only 91 for 2025. World totals run to
  2025.
- Analysis universe: **108 countries** with ≥ 10 TWh in 2024
  and a complete record 2014–2024. Smaller grids are excluded because one plant can
  swing their mix by tens of points.
- Eight sources: coal, gas, oil, nuclear, hydro, wind, solar, and bioenergy & other renewables. A missing
  source value is treated as zero; every country-year's sources were checked to add up to total generation
  (within 2%).

## 1. Who is cutting fossil power fastest?

Ranked by the slope of a straight line through every year 2014–2024, not by the
two endpoints, so one unusual year can't decide a country's rank. R² shows how steady the decline was.

![Fastest decline](figures/02_fastest_fossil_decline.png)

| Country | Fossil % 2014 | Fossil % 2024 | Trend (pts/yr) | R² | Biggest gainer | Generation change |
|---|---|---|---|---|---|---|
| Netherlands | 84.6 | 46.3 | -4.2 | 0.91 | Wind | +20% |
| Venezuela | 44.1 | 8.9 | -4.0 | 0.84 | Hydro | -30% |
| Belarus | 99.2 | 62.7 | -3.5 | 0.76 | Nuclear | +32% |
| United Arab Emirates | 99.7 | 68.3 | -3.2 | 0.78 | Nuclear | +52% |
| Denmark | 43.9 | 10.8 | -3.1 | 0.91 | Wind | +9% |
| Portugal | 39.1 | 14.8 | -2.7 | 0.51 | Solar | -9% |
| Jordan | 99.6 | 75.9 | -2.7 | 0.95 | Gas | +30% |
| Greece | 75.5 | 50.8 | -2.6 | 0.91 | Gas | +15% |
| Ecuador | 52.5 | 27.6 | -2.6 | 0.57 | Hydro | +35% |
| Australia | 86.8 | 64.9 | -2.5 | 0.95 | Solar | +14% |
| Chile | 57.2 | 30.0 | -2.4 | 0.78 | Solar | +26% |
| United Kingdom | 62.1 | 35.1 | -2.2 | 0.90 | Wind | -16% |
| Ireland | 75.0 | 53.5 | -2.2 | 0.88 | Wind | +20% |
| Angola | 47.2 | 26.3 | -2.2 | 0.58 | Hydro | +63% |
| Finland | 26.8 | 4.7 | -2.0 | 0.92 | Wind | +21% |

Not every drop is a clean-energy build-out. The biggest gainer is sometimes gas replacing oil, and
Venezuela's total generation fell 30%
over the decade, so part of that decline is fossil plants going idle rather than being replaced.

Fossil share **rose** fastest in: Ghana (+2.0 pts/yr), Myanmar (+1.7 pts/yr), Laos (+1.0 pts/yr), Mozambique (+0.9 pts/yr), Zambia (+0.8 pts/yr).

## 2. What replaced it?

![What replaced fossil](figures/03_what_replaced_fossil.png)

Across all 108 countries, the clean source that gained the most share was:
Solar in 55, Wind in 25, Hydro in 14, Nuclear in 9, Bioenergy & other in 5.

World generation change 2015–2025 by source (TWh):
Solar +2,523, Wind +1,884, Gas +1,381, Coal +1,188, Hydro +553, Nuclear +279, Bioenergy & other +255, Oil -292.

![World mix](figures/01_world_mix.png)

## 3. Nuclear: a smaller share, not less power

![Nuclear share](figures/04_nuclear_share.png)

| | 1996 | 2025 | Change |
|---|---|---|---|
| Nuclear output (TWh) | 2,407 | 2,812 | +17% |
| All electricity (TWh) | 13,797 | 31,772 | +130% |
| Nuclear share | 17.4% | 8.8% | -8.6 pts |

Since share = nuclear ÷ total, its log-change splits exactly into a nuclear-output term
(+0.16) and a total-growth term (-0.83).
Growth in everything else explains the entire decline; nuclear output itself pushed the share up.

Biggest nuclear additions 2014–2024:
China +318 TWh, Japan +85 TWh, United Arab Emirates +41 TWh, Russia +35 TWh, South Korea +32 TWh.
Biggest reductions: Germany -97 TWh, France -56 TWh, Taiwan -30 TWh, United Kingdom -23 TWh, Canada -21 TWh.

## 4. Kinds of power grid

k-means on each country's 2024 mix (eight source shares, unscaled because they are all shares of the
same whole). k = 4 had the best silhouette score
(k=3: 0.37, k=4: 0.39, k=5: 0.38, k=6: 0.35, k=7: 0.35, k=8: 0.34).

![Archetypes](figures/05_grid_archetypes.png)

- **Gas-led** (32 countries; avg Gas 72%, Oil 8%, Hydro 7%; fossil share 50–100%) — e.g. Russia, Saudi Arabia, Iran, Mexico, Italy
- **Coal-led** (19 countries; avg Coal 53%, Gas 15%, Hydro 14%; fossil share 45–85%) — e.g. China, India, Japan, Indonesia, Turkey
- **Diversified: Nuclear, Wind, Gas** (26 countries; avg Nuclear 20%, Wind 15%, Gas 15%; fossil share 1–96%) — e.g. United States, South Korea, France, Germany, United Kingdom
- **Hydro-led** (31 countries; avg Hydro 72%, Gas 8%, Coal 6%; fossil share 0–52%) — e.g. Brazil, Canada, Norway, Colombia, Venezuela

The groups are loose (silhouette 0.39; 1.0 would be perfectly separated). Least typical
members, furthest from their group's average mix: Cuba (Diversified: Nuclear, Wind, Gas), Puerto Rico (Diversified: Nuclear, Wind, Gas), Denmark (Diversified: Nuclear, Wind, Gas), France (Diversified: Nuclear, Wind, Gas), Kenya (Diversified: Nuclear, Wind, Gas).
Oil-burning island grids are too few to form a group of their own at k = 4.

## 5. Where is clean power heading?

Target: clean share (nuclear + renewables) of electricity. Four methods were backtested from six forecast
origins (2008–2018) across all 108 countries, 7,128 scored
forecasts per method. At each origin the global model was retrained using only years up to that origin.

| Method | How it forecasts |
|---|---|
| Naive | Every future year equals the last observed year |
| Linear trend | Straight line through the last 10 years |
| Damped trend | Holt's exponential smoothing with a trend that flattens out |
| Global gradient boosting | One model trained on all countries at once: predicts the h-year change from current mix and recent momentum |

![Backtest](figures/06_forecast_backtest.png)

Mean absolute error (percentage points):

| Years ahead | naive | linear | damped | global |
|---|---|---|---|---|
| 1 | 2.78 | 3.39 | 2.95 | 3.14 |
| 2 | 3.82 | 4.26 | 4.05 | 3.87 |
| 3 | 4.12 | 5.18 | 4.69 | 4.03 |
| 4 | 4.96 | 5.96 | 5.51 | 4.65 |
| 5 | 5.90 | 7.17 | 6.73 | 5.50 |
| 6 | 6.74 | 8.15 | 7.52 | 5.86 |
| 7 | 7.16 | 8.54 | 8.27 | 6.21 |
| 8 | 7.90 | 9.26 | 9.01 | 6.62 |
| 9 | 8.19 | 10.00 | 9.38 | 6.86 |
| 10 | 8.99 | 10.93 | 10.18 | 7.45 |

| | Naive (last value) | Linear trend | Damped trend | Global gradient boosting |
|---|---|---|---|---|
| Mean error, all horizons (pts) | 6.06 | 7.28 | 6.83 | 5.42 |
| Bias (pts; negative = too low) | -2.45 | -2.13 | -2.06 | -0.85 |

**Global gradient boosting** has the lowest average error. Two things stand out. First, the per-country trend
lines lose to "nothing changes": a straight line through a hydro country's wet and dry years extrapolates noise.
Second, every per-country method forecasts too low on average. Clean power has grown faster than each country's
own past implied. The global model fixes much of both, because it learns from 100+ countries which patterns tend
to persist (wind and solar build-outs) and which tend to reverse (hydro swings).

![Model inputs](figures/08_model_inputs.png)

![Forecasts](figures/07_clean_share_forecast.png)

| Entity | Latest observed % | Latest year | 2035 forecast % | 80% range |
|---|---|---|---|---|
| World | 42.6 | 2025 | 57.9 | 49–74 |
| China | 41.7 | 2025 | 56.6 | 48–72 |
| United States | 43.0 | 2025 | 61.1 | 52–77 |
| India | 26.7 | 2025 | 41.2 | 32–57 |
| Russia | 35.7 | 2025 | 41.5 | 33–57 |
| Japan | 32.7 | 2025 | 48.6 | 40–64 |
| Brazil | 88.7 | 2025 | 98.1 | 89–100 |
| Germany | 59.1 | 2025 | 77.6 | 69–93 |
| United Kingdom | 64.4 | 2025 | 80.3 | 71–96 |

World 2035 under each method: naive 43%, linear 51%, damped 54%, global 58%.

**Caveats.** These are trend extrapolations, not energy-system models: they know nothing about policy, prices or
plants under construction. The 80% bands come from errors pooled across all countries, so they are wide for smooth
aggregates like World and may be narrow for volatile small grids. Beyond the longest backtested horizon
(10 years) the band is widened by √(h/10), an assumption.
