"""Static figures (PNG) for the report.

Style rules: thin marks, 2px lines, hairline solid grid, axis text in a
secondary grey, a legend whenever there are two or more series, and text never
drawn in a series colour. Source colours come from ``config.SOURCES`` and were
checked for colour-blind separation between neighbours in stacking order.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from . import config  # noqa: E402

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
ACCENT = "#257de0"     # single-series colour (slot 1)
ACCENT_2 = "#f47230"   # second series (slot 2)
ACCENT_3 = "#00b894"   # third series (slot 3)
MUTED = "#b5b5b5"

COLORS = {s.key: s.color for s in config.SOURCES}
LABELS = {s.key: s.label for s in config.SOURCES}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 10,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.labelcolor": INK_2,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )


def _inches(fig, inches: float) -> float:
    """A vertical distance in inches as a fraction of figure height."""
    return inches / fig.get_size_inches()[1]


def _title(fig, title: str, subtitle: str, gap: float = 0.15) -> None:
    """Title + subtitle sitting a fixed distance above the highest axes, whatever the figure height."""
    top = max(a.get_position().y1 for a in fig.axes if a.get_visible())
    sub_y = top + _inches(fig, gap + 0.12)
    fig.text(0.0, sub_y, subtitle, fontsize=10, color=INK_2, ha="left", va="bottom", transform=fig.transFigure)
    fig.text(0.0, sub_y + _inches(fig, 0.24), title, fontsize=14, fontweight="bold", color=INK, ha="left",
             va="bottom", transform=fig.transFigure)


def _source_note(fig, text: str = "Source: Our World in Data energy dataset (2026-09-10 release).",
                 below: float = 0.55) -> None:
    bottom = min(a.get_position().y0 for a in fig.axes if a.get_visible())
    fig.text(0.0, bottom - _inches(fig, below), text, fontsize=8, color=INK_2, ha="left", va="top",
             transform=fig.transFigure)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _source_legend(ax, keys=config.SOURCE_KEYS, **kw):
    handles = [Patch(facecolor=COLORS[k], label=LABELS[k]) for k in keys]
    ax.legend(handles=handles, **kw)


# 1 ─ World mix over time ----------------------------------------------------

def world_mix(world: pd.DataFrame, path: Path, start: int = 1985) -> Path:
    w = world.loc[start:]
    shares = w[[f"{k}_share" for k in config.SOURCE_KEYS]]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.stackplot(
        shares.index,
        shares.T.values,
        colors=[COLORS[k] for k in config.SOURCE_KEYS],
        edgecolor=SURFACE,
        linewidth=1.0,
    )
    first, last = int(shares.index.min()), int(shares.index.max())
    ax.set_xlim(first, last)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share of world electricity (%)")
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(False)
    fossil = w["fossil_share"]
    # Labels inside the coal fill: white on red.
    ax.text(first + 1, 6, f"Coal + gas + oil: {fossil.loc[first]:.0f}% in {first}", color="#ffffff",
            fontsize=9.5, fontweight="bold", va="bottom")
    ax.text(last - 1, 6, f"{fossil.loc[last]:.0f}% in {last}", color="#ffffff", fontsize=9.5,
            fontweight="bold", va="bottom", ha="right")
    _source_legend(ax, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    _title(fig, "The world still makes most of its electricity from fossil fuels",
           f"Share of world generation by source, {first}–{last}.")
    _source_note(fig, below=0.45)
    return _save(fig, path)


# 2 ─ Fastest movers (dumbbell) ---------------------------------------------

def fossil_dumbbell(trends: pd.DataFrame, path: Path, n: int = 15) -> Path:
    top = trends.head(n).iloc[::-1]
    start, end = config.START_YEAR, config.END_YEAR
    fig, ax = plt.subplots(figsize=(8, 0.38 * n + 1.2))
    y = np.arange(len(top))
    ax.hlines(y, top["fossil_end"], top["fossil_start"], color=MUTED, linewidth=2)
    ax.scatter(top["fossil_start"], y, s=60, color=ACCENT_2, edgecolor=SURFACE, linewidth=2, zorder=3,
               label=str(start))
    ax.scatter(top["fossil_end"], y, s=60, color=ACCENT, edgecolor=SURFACE, linewidth=2, zorder=3,
               label=str(end))
    for yi, (_, row) in zip(y, top.iterrows()):
        ax.text(row["fossil_start"] + 2, yi, f"{row['slope_pp_per_year']:+.1f} pts/yr", va="center",
                fontsize=8, color=INK_2)
    ax.set_yticks(y, top["country"])
    ax.tick_params(axis="y", colors=INK, labelsize=9)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Fossil share of electricity (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", ncols=2)
    _title(fig, f"{n} countries cutting fossil power fastest",
           f"Fossil share {start} → {end}; ranked by trend slope across all years. Countries ≥ "
           f"{config.MIN_GENERATION_TWH:.0f} TWh.")
    _source_note(fig)
    return _save(fig, path)


# 3 ─ What replaced fossil (diverging stacked bars) -------------------------

def replacement_bars(contrib: pd.DataFrame, title: str, path: Path) -> Path:
    c = contrib.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(c) + 1.4))
    y = np.arange(len(c))
    left_pos = np.zeros(len(c))
    left_neg = np.zeros(len(c))
    for key in config.SOURCE_KEYS:
        vals = c[key].to_numpy()
        pos = np.where(vals > 0, vals, 0)
        neg = np.where(vals < 0, vals, 0)
        ax.barh(y, pos, left=left_pos, height=0.62, color=COLORS[key], edgecolor=SURFACE, linewidth=1.5)
        ax.barh(y, neg, left=left_neg, height=0.62, color=COLORS[key], edgecolor=SURFACE, linewidth=1.5)
        left_pos += pos
        left_neg += neg
    ax.axvline(0, color=INK_2, linewidth=1)
    ax.set_yticks(y, c.index)
    ax.tick_params(axis="y", colors=INK, labelsize=9)
    ax.set_xlabel(f"Change in share of electricity, {config.START_YEAR}–{config.END_YEAR} (percentage points)")
    ax.grid(axis="y", visible=False)
    lim = max(abs(left_neg.min()), left_pos.max()) * 1.08
    ax.set_xlim(-lim, lim)
    ax.text(-lim, len(c) - 0.2, "◀ lost share", color=INK_2, fontsize=9, va="bottom")
    ax.text(lim, len(c) - 0.2, "gained share ▶", color=INK_2, fontsize=9, va="bottom", ha="right")
    _source_legend(ax, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    _title(fig, title, "Each bar splits a country's change in mix by source. Left of zero: sources that lost share.")
    _source_note(fig)
    return _save(fig, path)


# 4 ─ Nuclear: smaller share, not less power --------------------------------

def nuclear_share(world: pd.DataFrame, decomp: dict, path: Path) -> Path:
    peak = decomp["peak_year"]
    w = world.loc[1985:]
    idx_n = w["nuclear_twh"] / w.loc[peak, "nuclear_twh"] * 100
    idx_t = w["generation_twh"] / w.loc[peak, "generation_twh"] * 100
    share = w["nuclear_twh"] / w["generation_twh"] * 100

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"wspace": 0.35})
    a1.plot(idx_t.index, idx_t, color=ACCENT)
    a1.plot(idx_n.index, idx_n, color=ACCENT_2)
    last = int(w.index.max())
    for s, name in ((idx_t, "All electricity"), (idx_n, "Nuclear")):
        a1.scatter([last], [s.loc[last]], s=40, color=a1.lines[0 if name.startswith("All") else 1].get_color(),
                   edgecolor=SURFACE, linewidth=2, zorder=3)
        a1.annotate(f"{name}\n{s.loc[last]:.0f}", (last, s.loc[last]), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    a1.axhline(100, color=INK_2, linewidth=1.2, linestyle=(0, (6, 4)))
    a1.annotate(f"{peak} level = 100", (2012, 100), xytext=(0, -12), textcoords="offset points", fontsize=8,
                color=INK_2)
    a1.axvline(peak, color=GRID, linewidth=1)
    a1.set_title(f"Generation indexed to {peak} = 100", fontsize=11)
    a1.set_xlim(1985, last + 9)

    a2.plot(share.index, share, color=ACCENT_2)
    a2.scatter([peak, last], [share.loc[peak], share.loc[last]], s=40, color=ACCENT_2, edgecolor=SURFACE,
               linewidth=2, zorder=3)
    a2.annotate(f"{share.loc[peak]:.1f}% in {peak}", (peak, share.loc[peak]), xytext=(0, 10),
                textcoords="offset points", ha="center", fontsize=9, color=INK)
    a2.annotate(f"{share.loc[last]:.1f}%", (last, share.loc[last]), xytext=(8, 0),
                textcoords="offset points", va="center", fontsize=9, color=INK)
    a2.axhline(decomp["share_if_total_frozen"], color=INK_2, linewidth=1.2, linestyle=(0, (6, 4)))
    a2.annotate(f"{decomp['share_if_total_frozen']:.0f}% if world demand had stayed at {peak} level",
                (1986, decomp["share_if_total_frozen"]), xytext=(0, 4), textcoords="offset points",
                fontsize=8, color=INK_2)
    a2.set_ylim(0, max(share.max(), decomp["share_if_total_frozen"]) * 1.15)
    a2.set_xlim(1985, last + 5)
    a2.set_title("Nuclear share of world electricity (%)", fontsize=11)
    _title(fig, "Nuclear's share fell because demand outgrew it, not because reactors went dark",
           f"World nuclear output is {decomp['nuclear_growth_pct']:+.0f}% vs {peak}; "
           f"total generation is {decomp['total_growth_pct']:+.0f}%.")
    _source_note(fig)
    return _save(fig, path)


# 5 ─ Archetypes -------------------------------------------------------------

def archetype_bars(centroids: pd.DataFrame, labels: pd.Series, gen: pd.Series, path: Path) -> Path:
    """One tall segmented bar per archetype: its average mix, with example members."""
    n = len(centroids)
    fig, ax = plt.subplots(figsize=(10, 0.75 * n + 1.2))
    fig.subplots_adjust(left=0.01, right=0.99)
    y = np.arange(n)[::-1]
    for yi, (name, row) in zip(y, centroids.iterrows()):
        left = 0.0
        for key in config.SOURCE_KEYS:
            v = row[key]
            if v <= 0:
                continue
            ax.barh(yi, v, left=left, height=0.5, color=COLORS[key], edgecolor=SURFACE, linewidth=2)
            if v >= 9:
                text_color = "#0b0b0b" if key == "solar" else "#ffffff"
                ax.text(left + 1, yi, f"{v:.0f}%", va="center", ha="left", fontsize=8, color=text_color)
            left += v
        members = labels[labels == name].index
        examples = gen.reindex(members).sort_values(ascending=False).index[:4]
        ax.text(0, yi + 0.36, f"{name}  ·  {len(members)} countries", fontsize=9.5, fontweight="bold",
                color=INK, va="bottom")
        ax.text(100, yi + 0.36, "e.g. " + ", ".join(examples), fontsize=8.5, color=INK_2, va="bottom",
                ha="right")
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, n - 0.1)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    _source_legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncols=4)
    _title(fig, f"{n} kinds of power grid", f"Average {config.END_YEAR} electricity mix of each k-means "
           f"cluster (countries ≥ {config.MIN_GENERATION_TWH:.0f} TWh).")
    _source_note(fig, below=0.75)
    return _save(fig, path)


# 6 ─ Backtest ---------------------------------------------------------------

MODEL_COLORS = {"global": ACCENT, "naive": ACCENT_2, "linear": ACCENT_3, "damped": "#f2a600"}


def backtest_mae(mae: pd.DataFrame, best: str, names: dict[str, str], path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.4))
    order = ["global"] + [m for m in mae.columns if m != "global"]
    for m in order:
        ax.plot(mae.index, mae[m], color=MODEL_COLORS[m], marker="o", markersize=5, markeredgecolor=SURFACE,
                markeredgewidth=1.5, label=names[m] + ("  (best)" if m == best else ""),
                linewidth=2.6 if m == best else 2, zorder=3 if m == best else 2)
    ax.annotate(f"{mae[best].iloc[-1]:.1f} pts", (mae.index[-1], mae[best].iloc[-1]), xytext=(8, 0),
                textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.set_xlim(mae.index.min() - 0.3, mae.index.max() + 1.2)
    ax.set_ylim(0, None)
    ax.set_xticks(mae.index)
    ax.set_xlabel("Years ahead")
    ax.set_ylabel("Mean absolute error (percentage points)")
    ax.legend(loc="upper left")
    _title(fig, "How wrong each forecasting method has been",
           "Rolling-origin backtest on clean-power share, all countries ≥ "
           f"{config.MIN_GENERATION_TWH:.0f} TWh, origins 2008–2018.")
    _source_note(fig)
    return _save(fig, path)


# 7 ─ Forecasts --------------------------------------------------------------

def forecast_grid(history: dict[str, pd.Series], forecasts: dict[str, pd.DataFrame], model_name: str,
                  path: Path) -> Path:
    names = list(forecasts)
    cols = 3
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 3.0 * rows), sharex=True, sharey=True,
                             gridspec_kw={"hspace": 0.45, "wspace": 0.12})
    for ax, name in zip(axes.flat, names):
        h = history[name].loc[config.TRAIN_FROM:]
        f = forecasts[name]
        ax.plot(h.index, h, color=ACCENT)
        joined = pd.concat([h.iloc[-1:], f["point"]])
        ax.plot(joined.index, joined, color=ACCENT, linestyle=(0, (4, 3)))
        ax.fill_between(f.index, f["low"], f["high"], color=ACCENT, alpha=0.12, linewidth=0)
        ax.set_title(name, fontsize=10.5)
        end = f.index[-1]
        ax.annotate(f"{f['point'].iloc[-1]:.0f}%", (end, f["point"].iloc[-1]), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
        ax.annotate(f"{h.iloc[-1]:.0f}% in {h.index[-1]}", (h.index[-1], h.iloc[-1]), xytext=(-6, 6),
                    textcoords="offset points", ha="right", va="bottom", fontsize=8, color=INK_2)
        ax.set_ylim(0, 100)
        ax.set_xlim(config.TRAIN_FROM, config.FORECAST_TO + 4)
        ax.set_xticks([2000, 2010, 2020, 2030])
    for ax in list(axes.flat)[len(names):]:
        ax.set_visible(False)
    _title(fig, f"Clean-power share to {config.FORECAST_TO}",
           f"Nuclear + renewables, % of electricity. Solid: observed. Dashed: {model_name} forecast. "
           "Band: 80% range of the method's past errors.")
    _source_note(fig)
    return _save(fig, path)


# 8 ─ What the global model looks at ----------------------------------------

def importance_bars(imp: pd.Series, labels: dict[str, str], path: Path) -> Path:
    s = imp.sort_values()
    fig, ax = plt.subplots(figsize=(8, 0.36 * len(s) + 1.2))
    y = np.arange(len(s))
    ax.barh(y, s.values, height=0.55, color=ACCENT)
    for yi, v in zip(y, s.values):
        ax.text(v + s.max() * 0.01, yi, f"{v:.2f}", va="center", fontsize=8, color=INK_2)
    ax.set_yticks(y, [labels[k] for k in s.index])
    ax.tick_params(axis="y", colors=INK, labelsize=9)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Increase in mean absolute error when the input is shuffled (percentage points)")
    _title(fig, "What the global model relies on",
           "Permutation importance on a time-based holdout (trained on years up to 2018, scored on 2019–2024).")
    _source_note(fig)
    return _save(fig, path)
