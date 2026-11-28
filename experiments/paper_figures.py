"""Figures of the paper as vector PDF (plus PNG previews) in results/figures/.

  Fig. 2  fig_study_area           stations, fire rings and haze-season fire density  (make_map.py)
  Fig. 3  fig_test_timeseries      observed vs forecast at Chiang Rai, test period     (results/final_test/preds_h*.pkl)
  Fig. 4  fig_coarse_importance    SHAP share of the six predictor groups              (results/shap/coarse.csv)
  Fig. 5  fig_concept_importance   SHAP share of the 21 concepts, mean ± SD            (results/shap/concept_h*.csv)

The SHAP figures are drawn from the CSV files written by run_shap.py, so they can be redrawn in a few
seconds without recomputing SHAP values. The workflow diagram (Fig. 1) is a TikZ file kept with the
manuscript.
    python experiments/paper_figures.py
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd              # noqa: E402

from common import config        # noqa: E402

FIG = config.RESULTS / "figures"
SHAP = config.OUT["shap"]
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42,      # embed TrueType fonts (journal requirement)
                     "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})
# Figures are drawn at their printed size (text width of the journal preprint = 5.4 in), so the
# font sizes above are the sizes on the page (7-9 pt).


def _save(fig, name, out_dirs):
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(d / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


# muted colours, consistent with the map and the workflow diagram
GROUP_COLOURS = {"PM2.5 history": "#3E5E87", "Fire": "#C0634A", "Meteorology": "#8FB0A6",
                 "Calendar": "#D9B66B", "Station": "#B5B5B5", "ENSO": "#7D6E99"}
BAR = "#3E5E87"


def coarse_figure(G, out_dirs=(FIG,)):
    """G: rows = six groups, columns = 'h=1', 'h=3', 'h=7' (share in %).
    White separators are drawn inside the lower segment of each boundary, so even very small
    segments (e.g. ENSO at 1 day, about 0.2%) stay fully visible."""
    import numpy as np
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    x, width, sep = np.arange(G.shape[1]), 0.6, 0.5          # separator width in points
    bottom = np.zeros(G.shape[1])
    for g in G.index:
        ax.bar(x, G.loc[g].to_numpy(), width, bottom=bottom, color=GROUP_COLOURS.get(g, "#999999"),
               linewidth=0, label=g.replace("PM2.5", "PM$_{2.5}$"))
        bottom = bottom + G.loc[g].to_numpy()
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.5, len(x) - 0.5)
    ax.set_ylabel("Share of mean |SHAP| (%)")
    ax.set_xlabel("Forecast horizon")
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("h=", "") + (" day" if c == "h=1" else " days") for c in G.columns])
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.canvas.draw()
    half = sep / 2 / 72 / (ax.get_window_extent().height / fig.dpi) * 100   # half separator in data units
    cum = G.cumsum().to_numpy()[:-1]                        # boundaries between segments (not the top)
    for k in range(len(x)):
        for b in cum[:, k]:
            ax.hlines(b - half, x[k] - width / 2, x[k] + width / 2, color="white", lw=sep, zorder=3)
    _save(fig, "fig_coarse_importance", out_dirs)


def concept_label(c):
    """Concept names as printed in the paper."""
    c = c.replace("PM history", "PM$_{2.5}$ history").replace("Temperature/radiation", "Temperature and radiation")
    return c.replace("-", "\u2013") if c.startswith("Fire ") and "km" in c else c


# darker versions of the group colours for text labels (readable in print)
LABEL_COLOURS = {"PM2.5 history": "#2B4466", "Fire": "#A2452F", "Meteorology": "#4F7A6E",
                 "Calendar": "#9A7420", "Station": "#666666", "ENSO": "#5C4E7A"}


def concept_figure(CI, out_dirs=(FIG,)):
    """Heat map of the concept share (%) by forecast horizon: mean over the five tree models with the
    between-model SD printed in each cell. A coloured square before each concept name gives its
    predictor group (colours as in the coarse figure). Per-model values are in Table S2.
    CI: {h: DataFrame indexed by concept with columns 'Tree mean' and 'Tree SD'}."""
    import numpy as np
    import features as fe
    from matplotlib.colors import LinearSegmentedColormap, PowerNorm
    from matplotlib.patches import Rectangle
    hs = sorted(CI)
    order = CI[hs[0]].sort_values("Tree mean", ascending=False).index
    M = np.column_stack([CI[h].reindex(order)["Tree mean"].to_numpy() for h in hs])
    S = np.column_stack([CI[h].reindex(order)["Tree SD"].to_numpy() for h in hs])
    cmap = LinearSegmentedColormap.from_list("greys", ["#FFFFFF", "#E2E2E2", "#9A9A9A", "#3A3A3A"])  # neutral: hues are kept for groups
    fig, ax = plt.subplots(figsize=(5.4, 4.7))
    im = ax.imshow(M, cmap=cmap, norm=PowerNorm(0.5, vmin=0, vmax=max(60, M.max())), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            dark = M[i, j] > 35
            ax.text(j + 0.06, i, f"{M[i, j]:.1f}", ha="right", va="center", fontsize=8,
                    color="white" if dark else "#222222")
            ax.text(j + 0.09, i, f"\u00b1 {S[i, j]:.1f}", ha="left", va="center", fontsize=7,
                    color="white" if dark else "#666666")
    ax.set_xticks(range(len(hs)))
    ax.set_xticklabels([f"{h} day" + ("" if h == 1 else "s") for h in hs], fontweight="bold")
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([concept_label(c) for c in order])
    ax.tick_params(axis="y", length=0, pad=20)            # room for the group squares
    ax.tick_params(axis="x", length=0)
    for i, c in enumerate(order):                         # group marker left of each name
        ax.add_patch(Rectangle((-0.5 - 0.12, i - 0.22), 0.08, 0.44, transform=ax.transData,
                               color=GROUP_COLOURS.get(fe._coarse(c), "#999999"), clip_on=False))
    ax.set_xticks(np.arange(-0.5, len(hs)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(order)), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="minor", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, ticks=[0, 2, 5, 10, 20, 40, 60])
    cb.set_label("Share of mean |SHAP| (%)")
    cb.outline.set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=GROUP_COLOURS[g]) for g in GROUP_COLOURS]
    fig.legend(handles, [g.replace("PM2.5", "PM$_{2.5}$") for g in GROUP_COLOURS], loc="lower center", ncol=6,
               frameon=False, bbox_to_anchor=(0.5, -0.01), handlelength=0.8, columnspacing=0.8,
               handletextpad=0.4, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _save(fig, "fig_concept_importance", out_dirs)


def from_csv(shap_dir=SHAP, out_dirs=(FIG,)):
    G = pd.read_csv(shap_dir / "coarse.csv", index_col=0)
    coarse_figure(G, out_dirs)
    CI = {h: pd.read_csv(shap_dir / f"concept_h{h}.csv", index_col=0) for h in config.HORIZONS
          if (shap_dir / f"concept_h{h}.csv").exists()}
    concept_figure(CI, out_dirs)


def timeseries_figure(pred_dir=config.RESULTS / "final_test", station="57T", out_dirs=(FIG,)):
    """Observed, combined forecast and persistence at one station over the test period (1, 3, 7 days)."""
    import numpy as np
    import matplotlib.dates as mdates
    files = {h: pred_dir / f"preds_h{h}.pkl" for h in config.HORIZONS}
    if not all(f.exists() for f in files.values()):
        print("timeseries: run run_final_test.py first")
        return
    fig, axes = plt.subplots(len(files), 1, figsize=(5.4, 5.2), sharex=True, sharey=True)
    for k, (ax, (h, f)) in enumerate(zip(axes, files.items())):
        d = pd.read_pickle(f)
        d = d[d.station_code == station].assign(target_date=lambda x: pd.to_datetime(x.target_date))
        d = d.set_index("target_date").sort_index()
        d = d.reindex(pd.date_range(d.index.min().replace(day=1), d.index.max()))
        ax.axhline(37.5, color="0.35", lw=0.7, ls=":", zorder=1, label="37.5 µg/m³ standard")
        ax.plot(d.index, d.y, color="black", lw=1.1, label="Observed", zorder=4)
        ax.plot(d.index, d.persistence, color="#0072B2", lw=0.9, ls="--", label="Persistence", zorder=2)
        ax.plot(d.index, d.ens, color="#D55E00", lw=1.2, label="Forecast", zorder=3)
        rmse = {c: np.sqrt(np.nanmean((d[c] - d.y) ** 2)) for c in ("ens", "persistence")}
        ax.text(0.01, 0.97, f"({'abc'[k]}) {h} day{'s' if h > 1 else ''} ahead", transform=ax.transAxes,
                ha="left", va="top", fontweight="bold")
        ax.text(0.01, 0.82, f"RMSE {rmse['ens']:.1f} µg/m³ (persistence {rmse['persistence']:.1f})",
                transform=ax.transAxes, ha="left", va="top")
        ax.set_ylabel("PM$_{2.5}$ (µg/m³)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, ncol=4)
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axes[-1].set_xlim(d.index.min(), d.index.max())
    fig.tight_layout(h_pad=0.6)
    _save(fig, "fig_test_timeseries", out_dirs)


def main(db, with_map=True):
    from_csv()
    timeseries_figure()
    if with_map:
        import make_map
        make_map.main(db)
    print("written to", FIG)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default=str(config.DB))
    ap.add_argument("--no-map", action="store_true")
    a = ap.parse_args()
    main(a.db, not a.no_map)
