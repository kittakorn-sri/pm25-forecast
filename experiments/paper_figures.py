"""Figures of the paper as vector PDF (plus PNG previews) in results/figures/.

  fig_study_area           study area, stations and fire rings          (make_map.py)
  fig_coarse_importance    SHAP share of the six predictor groups       (results/shap/coarse.csv)
  fig_concept_importance   SHAP share of the 21 concepts, mean ± SD     (results/shap/concept_h*.csv)

The SHAP figures are drawn from the CSV files written by run_shap.py, so they can be redrawn in a few
seconds without recomputing SHAP values. The workflow diagram (Fig. 2) is a TikZ file kept with the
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
                     "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})


def _save(fig, name, out_dirs):
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(d / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def coarse_figure(G, out_dirs=(FIG,)):
    """G: rows = six groups, columns = 'h=1', 'h=3', 'h=7' (share in %)."""
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    G.T.plot(kind="bar", stacked=True, rot=0, ax=ax, width=0.6)
    ax.set_ylabel("Share of mean |SHAP| (%)")
    ax.set_xlabel("Forecast horizon")
    ax.set_xticklabels([c.replace("h=", "") + (" day" if c == "h=1" else " days") for c in G.columns])
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "fig_coarse_importance", out_dirs)


def concept_figure(CI, out_dirs=(FIG,)):
    """CI: {h: DataFrame indexed by concept with columns 'Tree mean' and 'Tree SD'}."""
    hs = sorted(CI)
    fig, axs = plt.subplots(1, len(hs), figsize=(7.2, 4.6), sharey=True, squeeze=False)
    order = CI[hs[0]].sort_values("Tree mean").index
    for ax, h in zip(axs[0], hs):
        I = CI[h].reindex(order)
        ax.barh(I.index, I["Tree mean"], xerr=I["Tree SD"], color="#4C78A8", ecolor="grey",
                error_kw=dict(lw=0.8, capsize=0))
        ax.set_title(f"h = {h} day" + ("" if h == 1 else "s"))
        ax.set_xlabel("Share of mean |SHAP| (%)")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, "fig_concept_importance", out_dirs)


def from_csv(shap_dir=SHAP, out_dirs=(FIG,)):
    G = pd.read_csv(shap_dir / "coarse.csv", index_col=0)
    coarse_figure(G, out_dirs)
    CI = {h: pd.read_csv(shap_dir / f"concept_h{h}.csv", index_col=0) for h in config.HORIZONS
          if (shap_dir / f"concept_h{h}.csv").exists()}
    concept_figure(CI, out_dirs)


def main(db, with_map=True):
    from_csv()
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
