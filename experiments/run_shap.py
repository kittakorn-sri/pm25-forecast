"""Feature importance with SHAP, aggregated to concepts.

Part A (validation): every model (ridge + five trees, no neighbour predictors, loss "none") is trained
on 2019-2024 and explained on 2025.
  shap/concept_h{h}.csv       concept share (%) per model, tree mean and SD, rank, number of predictors
  shap/coarse.csv             six coarse groups, mean of the five tree models
  shap/season_abs_h{h}.csv    mean |SHAP| (µg/m³) by concept in and outside the haze season (tree mean)
  shap/season_abs_coarse.csv  the same for the six coarse groups
  shap/feature_h{h}.csv       per-predictor share (%) (appendix; correlated predictors split importance)
  shap/ensemble_h{h}.csv      final ensemble vs its two members, coarse and concept level
Part B (test, after run_final_test.py): the final ensemble trained on 2019-2025 explains Jan-Jun 2026.
  shap/test2026_{coarse,concept}_h{h}.csv
Figures: results/shap/fig_*.png

RF/ExtraTrees SHAP is computed on 1,000 sampled rows; set PM25_SHAP_JOBS to limit worker processes.
    nohup python -u experiments/run_shap.py > results/shap.log 2>&1 &
"""
import argparse
import time

from common import common_args, config

import numpy as np
import pandas as pd

import explain as ex
import features as fe

OUT = config.OUT["shap"]
TREE = ["cat", "xgb", "lgbm", "rf", "et"]
NAMES = {"cat": "CatBoost", "xgb": "XGBoost", "lgbm": "LightGBM", "rf": "RF", "et": "ExtraTrees", "ridge": "Ridge"}
DEPENDENCE = ["blh_min_lag0", "ventilation_lag0", "dry_days", "hsup_r100_lag0", "hs_r400_sum3", "humidity_avg_lag0"]


def final_trees():
    s = pd.read_csv(config.FINAL_SELECTED)
    return dict(s[s.role == "ens"][["h", "tree"]].values)


def haze_mask(meta):
    return meta.target_date.dt.month.isin(config.HAZE_MONTHS).to_numpy()


def validation(df, st, horizons, final):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SH, XV, MV, CI, coarse, season_coarse = {}, {}, {}, {}, {}, {}
    for h in horizons:
        X, y, meta = fe.build(df, st, h, fe.FINAL_GROUPS)
        Xtr, ytr, _ = fe.split(X, y, meta, "train")
        Xva, yva, mva = fe.split(X, y, meta, "valid")
        for m in TREE + ["ridge"]:
            t = time.time()
            p, S = ex.fit_explain(m, Xtr, ytr, Xva)
            SH[(h, m)], XV[(h, m)], MV[(h, m)] = S, Xva.loc[S.index], mva.loc[S.index]
            print(f"h={h} {NAMES[m]:10s} RMSE(2025) {np.sqrt(np.mean((p - yva.to_numpy()) ** 2)):5.2f} "
                  f"· SHAP rows {len(S)} · {time.time() - t:4.0f}s", flush=True)

        nf = fe.concept(Xtr.columns).value_counts()
        I = pd.DataFrame({NAMES[m]: ex.concept_importance(SH[(h, m)]) for m in TREE + ["ridge"]}).fillna(0)
        trees = [NAMES[m] for m in TREE]
        I["Tree mean"], I["Tree SD"] = I[trees].mean(axis=1), I[trees].std(axis=1)
        I["rank"] = I["Tree mean"].rank(ascending=False).astype(int)
        I["n_feat"] = nf.reindex(I.index)
        I = I.sort_values("Tree mean", ascending=False)
        rk = I[trees].corr(method="spearman").values
        I.attrs["spearman"] = rk[np.triu_indices(len(trees), 1)].mean()
        I.round(3).to_csv(OUT / f"concept_h{h}.csv", index_label="concept")
        CI[h] = I
        coarse[f"h={h}"] = pd.concat([ex.concept_importance(SH[(h, m)], "coarse") for m in TREE],
                                     axis=1).fillna(0).mean(axis=1)

        out = {}
        for name, mask in (("haze", True), ("non_haze", False)):
            v = [ex.concept_abs(SH[(h, m)][haze_mask(MV[(h, m)]) == mask]) for m in TREE]
            out[name] = pd.concat(v, axis=1).fillna(0).mean(axis=1)
        T = pd.DataFrame(out)
        T["ratio"] = T.haze / T.non_haze
        T.sort_values("haze", ascending=False).round(3).to_csv(OUT / f"season_abs_h{h}.csv", index_label="concept")
        for name, mask in (("haze", True), ("non_haze", False)):
            v = [ex.concept_abs(SH[(h, m)][haze_mask(MV[(h, m)]) == mask], "coarse") for m in TREE]
            season_coarse.setdefault(h, {})[name] = pd.concat(v, axis=1).fillna(0).mean(axis=1)

        F = pd.DataFrame({NAMES[m]: ex.importance(SH[(h, m)]) for m in TREE})
        F["mean"], F["concept"] = F.mean(axis=1), fe.concept(F.index)
        F.sort_values("mean", ascending=False).round(3).to_csv(OUT / f"feature_h{h}.csv", index_label="feature")

        m = final[h]
        St, Sr = SH[(h, m)], SH[(h, "ridge")].loc[SH[(h, m)].index]
        E = pd.concat({lvl: pd.DataFrame({"ensemble": ex.concept_importance(0.5 * (St + Sr), lvl),
                                          NAMES[m]: ex.concept_importance(St, lvl),
                                          "Ridge": ex.concept_importance(Sr, lvl)}).fillna(0)
                       for lvl in ("coarse", "concept")})
        E.round(3).to_csv(OUT / f"ensemble_h{h}.csv", index_label=["level", "concept"])

    C = pd.concat({h: pd.DataFrame(v) for h, v in season_coarse.items()}, names=["h", "group"])
    C["ratio"] = C.haze / C.non_haze
    C.round(3).to_csv(OUT / "season_abs_coarse.csv")
    G = pd.DataFrame(coarse).sort_values(f"h={horizons[0]}", ascending=False)
    G.round(3).to_csv(OUT / "coarse.csv", index_label="group")
    pd.Series({h: CI[h].attrs["spearman"] for h in horizons}, name="mean_spearman_between_trees") \
        .to_csv(OUT / "rank_agreement.csv", index_label="h")

    ax = G.T.plot(kind="bar", stacked=True, figsize=(7, 4), rot=0)
    ax.set_ylabel("Share of mean |SHAP| (%)")
    ax.set_xlabel("Forecast horizon")
    ax.legend(bbox_to_anchor=(1, 1))
    plt.tight_layout()
    plt.savefig(OUT / "fig_coarse_importance.png", dpi=200)
    plt.close()

    fig, axs = plt.subplots(1, len(horizons), figsize=(5 * len(horizons), 6), sharey=True, squeeze=False)
    order = CI[horizons[0]].index[::-1]
    for ax, h in zip(axs[0], horizons):
        I = CI[h].reindex(order)
        ax.barh(I.index, I["Tree mean"], xerr=I["Tree SD"], color="#4C78A8", ecolor="grey")
        ax.set_title(f"h = {h} day(s)")
        ax.set_xlabel("Share of mean |SHAP| (%)")
    plt.tight_layout()
    plt.savefig(OUT / "fig_concept_importance.png", dpi=200)
    plt.close()

    import shap
    for h in horizons:
        m = final[h]
        Xp = XV[(h, m)].copy()
        Xp["station"] = Xp["station"].cat.codes
        shap.summary_plot(SH[(h, m)].values, Xp, max_display=20, show=False)
        plt.title(f"h = {h} day(s) · {NAMES[m]}")
        plt.tight_layout()
        plt.savefig(OUT / f"fig_beeswarm_h{h}_{m}.png", dpi=200, bbox_inches="tight")
        plt.close()

        S, Xd = SH[(h, "lgbm")], XV[(h, "lgbm")]
        feats = [f for f in DEPENDENCE if f in Xd]
        fig, axs = plt.subplots(2, 3, figsize=(12, 6.5))
        for ax, f in zip(axs.ravel(), feats):
            ax.scatter(Xd[f], S[f], s=3, alpha=0.3)
            ax.axhline(0, color="grey", lw=0.8)
            ax.set_xlabel(f)
            ax.set_ylabel("SHAP (µg/m³)")
            if f.startswith(("hs_", "hsup_")):
                ax.set_xscale("symlog")
        fig.suptitle(f"h = {h} day(s) · LightGBM")
        plt.tight_layout()
        plt.savefig(OUT / f"fig_dependence_h{h}.png", dpi=200)
        plt.close()


def test_period(df, st, horizons, final):
    for h in horizons:
        X, y, meta = fe.build(df, st, h, fe.FINAL_GROUPS)
        tr, te = fe.final_masks(meta)
        if te.sum() == 0:
            print(f"h={h}: no test rows yet")
            continue
        m = final[h]
        _, St = ex.fit_explain(m, X[tr], y[tr], X[te])
        _, Sr = ex.fit_explain("ridge", X[tr], y[tr], X[te])
        Sr, mt = Sr.loc[St.index], meta[te].loc[St.index]
        for lvl in ("coarse", "concept"):
            T = pd.DataFrame({"ensemble": ex.concept_importance(0.5 * (St + Sr), lvl),
                              NAMES[m]: ex.concept_importance(St, lvl),
                              f"{NAMES[m]} haze": ex.concept_importance(St[haze_mask(mt)], lvl),
                              "Ridge": ex.concept_importance(Sr, lvl)}).fillna(0)
            T.sort_values(NAMES[m], ascending=False).round(3).to_csv(OUT / f"test2026_{lvl}_h{h}.csv",
                                                                    index_label=lvl)
        print(f"h={h}: test-period SHAP on {len(St)} rows", flush=True)


def main(horizons, db, part):
    OUT.mkdir(parents=True, exist_ok=True)
    final = final_trees()
    df, st = fe.load(db)
    if part in ("all", "validation"):
        validation(df, st, horizons, final)
    if part in ("all", "test"):
        test_period(df, st, horizons, final)
    print(f"finished · results in {OUT}", flush=True)


if __name__ == "__main__":
    ap = common_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    ap.add_argument("--part", choices=["all", "validation", "test"], default="all")
    a = ap.parse_args()
    main(a.horizons, a.db, a.part)
