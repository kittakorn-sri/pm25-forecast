"""Collect every result into results/REPORT.md (tables are plain Markdown and can be copied as text).

Sections are written only for the experiments that have been run, so the report can be rebuilt at
any stage:  python experiments/make_report.py
"""
import argparse
from pathlib import Path

from common import config

import numpy as np
import pandas as pd

import evaluate as ev
import models as md

OUT = config.OUT
TREE = ["lgbm", "xgb", "cat", "rf", "et"]
NAMES = {"persistence": "Persistence", "climatology": "Climatology", "ridge": "Ridge", "lgbm": "LightGBM",
         "xgb": "XGBoost", "cat": "CatBoost", "rf": "RF", "et": "ExtraTrees",
         **{f"ens-{m}": f"Ridge + {n}" for m, n in (("lgbm", "LightGBM"), ("xgb", "XGBoost"), ("cat", "CatBoost"),
                                                     ("rf", "RF"), ("et", "ExtraTrees"))}}
SHOW = ["RMSE", "MAE", "skill", "RMSE_high", "bias_high", "POD", "FAR", "CSI"]


# ---------------------------------------------------------------- formatting
def md_table(df, digits=3, index=True):
    if df is None or len(df) == 0:
        return "_Not run yet._"
    if index:
        df = df.copy()
        if isinstance(df.index, pd.MultiIndex):
            df.index.names = [n or "" for n in df.index.names]
        elif df.index.name in (None, "index", "Unnamed: 0"):
            df.index.name = ""
    d = df.reset_index() if index else df
    num = {c: pd.api.types.is_numeric_dtype(d[c]) and not pd.api.types.is_bool_dtype(d[c]) for c in d.columns}
    whole = {c: num[c] and bool(np.all(np.mod(d[c].dropna().astype(float), 1) == 0)) for c in d.columns}

    def f(v, c):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return ""
        if num[c]:
            return f"{int(v)}" if whole[c] else f"{float(v):.{digits}f}"
        return str(v)
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "|".join("---:" if num[c] else "---" for c in d.columns) + "|"
    rows = ["| " + " | ".join(f(v, c) for v, c in zip(row, d.columns)) + " |" for row in d.itertuples(index=False)]
    return "\n".join([head, sep] + rows)


def dm_str(D, a, b, h):
    s, p, _, _ = ev.dm_test(D, a, b, h)
    return "" if np.isnan(s) else f"{s:.2f}{ev.stars(p)}"


def cv_rmse(D, col):
    return D.groupby("fold").apply(lambda d: np.sqrt(np.mean((d[col] - d.y) ** 2))).mean()


def final_pairs():
    s = pd.read_csv(config.FINAL_SELECTED)
    return dict(s[s.role == "ens"][["h", "tree"]].values)


def preds(kind, h, exps):
    d = OUT[kind] / "preds"
    return ev.load_preds(d, h, exps) if d.exists() else pd.DataFrame()


def joined(h, parts):
    """Merge forecasts from several result folders on (station, target date). parts: {kind: [exp, ...]}"""
    out = None
    for kind, exps in parts.items():
        D = preds(kind, h, exps)
        if D.empty:
            continue
        keep = ["station_code", "target_date", "fold", "y", "persistence"] if out is None else ["station_code", "target_date"]
        D = D[keep + exps].rename(columns={e: f"{kind}:{e}" for e in exps})
        out = D if out is None else out.merge(D, on=["station_code", "target_date"])
    return out


def pct_dm_table(h_list, pairs):
    """pairs: {label: (kind_a, exp_a, kind_b, exp_b)} -> % RMSE change of a vs b and DM."""
    rows = []
    for h in h_list:
        for label, (ka, a, kb, b) in pairs.items():
            parts = {}
            for k, e in ((ka, a), (kb, b)):
                if e not in parts.setdefault(k, []):
                    parts[k].append(e)
            D = joined(h, parts)
            ca, cb = f"{ka}:{a}", f"{kb}:{b}"
            if D is None or ca not in D or cb not in D or D[ca].isna().all() or D[cb].isna().all():
                continue
            ra, rb = cv_rmse(D, ca), cv_rmse(D, cb)
            rows.append({"h": h, "comparison": label, "RMSE": ra, "reference RMSE": rb,
                         "change %": 100 * (ra / rb - 1), "DM": dm_str(D, ca, cb, h)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- sections
def section_walkforward(L):
    f = OUT["walkforward"] / "metrics.csv"
    if not f.exists():
        return
    M = pd.read_csv(f)
    hs = sorted(M.h.unique())
    L.append("## 1. Walk-forward validation (2022–2025, four folds)\n")
    L.append("Mean over folds; no neighbour predictors, loss = none. skill = 1 − RMSE / RMSE(persistence). "
             "RMSE_high and bias_high: days with observed PM2.5 ≥ 37.5 µg/m³. POD/FAR/CSI at 37.5 µg/m³.\n")
    base = M[(M.nb == "none") & (M.b == "none")]
    for season, title in (("all", "Whole year"), ("haze", "Haze season (Jan–Apr)")):
        S = ev.summarize(base, season)
        S["model"] = S.model.map(NAMES).fillna(S.model)
        order = list(NAMES.values())
        S["o"] = S.model.map({n: i for i, n in enumerate(order)})
        for h in hs:
            T = S[S.h == h].sort_values("o").set_index("model")
            T.insert(1, "RMSE_sd", T.pop("RMSE_sd"))
            L.append(f"### {title}, h = {h}\n\n" + md_table(T[["RMSE", "RMSE_sd"] + SHOW[1:] + ["folds"]]) + "\n")

    fp = final_pairs()
    L.append("### Diebold–Mariano tests of the final ensemble (negative = ensemble more accurate; * p < 0.05, ** p < 0.01)\n")
    rows = []
    for h in hs:
        t = fp.get(h)
        if t is None:
            continue
        D = preds("walkforward", h, [f"none_ens-{t}_none", f"none_{t}_none", "none_ridge_none", "climatology"])
        e = f"none_ens-{t}_none"
        rows.append({"h": h, "ensemble": NAMES[f"ens-{t}"], "vs tree": dm_str(D, e, f"none_{t}_none", h),
                     "vs ridge": dm_str(D, e, "none_ridge_none", h), "vs persistence": dm_str(D, e, "persistence", h),
                     "vs climatology": dm_str(D, e, "climatology", h)})
    L.append(md_table(pd.DataFrame(rows), index=False) + "\n")

    L.append("### Ensembles with every tree model (RMSE, mean of folds)\n")
    S = ev.summarize(base)
    T = S[S.model.str.startswith("ens-") | S.model.isin(TREE + ["ridge"])].pivot(index="model", columns="h", values="RMSE")
    T = T.reindex([k for k in NAMES if k in T.index])
    T.index = T.index.map(NAMES)
    L.append(md_table(T.rename(columns=lambda c: f"h={c}")) + "\n")


def section_sensitivity(L):
    hs = config.HORIZONS
    have = {k: (OUT[k] / "metrics.csv").exists() for k in OUT}
    if not have["walkforward"]:
        return
    L.append("## 2. Sensitivity experiments (walk-forward folds)\n")
    L.append("change % = 100 × (RMSE / reference RMSE − 1), RMSE averaged over folds; "
             "DM < 0: the variant is more accurate than the reference.\n")
    models = ["ridge"] + TREE

    if have["legacy"]:
        pairs = {NAMES[m]: ("walkforward", f"none_{m}_none", "legacy", f"none_{m}_none") for m in models + [f"ens-{t}" for t in TREE]}
        L.append("### (i) New predictors (ventilation, dry days, 3-day fire sums and changes, upwind fire) vs the earlier set\n")
        L.append(md_table(pct_dm_table(hs, pairs), index=False) + "\n")

    pairs = {NAMES[m]: ("walkforward", f"nbw_{m}_none", "walkforward", f"none_{m}_none") for m in models + ["ens-" + t for t in TREE]}
    T = pct_dm_table(hs, pairs)
    if len(T):
        L.append("### (ii) Upwind/downwind neighbour-station PM2.5 (nbw) vs none\n")
        L.append(md_table(T, index=False) + "\n")

    M = pd.read_csv(OUT["walkforward"] / "metrics.csv")
    rows = []
    for b in [x for x in md.B_SETS]:
        for m in ("lgbm", "xgb", "cat"):
            for h in hs:
                a = M[(M.exp == f"none_{m}_{b}") & (M.h == h)]
                r = M[(M.exp == f"none_{m}_none") & (M.h == h)]
                if a.empty or r.empty:
                    continue
                aa, rr = a[a.season == "all"], r[r.season == "all"]
                D = preds("walkforward", h, [f"none_{m}_{b}", f"none_{m}_none"])
                rows.append({"h": h, "model": NAMES[m], "loss": b, "change %": 100 * (aa.RMSE.mean() / rr.RMSE.mean() - 1),
                             "DM": dm_str(D, f"none_{m}_{b}", f"none_{m}_none", h),
                             "bias_high": aa.bias_high.mean(), "bias_high (none)": rr.bias_high.mean(),
                             "FAR": aa.FAR.mean(), "FAR (none)": rr.FAR.mean()})
    if rows:
        L.append("### (iii) Quantile loss and log target vs squared error\n")
        L.append(md_table(pd.DataFrame(rows), index=False) + "\n")

    if have["sensitivity"]:
        pairs = {"ridge, log fire": ("sensitivity", "ridge_raw_logfire", "sensitivity", "ridge_raw"),
                 "ridge, climatology departure": ("sensitivity", "ridge_clim", "sensitivity", "ridge_raw"),
                 "ridge, persistence departure": ("sensitivity", "ridge_persist", "sensitivity", "ridge_raw")}
        for m in TREE:
            pairs[f"{NAMES[m]}, climatology departure"] = ("sensitivity", f"{m}_clim", "walkforward", f"none_{m}_none")
            pairs[f"{NAMES[m]}, persistence departure"] = ("sensitivity", f"{m}_persist", "walkforward", f"none_{m}_none")
        L.append("### (iv–v) Log-transformed fire predictors and departure targets\n")
        L.append(md_table(pct_dm_table(hs, pairs), index=False) + "\n")

    fp = final_pairs()
    rows, wrows = [], []
    for h in hs:
        t = fp.get(h)
        D = preds("walkforward", h, ["none_ridge_none"] + [f"none_{m}_none" for m in TREE])
        if D.empty or D[[f"none_{m}_none" for m in TREE]].isna().any().any():
            continue
        D["final"] = 0.5 * D.none_ridge_none + 0.5 * D[f"none_{t}_none"]
        D["trees5"] = D[[f"none_{m}_none" for m in TREE]].mean(axis=1)
        D["all6"] = D[["none_ridge_none"] + [f"none_{m}_none" for m in TREE]].mean(axis=1)
        for c, label in (("trees5", "mean of five tree models"), ("all6", "mean of all six models")):
            rows.append({"h": h, "combination": label, "RMSE": cv_rmse(D, c), "final RMSE": cv_rmse(D, "final"),
                         "DM vs final": dm_str(D, c, "final", h)})
        for w in np.round(np.arange(0, 1.01, 0.1), 1):
            D["_w"] = w * D.none_ridge_none + (1 - w) * D[f"none_{t}_none"]
            wrows.append({"h": h, "w": w, "RMSE": cv_rmse(D, "_w")})
    if rows:
        L.append("### (vi) Other combinations vs the final two-model ensemble\n")
        L.append(md_table(pd.DataFrame(rows), index=False) + "\n")
        W = pd.DataFrame(wrows).pivot(index="w", columns="h", values="RMSE").rename(columns=lambda c: f"h={c}")
        L.append("Ridge weight w in w × ridge + (1 − w) × tree (final pair per lead time):\n\n" + md_table(W) + "\n")

    if (OUT["tuning"] / "tuning.csv").exists():
        T = pd.read_csv(OUT["tuning"] / "tuning.csv").drop(columns="params")
        L.append("### (vii) Hyperparameter tuning (Optuna) — tuned vs default, mean RMSE of folds\n")
        L.append(md_table(T, index=False) + "\n")

    if have["sensitivity"]:
        pairs = {NAMES[m]: ("sensitivity", f"{m}_raw_nocountry", ("sensitivity", "ridge_raw") if m == "ridge"
                            else ("walkforward", f"none_{m}_none")) for m in ["ridge", "lgbm", "xgb", "rf"]}
        pairs = {k: (a, b, *c) for k, (a, b, c) in pairs.items()}
        L.append("### (viii) Country-level fire counts removed\n")
        L.append(md_table(pct_dm_table(hs, pairs), index=False) + "\n")


def section_final(L):
    f = OUT["final_test"] / "metrics.csv"
    if not f.exists():
        return
    R = pd.read_csv(f)
    L.append("## 3. Final test (January–June 2026, run once)\n")
    order = {m: i for i, m in enumerate(["persistence", "climatology", "ridge", "tree", "ens"])}
    for season, title in (("all", "January–June"), ("haze", "Haze season (Jan–Apr)")):
        T = R[R.season == season].assign(o=lambda d: d.model.map(order)).sort_values(["h", "o"])
        L.append(f"### {title}\n\n" + md_table(T.set_index(["h", "model"])[["n"] + SHOW]) + "\n")
    f = OUT["final_test"] / "dm.csv"
    if f.exists():
        D = pd.read_csv(f)
        D["DM"] = [f"{s:.2f}{ev.stars(p)}" for s, p in zip(D.DM, D.p)]
        L.append("### Diebold–Mariano on the test period\n\n"
                 + md_table(D.pivot(index=["h", "model"], columns="reference", values="DM").fillna("")) + "\n")


def section_shap(L):
    d = OUT["shap"]
    if not list(d.glob("concept_h*.csv")):
        return
    L.append("## 4. Feature importance (SHAP, validation year 2025)\n")
    L.append("Concept share = mean |sum of SHAP values within the concept| as % of the total. "
             "Tree mean/SD over CatBoost, XGBoost, LightGBM, RF and ExtraTrees.\n")
    if (d / "coarse.csv").exists():
        L.append("### Coarse groups (mean of five tree models, %)\n\n" + md_table(pd.read_csv(d / "coarse.csv", index_col=0), 1) + "\n")
    if (d / "rank_agreement.csv").exists():
        L.append("Mean Spearman correlation of concept ranks between tree models: "
                 + ", ".join(f"h={int(h)} {v:.2f}" for h, v in pd.read_csv(d / "rank_agreement.csv").values) + "\n")
    f = d / "season_abs_coarse.csv"
    if f.exists():
        C = pd.read_csv(f).pivot(index="group", columns="h", values=["haze", "non_haze", "ratio"])
        C.columns = [f"{a} h={b}" for a, b in C.columns]
        L.append("### Coarse groups, mean |SHAP| in µg/m³, haze (Jan–Apr) vs other months\n\n" + md_table(C, 2) + "\n")
    for h in config.HORIZONS:
        f = d / f"concept_h{h}.csv"
        if f.exists():
            I = pd.read_csv(f, index_col=0)
            L.append(f"### Concepts, h = {h} (%)\n\n" + md_table(I, 1) + "\n")
        f = d / f"season_abs_h{h}.csv"
        if f.exists():
            L.append(f"Mean |SHAP| in µg/m³, haze vs non-haze season, h = {h} (top 10):\n\n"
                     + md_table(pd.read_csv(f, index_col=0).head(10), 2) + "\n")
    for h in config.HORIZONS:
        f = d / f"test2026_coarse_h{h}.csv"
        if f.exists():
            L.append(f"### Test period 2026, final models, coarse groups, h = {h} (%)\n\n"
                     + md_table(pd.read_csv(f, index_col=0), 1) + "\n")
    fp = final_pairs()
    final_bee = {f"fig_beeswarm_h{h}_{t}.png" for h, t in fp.items()}
    figs = [p for p in sorted(d.glob("fig_*.png"))
            if not p.name.startswith("fig_beeswarm_") or p.name in final_bee]
    stale = sorted(p.name for p in d.glob("fig_beeswarm_*.png") if p.name not in final_bee)
    if stale:
        print("! beeswarm figures of models that are not in final_selected.csv (delete before pushing):",
              ", ".join(stale))
    if figs:
        L.append("### Figures\n\n" + "\n".join(f"![{p.stem}](shap/{p.name})" for p in figs) + "\n")


def main(out=config.RESULTS / "REPORT.md"):
    sel = pd.read_csv(config.FINAL_SELECTED)
    L = ["# Results\n",
         "Generated by `experiments/make_report.py` from the files in `results/`.\n",
         "Locked configuration (`experiments/final_selected.csv`):\n\n" + md_table(sel, 3, index=False) + "\n"]
    for f in (section_walkforward, section_sensitivity, section_final, section_shap):
        try:
            f(L)
        except Exception as e:                       # keep the rest of the report
            L.append(f"\n> {f.__name__} skipped: {type(e).__name__}: {e}\n")
    Path(out).write_text("\n".join(L), encoding="utf-8")
    print(f"written: {out}")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    main()
