"""Main experiment: expanding-window walk-forward validation on 2022-2025 (the 2026 test period is not used).

Folds (config.WALK_FORWARD): train on target dates 2019..Y-1, evaluate on year Y = 2022, 2023, 2024, 2025.

Factorial design
  neighbour stations   none | nbw (upwind / downwind neighbour PM2.5)
  loss / target        none | quantile_0.6 | quantile_0.7 | log_quantile_0.6   (quantile: LightGBM, XGBoost, CatBoost)
  models               ridge, lgbm, xgb, cat, rf, et
  ens-{tree}           0.5 x ridge + 0.5 x tree (both with loss "none")
  references           persistence, climatology
Experiment names: {nb}_{model}_{loss}, e.g. none_lgbm_none, nbw_ens-rf_none.

--legacy runs ridge, the five tree models and their ensembles without the predictors added during
development (features.is_new_predictor) for sensitivity experiment (i); results go to results/legacy/.

Output: results/walkforward/metrics.csv and results/walkforward/preds/ (or results/legacy/).
Resumable: finished experiments are skipped.
    nohup python -u experiments/run_walkforward.py > results/walkforward.log 2>&1 &
"""
import argparse
import time

from common import Results, common_args, config

import numpy as np

import features as fe
import models as md

TREE = ["lgbm", "xgb", "cat", "rf", "et"]
LOSSES = ["none", "quantile_0.6", "quantile_0.7", "log_quantile_0.6"]


def plan(legacy=False, models=None):
    """(exp, nb, model, loss); an ensemble is listed after its two members."""
    jobs = [("persistence", "none", "persistence", "none"), ("climatology", "none", "climatology", "none")]
    for nb in (["none"] if legacy else ["none", "nbw"]):
        jobs.append((f"{nb}_ridge_none", nb, "ridge", "none"))
        for m in TREE:
            for b in (["none"] if legacy else LOSSES):
                if md.b_supported(m, b):
                    jobs.append((f"{nb}_{m}_{b}", nb, m, b))
        jobs += [(f"{nb}_ens-{m}_none", nb, f"ens-{m}", "none") for m in TREE]
    keep = lambda model: models is None or model.removeprefix("ens-") in models or model in ("persistence", "climatology")
    return [j for j in jobs if keep(j[2])]


def main(horizons, db, legacy=False, models=None):
    res = Results(config.OUT["legacy" if legacy else "walkforward"])
    jobs = plan(legacy, models)
    print(f"{cpu_msg()} · {len(jobs) * len(horizons) * len(config.WALK_FORWARD)} runs · {len(res.done)} done",
          flush=True)
    df, st = fe.load(db)
    for h in horizons:
        data = {"none": fe.build(df, st, h, fe.FINAL_GROUPS, legacy=legacy)}
        if not legacy:
            data["nbw"] = fe.build(df, st, h, fe.NBW_GROUPS)
        X0, y0, meta0 = data["none"]
        print(f"h={h}: {X0.shape[1]} predictors" + ("" if legacy else f" ({data['nbw'][0].shape[1]} with nbw)"),
              flush=True)
        for fold, tr, te in fe.folds(meta0):
            yte, mte, pp = y0[te].to_numpy(), meta0[te], X0["pm25_lag0"][te].to_numpy()
            res.fold_dir(h, fold, mte, yte, pp)
            for exp, nb, model, b in jobs:
                if res.is_done(exp, h, fold):
                    continue
                t = time.time()
                X, y, meta = data[nb]
                if model == "persistence":
                    p = pp
                elif model == "climatology":
                    p = md.climatology(y[tr], meta[tr], mte)
                elif model.startswith("ens-"):
                    p = 0.5 * (res.load(h, fold, f"{nb}_ridge_none") + res.load(h, fold, f"{nb}_{model[4:]}_none"))
                else:
                    p, _ = md.fit_predict(model, X[tr], y[tr], X[te], **md.B_SETS.get(b, {}))
                res.save(exp, h, fold, p, yte, mte, pp, {"nb": nb, "model": model, "b": b}, time.time() - t)
    print("finished", flush=True)


def cpu_msg():
    return f"{md.N_JOBS} CPU threads"


if __name__ == "__main__":
    ap = common_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    ap.add_argument("--legacy", action="store_true", help="earlier predictor set (sensitivity experiment i)")
    ap.add_argument("--models", nargs="+", default=None, help="subset of: ridge " + " ".join(TREE))
    a = ap.parse_args()
    main(a.horizons, a.db, a.legacy, a.models)
