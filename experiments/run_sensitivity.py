"""Sensitivity experiments on the same walk-forward folds (no neighbour predictors, loss "none").

  logfire     fire predictors transformed with sign(x) * log(1 + |x|)                 ridge only
  clim        target y(t+h) - climatology of the target day (+ climatology as predictor)   ridge and trees
  persist     target y(t+h) - PM2.5 of day t                                          ridge and trees
  nocountry   country-level fire counts (hs400_*, hs_r*_foreign) removed               ridge, lgbm, xgb, rf

Experiment names: {model}_{target}[_logfire] and {model}_raw_nocountry. Raw-target tree forecasts are
taken from the main experiment (results/walkforward), so run run_walkforward.py first.
Ensemble weights and combinations are evaluated from the saved forecasts in make_report.py.

Output: results/sensitivity/metrics.csv and results/sensitivity/preds/. Resumable.
    nohup python -u experiments/run_sensitivity.py > results/sensitivity.log 2>&1 &
"""
import argparse
import time

from common import Results, common_args, config

import features as fe
import models as md

TREE = ["lgbm", "xgb", "cat", "rf", "et"]
NOCOUNTRY_MODELS = ["ridge", "lgbm", "xgb", "rf"]


def is_country(c):
    return c.startswith("hs400_") or c.endswith("_foreign_lag0")


def plan(models=None):
    """(exp, model, target, logfire, nocountry)"""
    jobs = [(f"ridge_{t}" + ("_logfire" if lf else ""), "ridge", t, lf, False)
            for t in ("raw", "clim", "persist") for lf in (False, True)]
    jobs += [(f"{m}_{t}", m, t, False, False) for m in TREE for t in ("clim", "persist")]
    jobs += [(f"{m}_raw_nocountry", m, "raw", False, True) for m in NOCOUNTRY_MODELS]
    return [j for j in jobs if models is None or j[1] in models]


def main(horizons, db, models=None):
    res = Results(config.OUT["sensitivity"])
    jobs = plan(models)
    print(f"{md.N_JOBS} CPU threads · {len(jobs) * len(horizons) * len(config.WALK_FORWARD)} runs "
          f"· {len(res.done)} done", flush=True)
    df, st = fe.load(db)
    for h in horizons:
        X, y, meta = fe.build(df, st, h, fe.FINAL_GROUPS)
        Xnc = X[[c for c in X.columns if not is_country(c)]]
        for fold, tr, te in fe.folds(meta):
            yte, mte, pp = y[te].to_numpy(), meta[te], X["pm25_lag0"][te].to_numpy()
            res.fold_dir(h, fold, mte, yte, pp)
            for exp, model, target, lf, nc in jobs:
                if res.is_done(exp, h, fold):
                    continue
                t = time.time()
                p = md.predict_variant(model, Xnc if nc else X, y, meta, tr, te, target, lf)
                res.save(exp, h, fold, p, yte, mte, pp,
                         {"model": model, "target": target, "logfire": lf, "nocountry": nc}, time.time() - t)
    print("finished", flush=True)


if __name__ == "__main__":
    ap = common_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    ap.add_argument("--models", nargs="+", default=None)
    a = ap.parse_args()
    main(a.horizons, a.db, a.models)
