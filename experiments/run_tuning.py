"""Hyperparameter tuning of the two ensemble members (sensitivity experiment vii; test period untouched).

Fixed structure: p = 0.5 ridge + 0.5 tree, no neighbour predictors, raw target, loss "none";
tree = LightGBM (h = 1), XGBoost (h = 3), random forest (h = 7).

Per lead time, evaluated with the four walk-forward folds:
  1) ridge: nine alpha values; the lowest mean RMSE is kept
  2) tree: Optuna TPE search (seed 42); the first trial is the default configuration;
     the objective is the mean RMSE of the ensemble (tuned ridge + candidate tree)
  3) tuned vs default ensemble, tree and ridge with the Diebold–Mariano test

Output: results/tuning/tuning.csv (summary), tuned_selected.csv (same columns as
experiments/final_selected.csv), preds_h{h}.pkl, optuna.db (resumable study storage).
    nohup python -u experiments/run_tuning.py > results/tuning.log 2>&1 &
"""
import argparse
import json
import time

from common import common_args, config

import numpy as np
import pandas as pd

import evaluate as ev
import features as fe
import models as md

OUT = config.OUT["tuning"]
TREE = {1: "lgbm", 3: "xgb", 7: "rf"}
N_TRIALS = {"lgbm": 40, "xgb": 40, "rf": 25}
ALPHAS = [0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]
DEFAULT = {"lgbm": dict(n_estimators=800, learning_rate=0.03, num_leaves=31, min_child_samples=40,
                        subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0, reg_alpha=1e-3),
           "xgb": dict(n_estimators=800, learning_rate=0.03, max_depth=6, min_child_weight=5,
                       subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0, gamma=0.0),
           "rf": dict(min_samples_leaf=5, max_features=0.4, max_samples=0.5, max_depth=0)}


def space(trial, m):
    s = trial.suggest_int, trial.suggest_float
    if m == "lgbm":
        return dict(n_estimators=s[0]("n_estimators", 200, 2000, log=True),
                    learning_rate=s[1]("learning_rate", 0.005, 0.1, log=True),
                    num_leaves=s[0]("num_leaves", 7, 127, log=True),
                    min_child_samples=s[0]("min_child_samples", 10, 300, log=True),
                    subsample=s[1]("subsample", 0.4, 1.0), colsample_bytree=s[1]("colsample_bytree", 0.2, 1.0),
                    reg_lambda=s[1]("reg_lambda", 1e-3, 100, log=True), reg_alpha=s[1]("reg_alpha", 1e-3, 10, log=True))
    if m == "xgb":
        return dict(n_estimators=s[0]("n_estimators", 200, 2000, log=True),
                    learning_rate=s[1]("learning_rate", 0.005, 0.1, log=True),
                    max_depth=s[0]("max_depth", 2, 10), min_child_weight=s[1]("min_child_weight", 1, 100, log=True),
                    subsample=s[1]("subsample", 0.4, 1.0), colsample_bytree=s[1]("colsample_bytree", 0.2, 1.0),
                    reg_lambda=s[1]("reg_lambda", 1e-3, 100, log=True), gamma=s[1]("gamma", 0.0, 10.0))
    if m == "rf":
        return dict(min_samples_leaf=s[0]("min_samples_leaf", 1, 100, log=True),
                    max_features=s[1]("max_features", 0.05, 0.8), max_samples=s[1]("max_samples", 0.2, 1.0),
                    max_depth=trial.suggest_categorical("max_depth", [0, 8, 12, 16, 24]))
    raise ValueError(m)


def to_model(m, p):
    """Optuna values -> model parameters (rf: max_depth 0 means unlimited)."""
    p = dict(p)
    if m == "rf":
        p["max_depth"] = None if p.get("max_depth", 0) in (0, None) else int(p["max_depth"])
        p["max_samples"] = min(float(p["max_samples"]), 1.0)
    return p


def cv_pred(model, X, y, meta, F, params):
    return {yr: md.predict_variant(model, X, y, meta, tr, te, params=params) for yr, tr, te in F}


def cv_rmse(P, Y):
    return float(np.mean([np.sqrt(np.mean((P[k] - Y[k]) ** 2)) for k in P]))


def main(horizons, db, trials=None):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df, st = fe.load(db)
    rows = []
    for h in horizons:
        m = TREE[h]
        X, y, meta = fe.build(df, st, h, fe.FINAL_GROUPS)
        F = fe.folds(meta)
        Y = {yr: y[te].to_numpy() for yr, tr, te in F}
        R = {}
        for a in ALPHAS:
            R[a] = cv_pred("ridge", X, y, meta, F, {"alpha": a})
            print(f"h={h} ridge alpha={a:<7g} RMSE {cv_rmse(R[a], Y):.3f}", flush=True)
        a_best = min(ALPHAS, key=lambda a: cv_rmse(R[a], Y))
        PR, PR0 = R[a_best], R[10]
        print(f"h={h}: alpha {a_best} selected (default 10)", flush=True)

        def objective(trial):
            s = time.time()
            PT = cv_pred(m, X, y, meta, F, to_model(m, space(trial, m)))
            ens = cv_rmse({k: 0.5 * PR[k] + 0.5 * PT[k] for k in PT}, Y)
            trial.set_user_attr("tree_rmse", cv_rmse(PT, Y))
            print(f"h={h} {m} trial {trial.number:3d}: ens {ens:.3f} · tree {trial.user_attrs['tree_rmse']:.3f} "
                  f"· {time.time() - s:4.0f}s · total {(time.time() - t0) / 60:5.1f} min", flush=True)
            return ens

        study = optuna.create_study(study_name=f"h{h}_{m}", storage=f"sqlite:///{OUT / 'optuna.db'}",
                                    load_if_exists=True, direction="minimize",
                                    sampler=optuna.samplers.TPESampler(seed=42))
        if not study.trials:
            study.enqueue_trial(DEFAULT[m])
        n = (trials or N_TRIALS[m]) - sum(t.state.name == "COMPLETE" for t in study.trials)
        if n > 0:
            study.optimize(objective, n_trials=n)
        best = to_model(m, study.best_params)

        PT, PT0 = cv_pred(m, X, y, meta, F, best), cv_pred(m, X, y, meta, F, to_model(m, DEFAULT[m]))
        D = pd.concat([meta[te].assign(fold=yr, y=Y[yr], ens_tuned=0.5 * PR[yr] + 0.5 * PT[yr],
                                       ens_default=0.5 * PR0[yr] + 0.5 * PT0[yr], tree_tuned=PT[yr],
                                       tree_default=PT0[yr], ridge_tuned=PR[yr], ridge_default=PR0[yr])
                       for yr, tr, te in F], ignore_index=True)
        D.to_pickle(OUT / f"preds_h{h}.pkl")
        out = {"h": h, "tree": m, "alpha": a_best, "params": json.dumps(best)}
        for k in ("ridge", "tree", "ens"):
            rm = lambda c: D.groupby("fold").apply(lambda d: np.sqrt(np.mean((d[c] - d.y) ** 2))).mean()
            s, p, _, _ = ev.dm_test(D, f"{k}_tuned", f"{k}_default", h)
            out.update({f"{k}_default": rm(f"{k}_default"), f"{k}_tuned": rm(f"{k}_tuned"), f"{k}_DM": s, f"{k}_p": p})
        rows.append(out)
        print(pd.Series(out).to_string(), flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "tuning.csv", index=False)
    sel = []
    for r in T.itertuples():
        pr = json.dumps({"alpha": r.alpha})
        sel += [dict(h=r.h, role="ens", ridge_target="raw", ridge_logfire=False, tree=r.tree, tree_b="none",
                     tree_target="raw", w=0.5, RMSE_cv=r.ens_tuned, ridge_params=pr, tree_params=r.params),
                dict(h=r.h, role="tree", tree=r.tree, tree_b="none", tree_target="raw", w=0.0,
                     RMSE_cv=r.tree_tuned, tree_params=r.params),
                dict(h=r.h, role="ridge", ridge_target="raw", ridge_logfire=False, w=1.0,
                     RMSE_cv=r.ridge_tuned, ridge_params=pr)]
    pd.DataFrame(sel).to_csv(OUT / "tuned_selected.csv", index=False)
    print(T.drop(columns="params").round(3).to_string(index=False))
    print(f"finished · {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = common_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    ap.add_argument("--trials", type=int, default=None, help="trials per lead time (default lgbm/xgb 40, rf 25)")
    a = ap.parse_args()
    main(a.horizons, a.db, a.trials)
