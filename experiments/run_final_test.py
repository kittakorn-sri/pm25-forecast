"""Final evaluation on the held-out test period (target dates 2026-01-01 to 2026-06-30). Run once.

Reads the locked configuration from experiments/final_selected.csv (fixed before the test period was
opened; do not change predictors, models or settings after seeing these results).
- models are trained on target dates 2019-01-01 to 2025-12-31
- per lead time: ens (w ridge + (1 - w) tree), tree, ridge, persistence and climatology
- metrics for the whole period and the haze season (Jan-Apr); Diebold–Mariano vs persistence,
  ridge and the tree model

Output: results/final_test/metrics.csv, dm.csv, preds_h{h}.pkl
    python experiments/run_final_test.py
"""
import argparse
import json
import time

from common import common_args, config

import pandas as pd

import evaluate as ev
import features as fe
import models as md

OUT = config.OUT["final_test"]


def read_selected(path=config.FINAL_SELECTED):
    sel = pd.read_csv(path)
    for c in ("ridge_params", "tree_params"):
        if c not in sel:
            sel[c] = None
    sel["ridge_logfire"] = sel["ridge_logfire"].astype(str).str.lower().eq("true")
    return sel


def _params(s):
    return json.loads(s) if isinstance(s, str) and s else {}


def dm_rows(D, h):
    """Diebold–Mariano of each model against persistence, ridge and the tree model."""
    out = []
    for a in ("ens", "tree", "ridge", "climatology"):
        for b in ("persistence", "ridge", "tree"):
            if a != b and a in D and b in D:
                s, p, n, _ = ev.dm_test(D, a, b, h)
                out.append({"h": h, "model": a, "reference": b, "DM": s, "p": p, "days": n})
    return out


def main(horizons, db, selected=config.FINAL_SELECTED):
    OUT.mkdir(parents=True, exist_ok=True)
    sel = read_selected(selected)
    print(sel.to_string(index=False))
    df, st = fe.load(db)
    rows, dms = [], []
    for h in horizons:
        X, y, meta = fe.build(df, st, h, fe.FINAL_GROUPS)
        tr, te = fe.final_masks(meta)
        if te.sum() == 0:
            print(f"h={h}: no test rows in the database yet")
            continue
        mte, yte, pp = meta[te].reset_index(drop=True), y[te].to_numpy(), X["pm25_lag0"][te].to_numpy()
        P = {"persistence": pp, "climatology": md.climatology(y[tr], meta[tr], meta[te])}
        cache = {}

        def get(model, target, lf, b, params):
            key = (model, target, bool(lf), b, json.dumps(_params(params), sort_keys=True))
            if key not in cache:
                t0 = time.time()
                cache[key] = md.predict_variant(model, X, y, meta, tr, te, target, bool(lf), b, _params(params))
                print(f"h={h} {key[:4]} · {time.time() - t0:.0f}s", flush=True)
            return cache[key]

        for r in sel[sel.h == h].itertuples():
            p = 0.0
            if r.w > 0:
                p = p + r.w * get("ridge", r.ridge_target, r.ridge_logfire, "none", r.ridge_params)
            if r.w < 1:
                p = p + (1 - r.w) * get(r.tree, r.tree_target, False, r.tree_b, r.tree_params)
            P[r.role] = p
        for name, p in P.items():
            for season, v in md.evaluate(yte, p, mte, pp).iterrows():
                rows.append({"h": h, "model": name, "season": season, **v.to_dict()})
        D = mte.assign(y=yte, **P)
        D.to_pickle(OUT / f"preds_h{h}.pkl")
        dms += dm_rows(D, h)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(dms).to_csv(OUT / "dm.csv", index=False)
    show = ["RMSE", "MAE", "skill", "RMSE_high", "bias_high", "POD", "FAR", "CSI"]
    for season in ("all", "haze"):
        print(f"\n{season}:")
        print(R[R.season == season].set_index(["h", "model"])[show].round(3).to_string())
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    ap = common_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    ap.add_argument("--selected", default=str(config.FINAL_SELECTED))
    a = ap.parse_args()
    main(a.horizons, a.db, a.selected)
