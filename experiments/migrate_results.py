"""Copy results produced by the earlier notebook-based code into the folder layout of this repository.

Earlier layout (results/)            -> this repository (results/)
  05b_metrics.csv, 05b_preds/          walkforward/metrics.csv, walkforward/preds/   (exp "full_none_lgbm_none" -> "none_lgbm_none")
  05c_metrics.csv, 05c_preds/          sensitivity/metrics.csv, sensitivity/preds/
  05d_tuning.csv, 05d_selected.csv,    tuning/tuning.csv, tuning/tuned_selected.csv,
  05d_preds_h*.pkl, 05d_optuna.db      tuning/preds_h*.pkl, tuning/optuna.db
  07_test_metrics.csv, 07_test_preds/  final_test/metrics.csv, final_test/preds_h*.pkl (model labels -> ens/tree/ridge)
  06_concept_h*.csv, 06_importance_*,  shap/concept_h*.csv, shap/feature_h*.csv,
  06_test2026_*, figs/06_*.png         shap/test2026_*.csv, shap/fig_*.png

Files are copied, never moved or deleted.
    python experiments/migrate_results.py /path/to/old/results
"""
import argparse
import re
import shutil
from pathlib import Path

from common import config

import pandas as pd


OUT = config.OUT


def _exp(e):
    return e[len("full_"):] if e.startswith("full_") else e


def copy_preds(src, dst, rename=None):
    if not src.exists():
        return 0
    n = 0
    for d in sorted(src.glob("h*_*")):
        t = dst / d.name
        t.mkdir(parents=True, exist_ok=True)
        for f in d.iterdir():
            name = f.name
            if rename and f.suffix == ".npy":
                name = rename(f.stem) + ".npy"
            if not (t / name).exists():
                shutil.copy2(f, t / name)
                n += 1
    return n


def metrics(src, dst, fix=None):
    if not src.exists():
        return False
    M = pd.read_csv(src)
    if fix:
        M = fix(M)
    dst.parent.mkdir(parents=True, exist_ok=True)
    M.to_csv(dst, index=False)
    return True


def role(label):
    m = re.match(r"(ens|tree|ridge):", str(label))
    return m.group(1) if m else label


def main(old):
    old = Path(old)
    log = []

    def wf(M):
        M = M.drop(columns=[c for c in ("featureset",) if c in M])
        M["exp"] = M.exp.map(_exp)
        return M

    if metrics(old / "05b_metrics.csv", OUT["walkforward"] / "metrics.csv", wf):
        log.append(f"walkforward: metrics + {copy_preds(old / '05b_preds', OUT['walkforward'] / 'preds', _exp)} files")
    if metrics(old / "05c_metrics.csv", OUT["sensitivity"] / "metrics.csv"):
        log.append(f"sensitivity: metrics + {copy_preds(old / '05c_preds', OUT['sensitivity'] / 'preds')} files")
    for a, b in (("05d_tuning.csv", "tuning.csv"), ("05d_selected.csv", "tuned_selected.csv"), ("05d_optuna.db", "optuna.db")):
        if (old / a).exists():
            OUT["tuning"].mkdir(parents=True, exist_ok=True)
            shutil.copy2(old / a, OUT["tuning"] / b)
            log.append(f"tuning: {b}")
    for f in old.glob("05d_preds_h*.pkl"):
        shutil.copy2(f, OUT["tuning"] / f.name.replace("05d_", ""))

    def ft(M):
        M["model"] = M.model.map(role)
        return M

    if metrics(old / "07_test_metrics.csv", OUT["final_test"] / "metrics.csv", ft):
        from run_final_test import dm_rows
        dms = []
        for f in sorted((old / "07_test_preds").glob("h*_all.pkl")):
            D = pd.read_pickle(f)
            D = D.rename(columns={c: role(c) for c in D.columns})
            D.to_pickle(OUT["final_test"] / f.name.replace("_all", "").replace("h", "preds_h", 1))
            dms += dm_rows(D, int(f.name[1:].split("_")[0]))
        pd.DataFrame(dms).to_csv(OUT["final_test"] / "dm.csv", index=False)
        log.append("final_test: metrics, predictions and Diebold–Mariano tests")

    OUT["shap"].mkdir(parents=True, exist_ok=True)
    for pat, rep in (("06_concept_h*.csv", ("06_concept", "concept")), ("06_importance_h*.csv", ("06_importance", "feature")),
                     ("06_test2026_*.csv", ("06_test2026", "test2026"))):
        for f in old.glob(pat):
            shutil.copy2(f, OUT["shap"] / f.name.replace(*rep))
            log.append(f"shap: {f.name}")
    for f in (old / "figs").glob("06_*.png"):
        shutil.copy2(f, OUT["shap"] / ("fig_" + f.name[3:]))
    print("\n".join(log) or "nothing found")
    print("Note: results of the earlier 05 run (featureset 'full') are not copied automatically; "
          "rerun  python experiments/run_walkforward.py --legacy  for sensitivity experiment (i).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("old_results")
    main(ap.parse_args().old_results)
