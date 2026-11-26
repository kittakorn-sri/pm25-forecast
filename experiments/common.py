"""Helpers shared by the experiment scripts: import path, resumable result files, fold predictions."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import cpu                      # noqa: E402
cpu.set_env()

import numpy as np              # noqa: E402
import pandas as pd             # noqa: E402

import config                   # noqa: E402
import models as md             # noqa: E402


class Results:
    """Append-only metrics CSV plus one .npy prediction file per experiment and fold.

    out/metrics.csv              one row per experiment x horizon x fold x season (all / haze / non_haze)
    out/preds/h{h}_{fold}/       meta.pkl (station, dates, y, persistence) and {exp}.npy
    Finished (exp, h, fold) combinations are skipped, so an interrupted run can simply be restarted."""

    def __init__(self, out):
        self.out = Path(out)
        self.csv = self.out / "metrics.csv"
        self.pred = self.out / "preds"
        self.pred.mkdir(parents=True, exist_ok=True)
        self.done = set()
        if self.csv.exists():
            d = pd.read_csv(self.csv, usecols=["exp", "h", "fold"])
            self.done = set(zip(d.exp, d.h, d.fold))
        self.t0 = time.time()

    def fold_dir(self, h, fold, meta_te, y_te, persistence):
        d = self.pred / f"h{h}_{fold}"
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "meta.pkl").exists():
            meta_te.reset_index(drop=True).assign(y=np.asarray(y_te), persistence=np.asarray(persistence)) \
                .to_pickle(d / "meta.pkl")
        return d

    def is_done(self, exp, h, fold):
        return (exp, h, fold) in self.done

    def load(self, h, fold, exp):
        return np.load(self.pred / f"h{h}_{fold}" / f"{exp}.npy")

    def save(self, exp, h, fold, p, y_te, meta_te, persistence, info, sec, label=""):
        np.save(self.pred / f"h{h}_{fold}" / f"{exp}.npy", np.asarray(p, np.float32))
        ev = md.evaluate(y_te, p, meta_te, persistence)
        rows = [{"exp": exp, **info, "h": h, "fold": fold, "season": s, **r.to_dict(), "sec": round(sec, 1)}
                for s, r in ev.iterrows()]
        pd.DataFrame(rows).to_csv(self.csv, mode="a", header=not self.csv.exists(), index=False)
        self.done.add((exp, h, fold))
        r = ev.loc["all"]
        print(f"{label} h={h} {fold} {exp:30s} RMSE {r.RMSE:6.2f} skill {r.skill:6.3f} · {sec:4.0f}s "
              f"· total {(time.time() - self.t0) / 60:5.1f} min", flush=True)


def common_args(ap):
    ap.add_argument("--horizons", nargs="+", type=int, default=config.HORIZONS)
    ap.add_argument("--db", default=str(config.DB))
    return ap
