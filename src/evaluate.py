"""Diebold–Mariano test and summaries across walk-forward folds.

dm_test compares the squared errors of two forecasts on the same rows:
- the data are a panel (several stations per day), so the loss differential is first averaged by
  target date to give a daily series d_t; folds are concatenated
- Newey–West variance with lag h-1 and the small-sample correction of Harvey, Leybourne & Newbold (1997)
- stat < 0 with a small p means forecast 1 is more accurate than forecast 2

References: Diebold & Mariano (1995) J. Bus. Econ. Stat. 13(3), 253-263.
            Harvey, Leybourne & Newbold (1997) Int. J. Forecasting 13(2), 281-291.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def load_preds(pred_dir, h, exps):
    """Rows of every fold: station_code, target_date, fold, y, persistence and one column per experiment."""
    out = []
    for d in sorted(Path(pred_dir).glob(f"h{h}_*")):
        m = pd.read_pickle(d / "meta.pkl")
        m["fold"] = int(d.name.split("_")[1])
        for e in exps:
            f = d / f"{e}.npy"
            m[e] = np.load(f) if f.exists() else np.nan
        out.append(m)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def dm_test(df, exp1, exp2, h):
    """Diebold–Mariano (HLN) on a panel -> (stat, p, n_days, mean loss differential)."""
    d = df.dropna(subset=[exp1, exp2])
    if d.empty:
        return np.nan, np.nan, 0, np.nan
    diff = (d[exp1] - d.y) ** 2 - (d[exp2] - d.y) ** 2
    s = diff.groupby(d.target_date).mean().sort_index().to_numpy()
    T = len(s)
    dbar = s.mean()
    u = s - dbar
    lags = max(h - 1, 0)
    gamma = [np.dot(u[k:], u[:T - k]) / T for k in range(lags + 1)]
    var = gamma[0] + 2 * sum((1 - k / (lags + 1)) * gamma[k] for k in range(1, lags + 1))
    if var <= 0:
        return np.nan, np.nan, T, dbar
    stat = dbar / np.sqrt(var / T) * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return stat, 2 * stats.t.sf(abs(stat), df=T - 1), T, dbar


def stars(p):
    return "**" if p < 0.01 else ("*" if p < 0.05 else "")


def summarize(M, season="all", keys=("nb", "model", "b", "h")):
    """Mean (and SD of RMSE) across folds."""
    m = M[M.season == season]
    return (m.groupby(list(keys))
            .agg(RMSE=("RMSE", "mean"), RMSE_sd=("RMSE", "std"), MAE=("MAE", "mean"), skill=("skill", "mean"),
                 RMSE_high=("RMSE_high", "mean"), bias_high=("bias_high", "mean"), POD=("POD", "mean"),
                 FAR=("FAR", "mean"), CSI=("CSI", "mean"), folds=("fold", "nunique"))
            .reset_index())
