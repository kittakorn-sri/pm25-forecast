"""Models and metrics.

Models
  persistence   PM2.5 of day t
  climatology   station mean for the same day of year (+-15 days) in the training data
  ridge         ridge regression (median imputation, standardisation, one-hot station), alpha = 10
  lgbm, xgb, cat, rf, et   LightGBM, XGBoost, CatBoost, random forest, extremely randomised trees

Loss / target options for the tree models (sensitivity experiment iii)
  quantile_0.6, quantile_0.7   pinball loss (tau > 0.5 penalises under-prediction more)
  log_quantile_0.6             log(1 + y) target with the 0.6 pinball loss
  Quantile loss is available for LightGBM, XGBoost and CatBoost only.

Metrics
  RMSE, MAE, R2, skill = 1 - RMSE / RMSE_persistence
  days with observed PM2.5 >= 37.5: RMSE_high, bias_high (negative = under-prediction)
  exceedance warnings at 37.5: POD, FAR, CSI
"""
import numpy as np
import pandas as pd

import config
import cpu

SEED = 42
N_JOBS = cpu.N_JOBS
cpu.limit_threads()
THRESHOLD = config.THRESHOLD


# ---------------------------------------------------------------- metrics
def metrics(y, p, p_persist=None):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    out = {"n": len(y), "RMSE": np.sqrt(np.mean(e ** 2)), "MAE": np.mean(np.abs(e)),
           "R2": 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)}
    if p_persist is not None:
        out["skill"] = 1 - out["RMSE"] / np.sqrt(np.mean((np.asarray(p_persist, float) - y) ** 2))
    hi = y >= THRESHOLD
    if hi.any():
        out["RMSE_high"] = np.sqrt(np.mean(e[hi] ** 2))
        out["bias_high"] = np.mean(e[hi])
    obs, fc = y >= THRESHOLD, p >= THRESHOLD
    hit, miss, fa = np.sum(obs & fc), np.sum(obs & ~fc), np.sum(~obs & fc)
    out["POD"] = hit / (hit + miss) if hit + miss else np.nan
    out["FAR"] = fa / (hit + fa) if hit + fa else np.nan
    out["CSI"] = hit / (hit + miss + fa) if hit + miss + fa else np.nan
    return out


def evaluate(y, p, meta, p_persist):
    """Metrics for the whole period, the haze season (Jan-Apr) and the rest of the year."""
    haze = meta["target_date"].dt.month.isin(config.HAZE_MONTHS).values
    y, p, pp = np.asarray(y), np.asarray(p), np.asarray(p_persist)
    rows = {}
    for name, m in (("all", np.ones(len(y), bool)), ("haze", haze), ("non_haze", ~haze)):
        if m.any():
            rows[name] = metrics(y[m], p[m], pp[m])
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------- reference forecasts
def climatology(y_tr, meta_tr, meta_te, window=15):
    """Station mean by day of year (+-window days) from the training rows; NaN where a station has no data."""
    d = pd.DataFrame({"st": meta_tr["station_code"].values,
                      "doy": meta_tr["target_date"].dt.dayofyear.values, "y": np.asarray(y_tr)})
    tab = {}
    for st, s in d.groupby("st"):
        m = s.groupby("doy")["y"].agg(["sum", "count"]).reindex(range(1, 367), fill_value=0)
        ext = pd.concat([m.iloc[-window:], m, m.iloc[:window]])
        r = ext.rolling(2 * window + 1, center=True).sum().iloc[window:-window]
        tab[st] = (r["sum"] / r["count"]).values
    allmean = np.mean(y_tr)
    return np.array([tab.get(s, np.full(366, allmean))[doy - 1]
                     for s, doy in zip(meta_te["station_code"], meta_te["target_date"].dt.dayofyear)])


# ---------------------------------------------------------------- models
def make_model(name, **kw):
    if name == "lgbm":
        import lightgbm as lgb
        p = dict(n_estimators=800, learning_rate=0.03, num_leaves=31, min_child_samples=40,
                 subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                 random_state=SEED, verbose=-1, deterministic=True, force_row_wise=True, n_jobs=N_JOBS)
        return lgb.LGBMRegressor(**{**p, **kw})
    if name == "xgb":
        import xgboost as xgb
        p = dict(n_estimators=800, learning_rate=0.03, max_depth=6, min_child_weight=5,
                 subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0, tree_method="hist",
                 enable_categorical=True, random_state=SEED, n_jobs=N_JOBS)
        return xgb.XGBRegressor(**{**p, **kw})
    if name == "rf":
        from sklearn.ensemble import RandomForestRegressor
        p = dict(n_estimators=200, min_samples_leaf=5, max_features=0.4, max_samples=0.5,
                 n_jobs=N_JOBS, random_state=SEED)
        return RandomForestRegressor(**{**p, **kw})
    if name == "cat":
        from catboost import CatBoostRegressor
        p = dict(iterations=800, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
                 random_seed=SEED, verbose=0, thread_count=N_JOBS, allow_writing_files=False)
        return CatBoostRegressor(**{**p, **kw})
    if name == "et":
        from sklearn.ensemble import ExtraTreesRegressor
        p = dict(n_estimators=300, min_samples_leaf=5, max_features=0.5, n_jobs=N_JOBS, random_state=SEED)
        return ExtraTreesRegressor(**{**p, **kw})
    if name == "ridge":
        from sklearn.linear_model import Ridge
        return Ridge(alpha=kw.get("alpha", 10.0))
    raise ValueError(name)


def prep_numeric(X_tr, X_te):
    """For ridge / RF / ET: one-hot station and median imputation (medians from the training rows)."""
    A = pd.get_dummies(X_tr, columns=["station"], dtype=float) if "station" in X_tr else X_tr.copy()
    B = pd.get_dummies(X_te, columns=["station"], dtype=float) if "station" in X_te else X_te.copy()
    B = B.reindex(columns=A.columns, fill_value=0.0)
    med = A.median().fillna(0.0)                      # all-missing columns -> 0
    return A.fillna(med), B.fillna(med)


QUANTILE_MODELS = ("xgb", "lgbm", "cat")


def _quantile_kw(name, q):
    if name == "lgbm":
        return dict(objective="quantile", alpha=q)
    if name == "xgb":
        return dict(objective="reg:quantileerror", quantile_alpha=q)
    if name == "cat":
        return dict(loss_function=f"Quantile:alpha={q}")
    raise ValueError(f"{name} does not support quantile loss")


def fit_predict(name, X_tr, y_tr, X_te, log_target=False, quantile=None, clip=True, **kw):
    """Fit on (X_tr, y_tr) and predict X_te. Use clip=False when the target is a departure (can be negative)."""
    if quantile is not None:
        kw = {**kw, **_quantile_kw(name, quantile)}
    yt = np.log1p(y_tr) if log_target else np.asarray(y_tr)
    if name in ("ridge", "rf", "et"):
        A, B = prep_numeric(X_tr, X_te)
        if name == "ridge":
            from sklearn.preprocessing import StandardScaler
            sc = StandardScaler().fit(A)
            A, B = sc.transform(A), sc.transform(B)
        m = make_model(name, **kw).fit(A, yt)
        p = m.predict(B)
    elif name == "cat":
        cats = [c for c in X_tr.columns if str(X_tr[c].dtype) == "category"]
        A, B = X_tr.copy(), X_te.copy()
        for c in cats:
            A[c], B[c] = A[c].astype(str), B[c].astype(str)
        m = make_model(name, cat_features=cats, **kw).fit(A, yt)
        p = m.predict(B)
    else:
        m = make_model(name, **kw).fit(X_tr, yt)
        p = m.predict(X_te)
    p = np.expm1(p) if log_target else p
    return (np.clip(p, 0, None) if clip else p), m


B_SETS = {"quantile_0.6": dict(quantile=0.6),
          "quantile_0.7": dict(quantile=0.7),
          "log_quantile_0.6": dict(log_target=True, quantile=0.6)}


def b_supported(model, setting):
    """Whether a loss/target option applies to a model."""
    return setting == "none" or model in QUANTILE_MODELS


# ---------------------------------------------------------------- variants used after the main experiment
FIRE_PREFIX = ("hs_", "hsup_", "frp_", "hs400_")


def logfire(X):
    """sign(x) * log(1 + |x|) for every fire predictor."""
    X = X.copy()
    for c in X.columns:
        if c.startswith(FIRE_PREFIX):
            v = X[c].astype(float)
            X[c] = np.sign(v) * np.log1p(np.abs(v))
    return X


def predict_variant(model, X, y, meta, tr, te, target="raw", logfire_=False, b="none", params=None):
    """Fit on rows tr, predict rows te.

    target   raw      y(t+h)
             clim     y(t+h) - climatology of the target day (also added as a predictor)
             persist  y(t+h) - PM2.5 of day t
    logfire_ log-transform the fire predictors (ridge)
    b        loss/target option from B_SETS (raw target only)
    params   model hyperparameters (e.g. {"alpha": 10} for ridge)"""
    A = logfire(X) if logfire_ else X
    Atr, Ate = A[tr].copy(), A[te].copy()
    ytr, mtr, mte = y[tr], meta[tr], meta[te]
    if target == "raw":
        btr, bte = 0.0, 0.0
    elif target == "clim":
        btr, bte = climatology(ytr, mtr, mtr), climatology(ytr, mtr, mte)
        # stations that started recently (86T, 92T) lack some days of the year -> station mean, then overall mean
        stm = pd.Series(np.asarray(ytr)).groupby(mtr["station_code"].to_numpy()).mean()
        bte = np.where(np.isnan(bte), mte["station_code"].map(stm).fillna(float(np.mean(ytr))).to_numpy(), bte)
        btr = np.where(np.isnan(btr), mtr["station_code"].map(stm).to_numpy(), btr)
        Atr["clim"], Ate["clim"] = btr, bte
    elif target == "persist":
        btr, bte = X["pm25_lag0"][tr].to_numpy(), X["pm25_lag0"][te].to_numpy()
    else:
        raise ValueError(target)
    kw = {**(B_SETS[b] if b != "none" else {}), **(params or {})}
    p, _ = fit_predict(model, Atr, ytr - btr, Ate, clip=(target == "raw"), **kw)
    return np.clip(np.asarray(p) + bte, 0, None)
