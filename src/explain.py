"""SHAP values for the final models.

- LightGBM / XGBoost / CatBoost: the libraries' built-in exact TreeSHAP
- RF / ExtraTrees: shap.TreeExplainer on a random sample of 1,000 rows (station one-hot columns are
  summed back into "station")
- Ridge: exact linear SHAP = coefficient x (standardised x - training mean)
- Ensemble (0.5 ridge + 0.5 tree): SHAP is the mean of the two models' SHAP values (SHAP is linear)
- Concept-level importance sums the SHAP values of all predictors in a concept for each row before
  taking the mean absolute value, so correlated predictors (e.g. BLH mean/min/max at lags 0-2) do not
  split their importance.
"""
import os
import pickle

import numpy as np
import pandas as pd

import cpu
import features as fe
import models as md


def fit_explain(name, Xtr, ytr, Xte, max_rows=None, **kw):
    """Fit a model and return (predictions for Xte, SHAP DataFrame [rows x columns of Xte])."""
    if max_rows is None and name in ("rf", "et"):
        max_rows = 1000
    p, m = md.fit_predict(name, Xtr, ytr, Xte, **kw)
    X = Xte if max_rows is None or len(Xte) <= max_rows else Xte.sample(max_rows, random_state=md.SEED)
    if name == "ridge":
        from sklearn.preprocessing import StandardScaler
        A, B = md.prep_numeric(Xtr, X)
        sc = StandardScaler().fit(A)
        return p, _merge_station(pd.DataFrame(sc.transform(B) * m.coef_, columns=B.columns, index=X.index), X)
    if name == "lgbm":
        sv = m.predict(X, pred_contrib=True)[:, :-1]
    elif name == "xgb":
        import xgboost as xgb
        sv = m.get_booster().predict(xgb.DMatrix(X, enable_categorical=True), pred_contribs=True)[:, :-1]
    elif name == "cat":
        from catboost import Pool
        cats = [c for c in X.columns if str(X[c].dtype) == "category"]
        Xs = X.copy()
        for c in cats:
            Xs[c] = Xs[c].astype(str)
        sv = m.get_feature_importance(Pool(Xs, cat_features=cats), type="ShapValues")[:, :-1]
    elif name in ("rf", "et"):
        from joblib import Parallel, delayed
        A, B = md.prep_numeric(Xtr, X)
        nj = shap_workers(m)
        chunks = np.array_split(np.arange(len(B)), max(1, min(nj, len(B) // 20)))
        raw = np.vstack(Parallel(n_jobs=nj)(delayed(_tree_shap)(m, B.iloc[i]) for i in chunks))
        return p, _merge_station(pd.DataFrame(raw, columns=B.columns, index=X.index), X)
    else:
        raise ValueError(f"SHAP is not implemented for {name}")
    return p, pd.DataFrame(sv, columns=X.columns, index=X.index)


def _merge_station(raw, X):
    stn = [c for c in raw.columns if c.startswith("station_")]
    if stn:
        raw = raw.assign(station=raw[stn].sum(axis=1)).drop(columns=stn)
    return raw[list(X.columns)]


def _tree_shap(model, B):
    import shap
    return shap.TreeExplainer(model).shap_values(B, check_additivity=False)


def shap_workers(model):
    """Processes for RF/ET SHAP, limited by free memory (each holds about 4x the model size).
    Override with the environment variable PM25_SHAP_JOBS."""
    env = os.environ.get("PM25_SHAP_JOBS")
    if env:
        return max(1, int(env))
    size = len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))
    nj = max(1, min(md.N_JOBS, int(0.6 * cpu.mem_available() / (4 * size))))
    print(f"  SHAP {type(model).__name__}: model {size / 1e9:.2f} GB -> {nj} processes", flush=True)
    return nj


def importance(S):
    """Mean |SHAP| of each predictor as % of the total."""
    a = S.abs().mean().astype(float)
    return 100 * a / a.sum()


def concept_abs(S, level="concept"):
    """Mean |SHAP| per concept in the units of the target (µg/m³)."""
    k = fe.concept(S.columns, level)
    return S.T.groupby(k.values).sum().T.abs().mean().astype(float)


def concept_importance(S, level="concept"):
    """Concept-level mean |SHAP| as % of the total."""
    a = concept_abs(S, level)
    return (100 * a / a.sum()).sort_values(ascending=False)
