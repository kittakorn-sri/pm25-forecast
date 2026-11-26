"""Predictors for forecasting daily PM2.5 h days ahead.

Conventions
- The forecast is issued at the end of day t with data up to day t and predicts the mean PM2.5 of day t+h.
- One model per lead time (direct strategy), h = 1, 3, 7.
- No weather of the target day is used (no archived weather forecasts); only its calendar is.
- ONI: the latest value published by day t (the 3-month season centred on month m is known only after
  month m+1, so month t-2 is used).

Predictor groups
  pm       own-station PM2.5: lags 0-6, 3- and 7-day means, 1-day change
  fire     hotspot counts in five rings, lags 0-2, plus 3-day sums and 1-day changes of every ring;
           upwind fire (hsup) lags 0-1; FRP lag 0; counts by country lag 0
  met      weather lags 0-2 (+ wind u/v); 1-day changes of BLH and pressure;
           ventilation = mean wind x maximum BLH, lags 0-2; dry_days = consecutive days with rain < 1 mm
  enso     published ONI (month t-2) and its 3-month mean
  cal      calendar of the target day: month, day of year (sin/cos), day of week, public holiday, Songkran
  nbw      neighbour stations 20-300 km split into upwind / downwind sectors (sensitivity experiment)
  station  station code (categorical)

legacy=True removes the predictors added during model development (ventilation, dry_days, upwind fire,
3-day sums of the three inner rings, and all 1-day fire changes); used for sensitivity experiment (i).
"""
import re

import numpy as np
import pandas as pd

import config
import database as dbs

THRESHOLD = config.THRESHOLD

PM_LAGS = range(0, 7)
FIRE_LAGS = range(0, 3)
MET_LAGS = range(0, 3)
MET_VARS = ["temp_avg", "temp_min", "temp_max", "temp_range", "dewpoint_avg", "humidity_avg",
            "wind_avg", "gust_max", "rain_sum", "pressure_avg", "cloud_avg",
            "blh_avg", "blh_min", "blh_max", "radiation_sum", "soil_moisture_avg", "wind_u", "wind_v"]
RINGS = [f"hs_r{r}" for r in dbs.HOTSPOT_RINGS]
FIRE_COUNTRY = ["hs400_th", "hs400_mm", "hs400_la"]      # cn/vn/kh are rare (still inside hs_r*)

FINAL_GROUPS = ("pm", "fire", "met", "enso", "cal", "station")
NBW_GROUPS = ("pm", "fire", "met", "enso", "cal", "nbw", "station")


def is_new_predictor(c):
    """Predictors absent from the earlier (legacy) set."""
    return (c.startswith(("ventilation", "hsup_")) or c == "dry_days"
            or re.fullmatch(r"hs_r(25|50|100)_sum3", c) is not None
            or re.fullmatch(r"hs_r\d+_diff1", c) is not None)


# ---------------------------------------------------------------- loading
def load(db=config.DB, start=config.LAG_WARMUP_START, end=config.STUDY_END):
    """v_training on a complete station x day grid (missing days are NaN so shift() matches calendar days)."""
    con = dbs.connect(db)
    df = pd.read_sql("SELECT * FROM v_training WHERE obs_date BETWEEN ? AND ?", con,
                     params=(start, end), parse_dates=["obs_date"])
    st = pd.read_sql("SELECT station_code, latitude, longitude FROM station", con)
    con.close()
    full = pd.MultiIndex.from_product([sorted(df.station_code.unique()), pd.date_range(start, end)],
                                      names=["station_code", "obs_date"])
    df = df.set_index(["station_code", "obs_date"]).reindex(full).reset_index()
    rad = np.radians(df["wind_dir"])                 # wind-from direction -> u/v (towards)
    df["wind_u"] = -df["wind_avg"] * np.sin(rad)
    df["wind_v"] = -df["wind_avg"] * np.cos(rad)
    return df, st


# ---------------------------------------------------------------- neighbour stations
NB_MIN_KM, NB_MAX_KM = 20, 300     # pairs closer than 20 km (35T-36T, 38T-40T) are practically co-located


def _geo(st):
    s = st.set_index("station_code").sort_index()
    lat, lon = np.radians(s.latitude.values), np.radians(s.longitude.values)
    a = (np.sin((lat[None, :] - lat[:, None]) / 2) ** 2
         + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin((lon[None, :] - lon[:, None]) / 2) ** 2)
    d = 6371.0 * 2 * np.arcsin(np.sqrt(a))
    y = np.sin(lon[None, :] - lon[:, None]) * np.cos(lat[None, :])
    x = (np.cos(lat[:, None]) * np.sin(lat[None, :])
         - np.sin(lat[:, None]) * np.cos(lat[None, :]) * np.cos(lon[None, :] - lon[:, None]))
    bearing = (np.degrees(np.arctan2(y, x)) + 360) % 360       # from station i to station j
    return list(s.index), d, bearing


def neighbor_features(df, st):
    """Inverse-distance mean PM2.5 of other stations on day t, 20-300 km away:
    nbw_up weights each neighbour by max(0, cos(angle to the wind-from direction)), nbw_down by
    max(0, -cos). NaN when no neighbour has data."""
    codes, d, bearing = _geo(st)
    pm = df.pivot(index="obs_date", columns="station_code", values="pm25").reindex(columns=codes)
    wd = df.pivot(index="obs_date", columns="station_code", values="wind_dir").reindex(columns=codes)
    P = pm.values
    ok = ~np.isnan(P)
    P0 = np.nan_to_num(P)
    with np.errstate(divide="ignore"):
        W = np.where((d > NB_MIN_KM) & (d <= NB_MAX_KM), 1.0 / d, 0.0)
    cosang = np.nan_to_num(np.cos(np.radians(bearing[None, :, :] - wd.values[:, :, None])))

    def wmean(Wt):
        num = np.einsum("tij,tj->ti", Wt, P0)
        den = np.einsum("tij,tj->ti", Wt, ok.astype(float))
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, num / den, np.nan)

    out = {"nbw_up": wmean(np.clip(cosang, 0, None) * W[None]),
           "nbw_down": wmean(np.clip(-cosang, 0, None) * W[None])}
    nb = pd.DataFrame({"obs_date": np.repeat(pm.index.values, len(codes)),
                       "station_code": np.tile(codes, len(pm)),
                       **{k: v.ravel() for k, v in out.items()}})
    return df.merge(nb, on=["obs_date", "station_code"], how="left")


# ---------------------------------------------------------------- predictors
def _holidays(years):
    try:
        import holidays
        return pd.to_datetime(list(holidays.Thailand(years=years).keys()))
    except ImportError:
        print("! the 'holidays' package is not installed; t_holiday is set to 0")
        return pd.DatetimeIndex([])


def _dry_days(df, mm=1.0):
    """Consecutive days with rain < mm up to day t (NaN and reset when rain is missing)."""
    out = np.full(len(df), np.nan)
    for _, idx in df.groupby("station_code", sort=False).indices.items():
        n, res = 0, np.empty(len(idx))
        for i, v in enumerate(df["rain_sum"].values[idx]):
            if np.isnan(v):
                n, res[i] = 0, np.nan
                continue
            n = n + 1 if v < mm else 0
            res[i] = n
        out[idx] = res
    return pd.Series(out, index=df.index)


def build(df, st, horizon, groups=FINAL_GROUPS, legacy=False):
    """Return X (DataFrame), y (Series) and meta (station_code, issue_date, target_date, split)."""
    df = df.sort_values(["station_code", "obs_date"]).reset_index(drop=True)
    if "nbw" in groups and "nbw_up" not in df:
        df = neighbor_features(df, st)
    g = df.groupby("station_code", sort=False)
    F = {}

    def lag(c, k):
        return g[c].shift(k) if k else df[c]

    if "pm" in groups:
        for k in PM_LAGS:
            F[f"pm25_lag{k}"] = lag("pm25", k)
        F["pm25_mean3"] = g["pm25"].transform(lambda s: s.rolling(3, min_periods=2).mean())
        F["pm25_mean7"] = g["pm25"].transform(lambda s: s.rolling(7, min_periods=4).mean())
        F["pm25_diff1"] = df["pm25"] - g["pm25"].shift(1)
    if "fire" in groups:
        for c in RINGS:
            for k in FIRE_LAGS:
                F[f"{c}_lag{k}"] = lag(c, k)
        for c in RINGS:
            F[f"{c}_sum3"] = g[c].transform(lambda s: s.rolling(3, min_periods=2).sum())
            F[f"{c}_diff1"] = df[c] - g[c].shift(1)
        up = [f"hsup_r{r}" for r in dbs.HOTSPOT_RINGS if f"hsup_r{r}" in df]
        if not up:
            print("! no hsup_r* columns (upwind fire); rerun hotspot.run_firms() after the weather download")
        for c in up:
            for k in (0, 1):
                F[f"{c}_lag{k}"] = lag(c, k)
        for c in ([f"frp_r{r}" for r in dbs.HOTSPOT_RINGS] + FIRE_COUNTRY
                  + [f"hs_r{r}_foreign" for r in dbs.HOTSPOT_RINGS]):
            F[f"{c}_lag0"] = df[c]
    if "met" in groups:
        for c in MET_VARS:
            for k in MET_LAGS:
                F[f"{c}_lag{k}"] = lag(c, k)
        F["blh_avg_diff1"] = df["blh_avg"] - g["blh_avg"].shift(1)
        F["pressure_avg_diff1"] = df["pressure_avg"] - g["pressure_avg"].shift(1)
        vent = df["wind_avg"] * df["blh_max"]                    # ventilation index (m2/s)
        for k in MET_LAGS:
            F[f"ventilation_lag{k}"] = vent if k == 0 else vent.groupby(df["station_code"]).shift(k)
        F["dry_days"] = _dry_days(df)
    if "enso" in groups:
        m = df["obs_date"].dt.to_period("M")
        oni = df.groupby(m)["oni"].first()
        F["oni_avail"] = m.map(oni.shift(2)).astype(float)
        F["oni_mean3"] = m.map(oni.shift(2).rolling(3).mean()).astype(float)
    if "nbw" in groups:
        F["nbw_up"], F["nbw_down"] = df["nbw_up"], df["nbw_down"]
        F["nbw_up_minus_own"] = df["nbw_up"] - df["pm25"]
        F["nbw_up_lag1"] = g["nbw_up"].shift(1)
        F["nbw_up_diff1"] = df["nbw_up"] - g["nbw_up"].shift(1)

    X = pd.DataFrame(F)
    if legacy:
        X = X[[c for c in X.columns if not is_new_predictor(c)]]
    target_date = df["obs_date"] + pd.Timedelta(days=horizon)
    if "cal" in groups:
        doy = target_date.dt.dayofyear
        X["t_month"] = target_date.dt.month
        X["t_doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
        X["t_doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
        X["t_dow"] = target_date.dt.dayofweek
        hol = _holidays(range(target_date.dt.year.min(), target_date.dt.year.max() + 1))
        X["t_holiday"] = target_date.isin(hol).astype(int)
        X["t_songkran"] = ((target_date.dt.month == 4) & target_date.dt.day.between(12, 16)).astype(int)
    if "station" in groups:
        X["station"] = df["station_code"].astype("category")

    y = g["pm25"].shift(-horizon)
    meta = pd.DataFrame({"station_code": df["station_code"], "issue_date": df["obs_date"],
                         "target_date": target_date})
    meta["split"] = config.split_name(meta["target_date"])
    keep = y.notna() & df["pm25"].notna()                 # target and issue-day PM2.5 must exist
    return X[keep].reset_index(drop=True), y[keep].reset_index(drop=True), meta[keep].reset_index(drop=True)


def split(X, y, meta, name):
    m = (meta["split"] == name).values
    return X[m], y[m], meta[m]


def folds(meta):
    """Walk-forward masks [(test_year, train_mask, test_mask)] by target date."""
    t = meta["target_date"]
    return [(yr, ((t >= config.STUDY_START) & (t.dt.year <= end)).to_numpy(), (t.dt.year == yr).to_numpy())
            for end, yr in config.WALK_FORWARD]


def final_masks(meta):
    """Training (2019-2025) and test (Jan-Jun 2026) masks for the final evaluation."""
    t = meta["target_date"]
    return (((t >= config.STUDY_START) & (t <= config.VALID[1])).to_numpy(),
            ((t >= config.TEST[0]) & (t <= config.TEST[1])).to_numpy())


# ---------------------------------------------------------------- concepts (for grouped SHAP)
RING_LABEL = {25: "0-25 km", 50: "25-50 km", 100: "50-100 km", 200: "100-200 km", 400: "200-400 km"}
COARSE = {"PM history": "PM2.5 history", "Neighbor stations": "Neighbor stations",
          "ENSO": "ENSO", "Calendar": "Calendar", "Station": "Station"}


def _concept(c):
    if c.startswith("pm25"):
        return "PM history"
    if c.startswith("nbw_"):
        return "Neighbor stations"
    if c.startswith("oni"):
        return "ENSO"
    if c.startswith("t_"):
        return "Calendar"
    if c == "station":
        return "Station"
    if c.startswith("hsup_"):
        return "Upwind fire"
    if c.startswith("hs400_") or c.endswith("_foreign_lag0"):
        return "Fire by country"
    r = re.match(r"(?:hs|frp)_r(\d+)_", c)
    if r:
        return f"Fire {RING_LABEL[int(r.group(1))]}"
    for prefix, name in (("ventilation", "Ventilation"), ("blh", "BLH"), (("temp_", "radiation"), "Temperature/radiation"),
                         (("humidity", "dewpoint"), "Humidity"), (("wind_", "gust"), "Wind"), ("rain", "Rain"),
                         ("pressure", "Pressure"), ("cloud", "Cloud"), ("soil", "Soil moisture")):
        if c.startswith(prefix):
            return name
    if c == "dry_days":
        return "Dry days"
    return "Other"


def _coarse(k):
    if k in COARSE:
        return COARSE[k]
    if k.startswith(("Fire", "Upwind")):
        return "Fire"
    return "Meteorology"


def concept(columns, level="concept"):
    """Column name -> concept (level="concept", 21 groups) or coarse group (level="coarse", 6 groups)."""
    k = pd.Series([_concept(c) for c in columns], index=list(columns))
    return k.map(_coarse) if level == "coarse" else k
