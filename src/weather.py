"""Hourly ERA5 / ERA5-Land from the Open-Meteo archive -> daily values (Thai time) in weather_daily.

Sources (cite in publications)
- ERA5-Land (0.1°): temperature, dew point, relative humidity, soil moisture
  Muñoz Sabater (2019) doi:10.24381/cds.e2161bac
- ERA5 (0.25°): wind, gusts, precipitation, radiation, sea-level pressure, cloud, boundary-layer height
  Hersbach et al. (2023) doi:10.24381/cds.adbb2d47
- Open-Meteo: Zippenfenig (2023) doi:10.5281/zenodo.7970649 (CC BY 4.0)

Raw JSON responses are cached in data/raw/openmeteo/; completed years are not downloaded again.
Rows are upserted, so the download can be repeated safely.
"""
import json
import math
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

import config
import database as dbs

RAW = config.DATA / "raw" / "openmeteo"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
AIR4THAI_URL = "http://air4thai.pcd.go.th/services/getNewAQI_JSON.php"
TZ = "Asia/Bangkok"

# Open-Meteo returns no wind, precipitation or radiation for ERA5-Land, so those come from ERA5.
MODEL_VARS = {
    "era5_land": ["temperature_2m", "dew_point_2m", "relative_humidity_2m", "soil_moisture_0_to_7cm"],
    "era5": ["wind_speed_10m", "wind_direction_10m", "wind_gusts_10m", "precipitation",
             "shortwave_radiation", "pressure_msl", "cloud_cover", "boundary_layer_height"],
}


# ---------------------------------------------------------------- station coordinates
def fetch_air4thai_coords(codes):
    """Station latitude/longitude from the Air4Thai API -> {code: (lat, lon)}.

    The Air4Thai server sends an incomplete certificate chain. If verification fails, this single
    read-only request to public data is repeated without verification, and every coordinate is
    checked to lie in northern Thailand before use."""
    try:
        r = requests.get(AIR4THAI_URL, timeout=60)
    except requests.exceptions.SSLError:
        import urllib3
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        print("! Air4Thai certificate could not be verified; retrying this request without verification")
        r = requests.get(AIR4THAI_URL, timeout=60, verify=False)
    r.raise_for_status()
    js = r.json()
    stations = js.get("stations", js) if isinstance(js, dict) else js
    out = {}
    for s in stations:
        code = str(s.get("stationID", "")).upper()
        if code in codes:
            lat, lon = float(s["lat"]), float(s["long"])
            if 15.0 <= lat <= 21.0 and 97.0 <= lon <= 102.0:
                out[code] = (lat, lon)
            else:
                print(f"! ignoring implausible coordinates for {code}: ({lat}, {lon})")
    return out


# ---------------------------------------------------------------- download
def _get(params, max_retry=6):
    for i in range(max_retry):
        r = requests.get(ARCHIVE_URL, params=params, timeout=120)
        if r.status_code == 200:
            return r.json()
        try:
            reason = r.json().get("reason", "")
        except ValueError:
            reason = ""
        if r.status_code == 429:                                  # quota exceeded
            wait = 3600 if "Hourly" in reason else (86400 if "Daily" in reason else 65)
            print(f"   ! quota exceeded ({reason}); waiting {wait // 60} min")
            time.sleep(wait)
            continue
        if r.status_code == 400:
            raise ValueError(reason or r.text)
        time.sleep(10 * (i + 1))                                  # transient error
    raise RuntimeError(f"download failed: {params}")


def fetch_raw(code, lat, lon, model, year, end_date, pause=1.0):
    """Hourly data for one station, model and year (cached as JSON)."""
    RAW.mkdir(parents=True, exist_ok=True)
    f = RAW / f"{code}_{model}_{year}.json"
    start, end = date(year, 1, 1), min(date(year, 12, 31), end_date)
    if start > end:
        return None
    variables = list(MODEL_VARS[model])
    if f.exists() and end == date(year, 12, 31):
        js = json.loads(f.read_text(encoding="utf-8"))
        if set(variables) <= set(js.get("hourly", {})) | set(js.get("_skipped", [])):
            return js
    params = dict(latitude=lat, longitude=lon, start_date=start.isoformat(), end_date=end.isoformat(),
                  hourly=",".join(variables), models=model, timezone=TZ, wind_speed_unit="ms")
    skipped = []
    while True:
        try:
            js = _get(params)
            break
        except ValueError as e:                                   # variable not offered: drop it
            bad = [v for v in variables if v in str(e)]
            if not bad:
                raise
            print(f"   ! {model} does not provide {bad}; continuing without")
            variables = [v for v in variables if v not in bad]
            skipped += bad
            params["hourly"] = ",".join(variables)
    js["_skipped"] = skipped
    f.write_text(json.dumps(js), encoding="utf-8")
    time.sleep(pause)
    return js


# ---------------------------------------------------------------- hourly -> daily
def null_report(*js_list):
    """Percentage of missing hours per variable."""
    rows = {}
    for js in js_list:
        if js:
            for k, v in js["hourly"].items():
                if k != "time":
                    rows[k] = round(100 * sum(x is None for x in v) / max(len(v), 1), 1)
    return pd.Series(rows, name="null_%")


def hourly_to_daily(js_land, js_era5):
    """Aggregate hourly values (Thai time) to daily statistics."""
    frames = []
    for js, model in ((js_land, "era5_land"), (js_era5, "era5")):
        if js:
            h = pd.DataFrame(js["hourly"])
            h = h[["time"] + [v for v in MODEL_VARS[model] if v in h.columns]]
            h["time"] = pd.to_datetime(h["time"])
            frames.append(h.set_index("time"))
    h = pd.concat(frames, axis=1).apply(pd.to_numeric, errors="coerce")
    h["date"] = h.index.date
    ws, wd = h.get("wind_speed_10m"), h.get("wind_direction_10m")
    if ws is not None and wd is not None:                         # vector mean of the wind
        rad = np.deg2rad(wd)
        h["u"], h["v"] = -ws * np.sin(rad), -ws * np.cos(rad)
    g = h.groupby("date")
    d = pd.DataFrame(index=g.size().index)

    def agg(col, how, **kw):
        return getattr(g[col], how)(**kw) if col in h else None

    d["temp_avg"] = agg("temperature_2m", "mean")
    d["temp_min"] = agg("temperature_2m", "min")
    d["temp_max"] = agg("temperature_2m", "max")
    d["temp_range"] = d["temp_max"] - d["temp_min"]               # proxy for stability / inversions
    d["dewpoint_avg"] = agg("dew_point_2m", "mean")
    d["humidity_avg"] = agg("relative_humidity_2m", "mean")
    d["wind_avg"] = agg("wind_speed_10m", "mean")
    if "u" in h:
        u, v = g["u"].mean(), g["v"].mean()
        d["wind_dir"] = [(math.degrees(math.atan2(-a, -b)) + 360) % 360 for a, b in zip(u, v)]
    else:
        d["wind_dir"] = None
    d["gust_max"] = agg("wind_gusts_10m", "max")
    d["rain_sum"] = agg("precipitation", "sum", min_count=20)    # needs at least 20 hours
    d["pressure_avg"] = agg("pressure_msl", "mean")
    d["cloud_avg"] = agg("cloud_cover", "mean")
    d["blh_avg"] = agg("boundary_layer_height", "mean")
    d["blh_min"] = agg("boundary_layer_height", "min")
    d["blh_max"] = agg("boundary_layer_height", "max")
    rad = agg("shortwave_radiation", "sum", min_count=20)        # W m-2 hourly -> MJ m-2 day-1
    d["radiation_sum"] = None if rad is None else rad * 0.0036
    d["soil_moisture_avg"] = agg("soil_moisture_0_to_7cm", "mean")
    rounding = {c: 2 for c in dbs.WEATHER_COLS}
    rounding.update(wind_dir=1, blh_avg=1, blh_min=1, blh_max=1, soil_moisture_avg=4)
    d = d.astype(float).round(rounding)
    d = d.dropna(subset=["temp_avg"])
    d.index = pd.to_datetime(d.index).strftime("%Y-%m-%d")
    return d


def upsert_weather(con, code, daily, source_id):
    cols = dbs.WEATHER_COLS
    rows = [(code, dt, *[None if pd.isna(r[c]) else float(r[c]) for c in cols], 0, source_id)
            for dt, r in daily[cols].iterrows()]
    con.executemany(f"INSERT OR REPLACE INTO weather_daily (station_code, obs_date, {', '.join(cols)}, "
                    f"is_forecast, source_id) VALUES ({','.join('?' * (len(cols) + 4))})", rows)
    con.commit()
    return len(rows)


def run(start_year=2016, end_date=None, codes=None, db=config.DB):
    """Download and store all stations. end_date defaults to today - 7 days (ERA5 latency ~5 days)."""
    end_date = end_date or (date.today() - timedelta(days=7))
    con = dbs.connect(db)
    dbs.ensure_schema(con)
    coords = dbs.station_coords(con)
    missing = [c for c, (la, lo) in coords.items() if la is None or lo is None]
    if missing:
        raise RuntimeError(f"stations without coordinates: {missing}; run fetch_air4thai_coords first")
    sid = dbs.get_source_id(
        con, "Open-Meteo Historical Weather API",
        "ERA5-Land (temp, dewpoint, RH, soil moisture) + ERA5 (wind, gust, precip, radiation, MSLP, cloud, BLH); "
        "hourly->daily Asia/Bangkok",
        "archive-api.open-meteo.com; CC BY 4.0; wind m/s; rain = sum; wind_dir = vector mean; "
        "radiation MJ/m2/day; soil m3/m3")
    total = 0
    for code in (codes or coords):
        lat, lon = coords[code]
        print(f"{code} ({lat:.4f}, {lon:.4f})")
        for y in range(start_year, end_date.year + 1):
            land = fetch_raw(code, lat, lon, "era5_land", y, end_date)
            era5 = fetch_raw(code, lat, lon, "era5", y, end_date)
            if land is None:
                continue
            n = upsert_weather(con, code, hourly_to_daily(land, era5), sid)
            total += n
            print(f"   {y}: {n} days")
    con.close()
    print(f"done: {total} rows written")
