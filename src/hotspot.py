"""Active fires from NASA FIRMS -> daily counts around each station (hotspot_daily),
and the ENSO index (ONI) from NOAA CPC -> enso_monthly.

FIRMS input: yearly country files from the FIRMS "Yearly Summary by Country" download, saved in
data/raw/firms/ as  viirs-snpp_{year}_{country}.csv  (e.g. viirs-snpp_2025_Thailand.csv,
viirs-snpp_2025_Lao_PDR.csv). Files from Archive Download (e.g. the current year) should be renamed
to the same pattern; when there are two (archive + NRT), add a suffix such as
viirs-snpp_2026_Thailand_archive.csv and viirs-snpp_2026_Thailand_nrt.csv. Duplicate detections
across files are removed. All six countries are required:
Thailand, Myanmar, Lao_PDR, China, Vietnam, Cambodia.

Counting rules
- type = 0 only (presumed vegetation fire); static sources (2) and offshore (3) are removed
- VIIRS low-confidence detections (confidence = l) are removed
- local day = acq_date + acq_time (UTC) + 7 h, so the ~01:30 overpass counts for the next Thai day
- non-overlapping rings by haversine distance: 0-25, 25-50, 50-100, 100-200, 200-400 km,
  per country (th mm la cn vn kh), plus the summed FRP (MW) of each ring
- upwind fire up_r*: each fire is weighted by max(0, cos(bearing station->fire - wind-from direction))
  of the same day; NaN on days without wind data
- days without detections are 0 (only days covered by all six country files are written)

References: NASA FIRMS, VIIRS S-NPP 375 m Active Fire Product (VNP14IMG),
            doi:10.5067/FIRMS/VIIRS/VNP14IMGT_NRT.002
            Schroeder et al. (2014) doi:10.1016/j.rse.2013.12.008
            NOAA CPC Oceanic Niño Index, https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt
            (computed from ERSST version 6 since 2026; earlier downloads used version 5)
"""
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import config
import database as dbs

RAW = config.DATA / "raw" / "firms"
RINGS = dbs.HOTSPOT_RINGS
CODE = {v: k for k, v in dbs.HOTSPOT_COUNTRIES.items()}          # "Thailand" -> "th"
COUNTRIES = list(CODE)
COUNTRY_ALIAS = {"Lao_PDR": "Laos", "Lao": "Laos", "Burma": "Myanmar", "Viet_Nam": "Vietnam"}
SUFFIX = re.compile(r"_(archive|nrt|sp|part\d+)$", re.I)
SOURCE = "viirs-snpp"
BBOX = (12.5, 24.5, 93.5, 105.0)       # lat_min, lat_max, lon_min, lon_max (>= 400 km around every station)
FNAME = re.compile(r"(modis|viirs-snpp|viirs-noaa20|viirs-noaa21)_(\d{4})_([A-Za-z_]+)\.csv$")
ONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"


# ---------------------------------------------------------------- FIRMS
def list_files(raw=RAW, source=SOURCE):
    out = []
    for p in sorted(Path(raw).glob("*.csv")):
        m = FNAME.search(p.name)
        if not m:
            print("! skipping file (name does not match the pattern):", p.name)
            continue
        if m.group(1) == source:
            c = SUFFIX.sub("", m.group(3))
            c = COUNTRY_ALIAS.get(c, c)
            if c not in CODE:
                print("! skipping file (country not used):", p.name)
                continue
            out.append((p, int(m.group(2)), c))
    return out


def read_firms(path, country, drop_low=True):
    d = pd.read_csv(path, usecols=lambda c: c in {"latitude", "longitude", "acq_date", "acq_time",
                                                   "confidence", "frp", "type"},
                    dtype={"acq_time": str})
    la0, la1, lo0, lo1 = BBOX
    d = d[d.latitude.between(la0, la1) & d.longitude.between(lo0, lo1)]
    if "type" in d:
        d = d[d["type"] == 0]
    if drop_low and "confidence" in d:
        d = d[d["confidence"].astype(str).str.lower() != "l"]
    t = pd.to_datetime(d["acq_date"] + " " + d["acq_time"].str.zfill(4), format="%Y-%m-%d %H%M")
    d = d.assign(obs_date=(t + pd.Timedelta(hours=7)).dt.strftime("%Y-%m-%d"), acq_dt=t, country=CODE[country])
    d = d[["latitude", "longitude", "acq_dt", "obs_date", "frp", "country"]]
    return d.astype({"latitude": float, "longitude": float, "frp": float})


def coverage(files):
    """Local dates covered by the files of every country."""
    days = {}
    for p, year, country in files:
        last = pd.read_csv(p, usecols=["acq_date"])["acq_date"].max()
        end = f"{year}-12-31" if year < date.today().year else last
        days.setdefault(country, set()).update(pd.date_range(f"{year}-01-01", end).strftime("%Y-%m-%d"))
    missing = [c for c in COUNTRIES if c not in days]
    if missing:
        print("! no files yet for", missing)
        return []
    common = set.intersection(*(days[c] for c in COUNTRIES))
    for c in COUNTRIES:
        extra = len(days[c] - common)
        if extra:
            print(f"  {c}: {extra} days not covered by the other countries (not used)")
    return sorted(common)


def haversine_km(lat0, lon0, lat, lon):
    lat0, lon0, lat, lon = (np.radians(np.asarray(x, dtype=float)) for x in (lat0, lon0, lat, lon))
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat0) * np.cos(lat) * np.sin((lon - lon0) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def bearing_deg(lat0, lon0, lat, lon):
    """Bearing from the station to the fire (degrees clockwise from north)."""
    la0, lo0, la, lo = (np.radians(np.asarray(x, dtype=float)) for x in (lat0, lon0, lat, lon))
    y = np.sin(lo - lo0) * np.cos(la)
    x = np.cos(la0) * np.sin(la) - np.sin(la0) * np.cos(la) * np.cos(lo - lo0)
    return (np.degrees(np.arctan2(y, x)) + 360) % 360


def count_station(fires, lat, lon, days, wind_dir=None):
    """Daily n_r{ring}_{cc}, frp_r{ring} and up_r{ring} for one station (0 on days without fires).

    up_r{ring}: sum of max(0, cos(bearing to fire - wind-from direction)); a fire directly upwind
    counts 1, crosswind or downwind 0; NaN on days without wind data."""
    dist = haversine_km(lat, lon, fires.latitude.values, fires.longitude.values)
    keep = dist <= RINGS[-1]
    f = fires[keep].assign(ring=np.array(RINGS)[np.searchsorted(RINGS, dist[keep], side="left")])
    if wind_dir is not None:
        wd = f["obs_date"].map(wind_dir).to_numpy(dtype=float)
        brg = bearing_deg(lat, lon, f.latitude.values, f.longitude.values)
        f = f.assign(up=np.clip(np.cos(np.radians(brg - wd)), 0, None))
    n = f.groupby(["obs_date", "ring", "country"]).size().unstack(["ring", "country"])
    n.columns = [f"n_r{r}_{c}" for r, c in n.columns]
    frp = f.groupby(["obs_date", "ring"])["frp"].sum().unstack("ring")
    frp.columns = [f"frp_r{r}" for r in frp.columns]
    parts = [n, frp]
    if wind_dir is not None:
        up = f.groupby(["obs_date", "ring"])["up"].sum(min_count=1).unstack("ring")
        up.columns = [f"up_r{r}" for r in up.columns]
        parts.append(up)
    out = pd.concat(parts, axis=1).reindex(index=days, columns=dbs.HOTSPOT_COLS).fillna(0)
    up_cols = [f"up_r{r}" for r in RINGS]
    if wind_dir is not None:
        no_wind = ~pd.Index(days).isin([d for d, v in wind_dir.items() if pd.notna(v)])
        out.loc[no_wind, up_cols] = np.nan
    else:
        out[up_cols] = np.nan
    return out


def run_firms(db=config.DB, raw=RAW, drop_low=True):
    """Count fires for all stations and write hotspot_daily. Run after the weather download
    (the upwind counts need the daily wind direction)."""
    files = list_files(raw)
    if not files:
        print("no FIRMS files found in", raw)
        return None
    print(f"{len(files)} files:", ", ".join(f"{c} {y}" for _, y, c in files))
    days = coverage(files)
    if not days:
        return None
    print(f"period used: {days[0]} to {days[-1]} ({len(days)} days)")
    fires = pd.concat([read_firms(p, c, drop_low) for p, _, c in files], ignore_index=True)
    fires = fires[fires.obs_date.isin(set(days))]
    n0 = len(fires)
    fires = (fires.assign(la=fires.latitude.round(4), lo=fires.longitude.round(4))
             .drop_duplicates(["la", "lo", "acq_dt"]).drop(columns=["la", "lo"]))
    if n0 > len(fires):
        print(f"removed {n0 - len(fires):,} duplicate detections across files")
    share = fires.country.value_counts(normalize=True).reindex(dbs.HOTSPOT_COUNTRIES).fillna(0)
    print(f"detections in the study box: {len(fires):,} ·", " ".join(f"{k} {v:.0%}" for k, v in share.items()))

    con = dbs.connect(db)
    dbs.ensure_schema(con)
    years = sorted({y for _, y, _ in files})
    sid = dbs.get_source_id(con, "NASA FIRMS", f"VIIRS S-NPP 375 m active fire, {years[0]}-{years[-1]}",
                            "type=0" + (", confidence n/h" if drop_low else "")
                            + "; rings " + "/".join(map(str, RINGS)) + " km; " + ", ".join(COUNTRIES))
    cols = ", ".join(dbs.HOTSPOT_COLS)
    n = 0
    for code, (lat, lon) in dbs.station_coords(con).items():
        if lat is None:
            print("! skipping", code, "(no coordinates)")
            continue
        wd = dict(con.execute("SELECT obs_date, wind_dir FROM weather_daily "
                              "WHERE station_code=? AND is_forecast=0", (code,)).fetchall())
        c = count_station(fires, lat, lon, days, wind_dir=wd)
        rows = [(code, d, *[int(v) if k.startswith("n_") else (None if pd.isna(v) else float(v))
                            for k, v in zip(c.columns, r)], sid)
                for d, r in zip(c.index, c.itertuples(index=False))]
        con.executemany(f"INSERT OR REPLACE INTO hotspot_daily (station_code, obs_date, {cols}, source_id) "
                        f"VALUES ({','.join('?' * (len(dbs.HOTSPOT_COLS) + 3))})", rows)
        n += len(rows)
    con.commit()
    con.close()
    print(f"hotspot_daily: {n:,} rows written")
    return fires


# ---------------------------------------------------------------- ENSO (ONI)
SEASON_MONTH = {s: i + 1 for i, s in enumerate(
    ["DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ"])}


def parse_oni(text):
    """oni.ascii.txt (SEAS YR TOTAL ANOM) -> year, month, oni. Each 3-month season is assigned
    to its middle month (DJF -> January)."""
    rows = []
    for line in text.splitlines():
        p = line.split()
        if len(p) == 4 and p[0] in SEASON_MONTH:
            rows.append((int(p[1]), SEASON_MONTH[p[0]], float(p[3])))
    return pd.DataFrame(rows, columns=["year", "month", "oni"])


def run_enso(db=config.DB, start_year=2015):
    r = requests.get(ONI_URL, timeout=60)
    r.raise_for_status()
    oni = parse_oni(r.text)
    oni = oni[oni.year >= start_year]
    con = dbs.connect(db)
    dbs.ensure_schema(con)
    sid = dbs.get_source_id(con, "NOAA CPC ONI", "Oceanic Nino Index (ERSSTv6 since 2026), 3-month running mean", ONI_URL)
    con.executemany("INSERT OR REPLACE INTO enso_monthly (year, month, oni, source_id) VALUES (?,?,?,?)",
                    [(int(a.year), int(a.month), float(a.oni), sid) for a in oni.itertuples()])
    con.commit()
    con.close()
    print(f"ONI: {len(oni)} months, {oni.year.iloc[0]}-{oni.month.iloc[0]:02d} to "
          f"{oni.year.iloc[-1]}-{oni.month.iloc[-1]:02d}")
    return oni
