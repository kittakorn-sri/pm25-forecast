"""Fill missing boundary-layer height (BLH) in weather_daily with ERA5 from the Copernicus CDS.

Why: the Open-Meteo archive has no ERA5 BLH for 2024-01-02 to 2024-06-30. The CDS product is the same
ERA5 hourly single-level data (0.25°) that Open-Meteo serves, so filled values are consistent with the
other years.

Steps
1. download hourly BLH for the year (plus 31 Dec of the previous year for the first Thai day)
2. take the grid cell nearest to each station (as Open-Meteo does)
3. agreement check against existing Open-Meteo values (default Jul-Dec 2024);
   filling requires r > 0.95 and |bias| < 5 % of the mean
4. aggregate to Thai-time daily mean / min / max and fill only rows where BLH is missing

Requirements: a CDS account and an API key in ~/.cdsapirc (never commit this file)
    pip install cdsapi xarray netCDF4
    python src/fill_blh.py --check     # agreement check only, nothing is written
    python src/fill_blh.py             # check, then fill

Reference: Hersbach et al. (2023) ERA5 hourly data on single levels from 1940 to present.
           doi:10.24381/cds.adbb2d47
"""
import argparse
import shutil
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config                # noqa: E402
import database as dbs       # noqa: E402

CDS_DIR = config.DATA / "raw" / "cds"
CDS_AREA = [21.5, 97.0, 16.0, 101.75]          # N, W, S, E: covers all 17 stations
CANDIDATES = ["blh", "boundary_layer_height"]


def open_cds(year=2024):
    """Hourly BLH for one year from CDS (files are cached in data/raw/cds/)."""
    import cdsapi
    import xarray as xr
    CDS_DIR.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client()
    files = []
    for tag, req in ((f"{year - 1}12", dict(year=str(year - 1), month="12", day="31")),
                     (str(year), dict(year=str(year), month=[f"{m:02d}" for m in range(1, 13)],
                                      day=[f"{d:02d}" for d in range(1, 32)]))):
        f = CDS_DIR / f"era5_blh_{tag}.nc"
        if not f.exists():
            print("downloading from CDS:", f.name, "(the request may queue for several minutes)", flush=True)
            client.retrieve("reanalysis-era5-single-levels", {
                "product_type": ["reanalysis"], "variable": ["boundary_layer_height"],
                **req, "time": [f"{h:02d}:00" for h in range(24)],
                "area": CDS_AREA, "data_format": "netcdf", "download_format": "unarchived"}).download(str(f))
        files.append(f)
    first = xr.open_dataset(files[0])
    return xr.concat([xr.open_dataset(f) for f in files],
                     dim="valid_time" if "valid_time" in first.dims else "time")


def _names(ds):
    var = next((v for v in CANDIDATES if v in ds.data_vars), None)
    if var is None:
        sys.exit(f"BLH variable not found (looked for {CANDIDATES}); available: {list(ds.data_vars)}")
    tname = next(c for c in ("time", "valid_time") if c in ds.coords)
    lat = next(c for c in ("latitude", "lat") if c in ds.coords)
    lon = next(c for c in ("longitude", "lon") if c in ds.coords)
    return var, tname, lat, lon


def hourly_blh(ds, coords, start_utc, end_utc):
    """Hourly BLH (m) at the nearest grid cell -> DataFrame [Thai time x station]."""
    import xarray as xr
    var, tname, la, lo = _names(ds)
    codes = list(coords)
    want_lon = np.array([coords[c][1] for c in codes], float)
    if ds[lo].values.max() > 180:                         # 0-360 longitudes
        want_lon = want_lon % 360
    sel = ds[var].sel({tname: slice(start_utc, end_utc)}).sel(
        {la: xr.DataArray([coords[c][0] for c in codes], dims="st"),
         lo: xr.DataArray(want_lon, dims="st")}, method="nearest")
    t = pd.DatetimeIndex(sel[tname].values)
    t = (t.tz_localize("UTC") if t.tz is None else t).tz_convert("Asia/Bangkok").tz_localize(None)
    return pd.DataFrame(sel.load().values, index=t, columns=codes)


def daily(h):
    """Hourly -> Thai-time daily mean/min/max (at least 20 hours required)."""
    g = h.groupby(h.index.normalize())
    n = g.count()
    return {k: getattr(g, k)().where(n >= 20) for k in ("mean", "min", "max")}


def run(db=config.DB, check_only=False, check_period=("2024-07-01", "2024-12-31"), ds=None):
    con = dbs.connect(db)
    coords = {k: v for k, v in dbs.station_coords(con).items() if v[0] is not None}
    gap = pd.read_sql("SELECT station_code, obs_date FROM weather_daily "
                      "WHERE is_forecast = 0 AND blh_avg IS NULL AND temp_avg IS NOT NULL",
                      con, parse_dates=["obs_date"])
    print(f"rows with missing BLH: {len(gap):,} ({gap.obs_date.min():%Y-%m-%d} to {gap.obs_date.max():%Y-%m-%d})"
          if len(gap) else "no rows with missing BLH")
    ds = ds if ds is not None else open_cds()

    # 1) agreement with the existing Open-Meteo values
    a, b = pd.Timestamp(check_period[0]), pd.Timestamp(check_period[1])
    new = daily(hourly_blh(ds, coords, a - pd.Timedelta(hours=7), b + pd.Timedelta(hours=17)))["mean"].loc[a:b]
    old = (pd.read_sql("SELECT station_code, obs_date, blh_avg FROM weather_daily "
                       "WHERE is_forecast = 0 AND obs_date BETWEEN ? AND ?", con,
                       params=(f"{a:%Y-%m-%d}", f"{b:%Y-%m-%d}"), parse_dates=["obs_date"])
           .pivot(index="obs_date", columns="station_code", values="blh_avg"))
    m = pd.concat([old.stack().rename("open_meteo"), new.stack().rename("cds")], axis=1).dropna()
    r = m.corr().iloc[0, 1]
    bias = (m.cds - m.open_meteo).mean()
    mae = (m.cds - m.open_meteo).abs().mean()
    print(f"\nagreement {a:%Y-%m-%d} to {b:%Y-%m-%d} ({len(m):,} station-days)")
    print(f"  r = {r:.4f} · bias = {bias:+.1f} m · MAE = {mae:.1f} m · Open-Meteo mean = {m.open_meteo.mean():.0f} m")
    ok = r > 0.95 and abs(bias) < 0.05 * m.open_meteo.mean()
    print("  -> consistent; filling" if ok else "  -> not consistent enough (need r > 0.95 and |bias| < 5 %); nothing filled")
    if check_only or not ok or gap.empty:
        con.close()
        return m

    # 2) fill the gap
    d0, d1 = gap.obs_date.min(), gap.obs_date.max()
    dd = daily(hourly_blh(ds, coords, d0 - pd.Timedelta(hours=7), d1 + pd.Timedelta(hours=17)))
    backup = Path(db).with_name(f"{Path(db).stem}_backup_{date.today():%Y%m%d}_blh.db")
    shutil.copy(db, backup)
    rows = []
    for g in gap.itertuples():
        try:
            v = [dd[k].at[g.obs_date, g.station_code] for k in ("mean", "min", "max")]
        except KeyError:
            continue
        if not np.isnan(v[0]):
            rows.append((*map(float, v), g.station_code, f"{g.obs_date:%Y-%m-%d}"))
    con.executemany("UPDATE weather_daily SET blh_avg=?, blh_min=?, blh_max=? "
                    "WHERE station_code=? AND obs_date=? AND is_forecast=0 AND blh_avg IS NULL", rows)
    dbs.get_source_id(con, "ERA5 (Copernicus CDS)",
                      f"boundary_layer_height hourly 0.25°, BLH gap fill {d0:%Y-%m-%d} to {d1:%Y-%m-%d}",
                      f"{len(rows)} rows filled · agreement with Open-Meteo: r={r:.3f}, bias={bias:+.1f} m")
    con.commit()
    left = con.execute("SELECT COUNT(*) FROM weather_daily WHERE is_forecast=0 AND blh_avg IS NULL "
                       "AND temp_avg IS NOT NULL").fetchone()[0]
    con.close()
    print(f"\nfilled {len(rows):,} rows · still missing {left:,} · backup: {backup.name}")
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="agreement check only")
    ap.add_argument("--db", default=str(config.DB))
    a = ap.parse_args()
    run(a.db, check_only=a.check)
