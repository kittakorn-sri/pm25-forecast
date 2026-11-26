"""Daily PM2.5 from the Pollution Control Department (PCD, Air4Thai) -> SQLite database.

Two entry points:
  create_database()  build data/pm25.db from the station list and a long-format CSV
  add_xlsx()         add or update daily PM2.5 from a PCD Excel file (upsert, keeps other years)

Command line:
  python src/pm25_data.py create --csv data/raw/pcd_pm25/pm25_long.csv
  python src/pm25_data.py add data/raw/pcd_pm25/pcd_pm25_2020.xlsx --detail "PM2.5 daily 2020"
"""
import argparse
import shutil
import sqlite3
from datetime import date
from pathlib import Path

import pandas as pd

import config
import database as dbs

STATIONS_CSV = config.DATA / "stations_pcd_north17.csv"

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS station (
  station_code TEXT PRIMARY KEY, station_name TEXT NOT NULL, province TEXT NOT NULL,
  subregion TEXT, location TEXT, site TEXT, latitude REAL, longitude REAL,
  first_valid TEXT, note TEXT);
CREATE TABLE IF NOT EXISTS data_source (
  source_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, detail TEXT,
  retrieved_at TEXT, note TEXT);
CREATE TABLE IF NOT EXISTS pm25_daily (
  station_code TEXT NOT NULL REFERENCES station(station_code),
  obs_date TEXT NOT NULL, pm25 REAL, gap_len INTEGER NOT NULL DEFAULT 0,
  flag TEXT NOT NULL DEFAULT 'observed',
  source_id INTEGER REFERENCES data_source(source_id),
  PRIMARY KEY (station_code, obs_date));
CREATE TABLE IF NOT EXISTS weather_daily (
  station_code TEXT NOT NULL REFERENCES station(station_code),
  obs_date TEXT NOT NULL, temp_avg REAL, temp_min REAL, temp_max REAL, temp_range REAL,
  dewpoint_avg REAL, humidity_avg REAL, wind_avg REAL, wind_dir REAL, gust_max REAL,
  rain_sum REAL, pressure_avg REAL, cloud_avg REAL, blh_avg REAL, blh_min REAL,
  blh_max REAL, radiation_sum REAL, soil_moisture_avg REAL,
  is_forecast INTEGER NOT NULL DEFAULT 0,
  source_id INTEGER REFERENCES data_source(source_id),
  PRIMARY KEY (station_code, obs_date, is_forecast));
CREATE INDEX IF NOT EXISTS ix_pm25_date ON pm25_daily(obs_date);
"""


def create_database(csv, db=config.DB, stations=STATIONS_CSV, detail="PCD daily PM2.5"):
    """Create a new database from the station list and a long CSV (Date, station_code, PM25).

    An existing database file is replaced; raw data stay in the CSV and Excel files."""
    st = pd.read_csv(stations, dtype=str)
    st = st[["station_code", "station_name", "province", "subregion", "location", "site",
             "first_valid"]].assign(latitude=None, longitude=None, note=None)
    pm = pd.read_csv(csv, dtype={"station_code": str}, parse_dates=["Date"])
    db = Path(db)
    if db.exists():
        db.unlink()
    con = sqlite3.connect(db)
    con.executescript(SCHEMA)
    st.to_sql("station", con, if_exists="append", index=False)
    sid = con.execute("INSERT INTO data_source(name, detail, retrieved_at) "
                      "VALUES ('PCD-Air4Thai', ?, datetime('now','localtime'))", (detail,)).lastrowid
    _write_station_series(con, pm.rename(columns={"PM25": "pm25"}), sid)
    dbs.ensure_schema(con)                        # empty weather/hotspot/ENSO tables and the views
    con.commit()
    con.close()
    return summary(db)


def read_pcd_xlsx(path):
    """Read the first sheet with a Date column -> (sheet name, DataFrame[Date, station columns])."""
    xl = pd.ExcelFile(path)
    for sh in xl.sheet_names:
        d = xl.parse(sh)
        if "Date" in d.columns:
            break
    else:
        raise ValueError("no sheet with a 'Date' column")
    d = d[pd.to_datetime(d["Date"], errors="coerce").notna()].copy()
    d["Date"] = pd.to_datetime(d["Date"]).dt.normalize()          # some files carry 15:00
    d.columns = [str(c).strip().upper() if c != "Date" else c for c in d.columns]
    if d["Date"].duplicated().any():
        dup = d.loc[d["Date"].duplicated(keep=False), "Date"].dt.date.unique()
        raise ValueError(f"duplicated dates {list(dup)}; check the file")
    return sh, d


def gap_flags(s):
    """Length of each missing run and a flag (observed / gap_1-3d / gap_4-7d / gap_>7d)."""
    na = s.isna()
    run = na.groupby((na != na.shift()).cumsum()).transform("sum").where(na, 0).astype(int)
    flag = pd.Series("observed", index=s.index)
    flag[na & (run <= 3)] = "gap_1-3d"
    flag[na & (run > 3) & (run <= 7)] = "gap_4-7d"
    flag[na & (run > 7)] = "gap_>7d"
    return run, flag


def _write_station_series(con, long, source_id):
    """Upsert a long table (Date, station_code, pm25[, source_id]) with gap flags per station."""
    long = long.assign(source_id=long.get("source_id", source_id))
    rows = []
    for code, g in long.sort_values("Date").groupby("station_code"):
        g = g.set_index("Date")
        first = g["pm25"].first_valid_index()
        if first is None:
            continue
        g = g.loc[first:]                                        # nothing before the first reading
        full = pd.date_range(g.index.min(), g.index.max())
        g = g.reindex(full)
        g["source_id"] = g["source_id"].ffill().bfill()
        run, flag = gap_flags(g["pm25"])
        rows += [(code, d.strftime("%Y-%m-%d"), None if pd.isna(v) else round(float(v), 1),
                  int(n), f, int(s)) for d, v, n, f, s in zip(full, g["pm25"], run, flag, g["source_id"])]
        con.execute("UPDATE station SET first_valid=? WHERE station_code=?",
                    (first.strftime("%Y-%m-%d"), code))
    con.executemany("INSERT OR REPLACE INTO pm25_daily (station_code, obs_date, pm25, gap_len, flag, "
                    "source_id) VALUES (?,?,?,?,?,?)", rows)
    con.execute("DELETE FROM pm25_daily WHERE obs_date < (SELECT first_valid FROM station s "
                "WHERE s.station_code = pm25_daily.station_code)")


def add_xlsx(path, detail, note=None, db=config.DB, backup=True, rename=None, drop=None):
    """Add daily PM2.5 from a PCD Excel file without deleting other years.

    rename: column renames, e.g. {"70T**": "70T"} (relocated site); drop: columns to ignore."""
    path = Path(path)
    sheet, d = read_pcd_xlsx(path)
    if drop:
        d = d.drop(columns=[c.upper() for c in drop], errors="ignore")
    if rename:
        d = d.rename(columns={k.upper(): v.upper() for k, v in rename.items()})
    con = sqlite3.connect(db)
    codes = [r[0] for r in con.execute("SELECT station_code FROM station")]
    have = [c for c in codes if c in d.columns]
    if not have:
        raise ValueError("the file has none of the stations in the database")
    if backup:
        shutil.copy(db, Path(db).with_name(f"pm25_backup_{date.today():%Y%m%d}.db"))
    row = con.execute("SELECT source_id FROM data_source WHERE name='PCD-Air4Thai' AND detail=?",
                      (detail,)).fetchone()
    sid = row[0] if row else con.execute(
        "INSERT INTO data_source(name, detail, retrieved_at, note) "
        "VALUES ('PCD-Air4Thai', ?, datetime('now','localtime'), ?)",
        (detail, note or f"{path.name} (sheet {sheet})")).lastrowid
    new = d.melt(id_vars="Date", value_vars=have, var_name="station_code", value_name="pm25")
    new["pm25"] = pd.to_numeric(new["pm25"], errors="coerce")       # 'N/A' -> NaN
    new["source_id"] = sid
    old = pd.read_sql("SELECT station_code, obs_date AS Date, pm25, source_id FROM pm25_daily", con,
                      parse_dates=["Date"])
    key_new = new.set_index(["station_code", "Date"]).index
    old = old[~old.set_index(["station_code", "Date"]).index.isin(key_new)]
    _write_station_series(con, pd.concat([old, new]), sid)
    con.commit()
    con.close()
    print(f"{path.name}: {d['Date'].min().date()} to {d['Date'].max().date()}, "
          f"{len(have)}/{len(codes)} stations")
    return summary(db)


def summary(db=config.DB):
    con = sqlite3.connect(db)
    s = pd.read_sql("SELECT station_code, MIN(obs_date) AS first, MAX(obs_date) AS last, "
                    "COUNT(*) AS n_days, COUNT(pm25) AS n_valid FROM pm25_daily GROUP BY station_code", con)
    con.close()
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create", help="build a new database from a long CSV")
    c.add_argument("--csv", required=True)
    a = sub.add_parser("add", help="add a PCD Excel file")
    a.add_argument("xlsx")
    a.add_argument("--detail", required=True, help='e.g. "PM2.5 daily 2020"')
    a.add_argument("--rename", nargs="*", default=[], help="e.g. 70T**=70T")
    a.add_argument("--drop", nargs="*", default=[], help="e.g. 70T*")
    args = ap.parse_args()
    if args.cmd == "create":
        print(create_database(args.csv).to_string(index=False))
    else:
        rn = dict(x.split("=", 1) for x in args.rename)
        print(add_xlsx(args.xlsx, args.detail, rename=rn, drop=args.drop).to_string(index=False))
