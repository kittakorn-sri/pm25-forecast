"""Database schema (weather, hotspot, ENSO tables), the training views, and small helpers."""
import sqlite3

import config

# ---------------------------------------------------------------- weather
WEATHER_COLS = ["temp_avg", "temp_min", "temp_max", "temp_range", "dewpoint_avg",
                "humidity_avg", "wind_avg", "wind_dir", "gust_max", "rain_sum",
                "pressure_avg", "cloud_avg", "blh_avg", "blh_min", "blh_max",
                "radiation_sum", "soil_moisture_avg"]

# ---------------------------------------------------------------- hotspots
# Non-overlapping rings around each station: r25 = 0–25, r50 = 25–50, r100 = 50–100,
# r200 = 100–200 and r400 = 200–400 km.
HOTSPOT_RINGS = [25, 50, 100, 200, 400]
HOTSPOT_COUNTRIES = {"th": "Thailand", "mm": "Myanmar", "la": "Laos",
                     "cn": "China", "vn": "Vietnam", "kh": "Cambodia"}
# n_r{ring}_{country}: detections; frp_r{ring}: fire radiative power (MW);
# up_r{ring}: upwind-weighted count, sum of max(0, cos(bearing to fire - wind-from direction))
HOTSPOT_COLS = ([f"n_r{r}_{c}" for r in HOTSPOT_RINGS for c in HOTSPOT_COUNTRIES]
                + [f"frp_r{r}" for r in HOTSPOT_RINGS]
                + [f"up_r{r}" for r in HOTSPOT_RINGS])
HOTSPOT_TABLE_SQL = ("CREATE TABLE IF NOT EXISTS hotspot_daily (\n"
                     "  station_code TEXT NOT NULL REFERENCES station(station_code),\n"
                     "  obs_date TEXT NOT NULL,\n"
                     + "".join(f"  {c} {'INTEGER' if c.startswith('n_') else 'REAL'},\n" for c in HOTSPOT_COLS)
                     + "  source_id INTEGER,\n  PRIMARY KEY (station_code, obs_date))")

_sum = " + ".join
_foreign = [c for c in HOTSPOT_COUNTRIES if c != "th"]
HOTSPOT_VIEW_SQL = ("CREATE VIEW v_hotspot_wide AS\nSELECT station_code, obs_date,\n"
    + ",\n".join(
        f"  {_sum(f'n_r{r}_{c}' for c in HOTSPOT_COUNTRIES)} AS hs_r{r},\n"
        f"  frp_r{r},\n"
        f"  up_r{r} AS hsup_r{r},\n"
        f"  {_sum(f'n_r{r}_{c}' for c in _foreign)} AS hs_r{r}_foreign"
        for r in HOTSPOT_RINGS)
    + ",\n" + ",\n".join(
        f"  {_sum(f'n_r{r}_{c}' for r in HOTSPOT_RINGS)} AS hs400_{c}" for c in HOTSPOT_COUNTRIES)
    + "\nFROM hotspot_daily")
HOTSPOT_VIEW_COLS = ([x for r in HOTSPOT_RINGS for x in (f"hs_r{r}", f"frp_r{r}", f"hsup_r{r}", f"hs_r{r}_foreign")]
                     + [f"hs400_{c}" for c in HOTSPOT_COUNTRIES])

# ---------------------------------------------------------------- training view
TRAINING_VIEW_SQL = """
CREATE VIEW v_training AS
SELECT p.station_code, s.station_name, s.province, s.subregion, p.obs_date, p.pm25, p.flag,
       """ + ", ".join(f"w.{c}" for c in WEATHER_COLS) + """,
       """ + ", ".join(f"h.{c}" for c in HOTSPOT_VIEW_COLS) + """,
       e.oni
FROM pm25_daily p JOIN station s USING (station_code)
LEFT JOIN weather_daily w ON w.station_code = p.station_code
 AND w.obs_date = p.obs_date AND w.is_forecast = 0
LEFT JOIN v_hotspot_wide h ON h.station_code = p.station_code AND h.obs_date = p.obs_date
LEFT JOIN enso_monthly e ON e.year = CAST(strftime('%Y', p.obs_date) AS INTEGER)
 AND e.month = CAST(strftime('%m', p.obs_date) AS INTEGER)
"""


def connect(db=config.DB):
    return sqlite3.connect(db)


def ensure_schema(con):
    """Create missing tables and columns, then rebuild the views."""
    have = {r[1] for r in con.execute("PRAGMA table_info(weather_daily)")}
    for c in WEATHER_COLS:
        if c not in have:
            con.execute(f"ALTER TABLE weather_daily ADD COLUMN {c} REAL")
    con.execute(HOTSPOT_TABLE_SQL)
    have = {r[1] for r in con.execute("PRAGMA table_info(hotspot_daily)")}
    for c in HOTSPOT_COLS:
        if c not in have:
            con.execute(f"ALTER TABLE hotspot_daily ADD COLUMN {c} REAL")
    con.execute("""CREATE TABLE IF NOT EXISTS enso_monthly (
  year INTEGER NOT NULL, month INTEGER NOT NULL, oni REAL,
  source_id INTEGER, PRIMARY KEY (year, month))""")
    con.execute("DROP VIEW IF EXISTS v_training")
    con.execute("DROP VIEW IF EXISTS v_hotspot_wide")
    con.execute(HOTSPOT_VIEW_SQL)
    con.execute(TRAINING_VIEW_SQL)
    con.commit()


def get_source_id(con, name, detail, note=None):
    """Id of a data_source row (created if missing; retrieval time refreshed)."""
    row = con.execute("SELECT source_id FROM data_source WHERE name=? AND detail=?",
                      (name, detail)).fetchone()
    if row:
        con.execute("UPDATE data_source SET retrieved_at=datetime('now','localtime') "
                    "WHERE source_id=?", (row[0],))
        return row[0]
    return con.execute("INSERT INTO data_source(name, detail, retrieved_at, note) "
                       "VALUES (?,?,datetime('now','localtime'),?)", (name, detail, note)).lastrowid


def station_coords(con):
    rows = con.execute("SELECT station_code, latitude, longitude FROM station "
                       "ORDER BY station_code").fetchall()
    return {c: (la, lo) for c, la, lo in rows}


def update_station_coords(con, coords):
    for code, (lat, lon) in coords.items():
        con.execute("UPDATE station SET latitude=?, longitude=? WHERE station_code=?", (lat, lon, code))
    con.commit()
