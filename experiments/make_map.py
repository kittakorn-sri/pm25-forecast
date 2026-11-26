"""Study-area map: the 17 PCD stations, the five fire rings around one station, and country borders.

Country borders come from Natural Earth (1:10m admin-0, public domain; the coarser 1:50m borders place the Mae Sai station 73T in Myanmar); the GeoJSON file is downloaded
once into data/raw/naturalearth/. Station coordinates are read from the database.
    python experiments/make_map.py            -> results/figures/fig_study_area.png (and .pdf)
"""
import argparse
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
import numpy as np               # noqa: E402
import pandas as pd              # noqa: E402
import requests                  # noqa: E402

from common import config        # noqa: E402
import database as dbs           # noqa: E402

NE_URL = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/"
          "geojson/ne_10m_admin_0_countries.geojson")
NE_FILE = config.DATA / "raw" / "naturalearth" / "ne_10m_admin_0_countries.geojson"
OUT = config.RESULTS / "figures"
EXTENT = (93.5, 105.5, 12.5, 24.5)                  # lon_min, lon_max, lat_min, lat_max
LABEL = {"Thailand": (100.9, 15.2), "Myanmar": (95.6, 23.3), "Laos": (103.7, 18.9),
         "China": (101.2, 23.9), "Vietnam": (104.6, 21.6), "Cambodia": (104.4, 13.0)}
RING_STATION = "35T"                                 # Chiang Mai: rings drawn around this station
RINGS_KM = [25, 50, 100, 200, 400]
PALETTE = dict(other="#e6e6e6", thailand="#f3efe6", border="#7a7a7a", ring="#c0392b",
               station="#1f4e79", station_edge="white", label="#555555", sea="#e8f1f8", size=38)


def borders():
    if not NE_FILE.exists():
        NE_FILE.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(NE_URL, timeout=120)
        r.raise_for_status()
        NE_FILE.write_bytes(r.content)
    return json.loads(NE_FILE.read_text(encoding="utf-8"))


def polygons(geom):
    if geom["type"] == "Polygon":
        return [geom["coordinates"]]
    if geom["type"] == "MultiPolygon":
        return geom["coordinates"]
    return []


def circle(lat, lon, km, n=180):
    """Geodesic circle of radius km around (lat, lon)."""
    d = km / 6371.0
    la, lo = math.radians(lat), math.radians(lon)
    b = np.linspace(0, 2 * np.pi, n)
    lat2 = np.arcsin(np.sin(la) * np.cos(d) + np.cos(la) * np.sin(d) * np.cos(b))
    lon2 = lo + np.arctan2(np.sin(b) * np.sin(d) * np.cos(la), np.cos(d) - np.sin(la) * np.sin(lat2))
    return np.degrees(lon2), np.degrees(lat2)


def draw(st, out=OUT, ne=None, pal=None, name="fig_study_area"):
    """st: DataFrame with station_code, latitude, longitude."""
    ne = ne or borders()
    pal = {**PALETTE, **(pal or {})}
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    ax.set_facecolor(pal["sea"])
    for f in ne["features"]:
        country = f["properties"].get("NAME") or f["properties"].get("ADMIN")
        th = country == "Thailand"
        for poly in polygons(f["geometry"]):
            x, y = np.array(poly[0]).T
            if x.max() < EXTENT[0] - 5 or x.min() > EXTENT[1] + 5 or y.max() < EXTENT[2] - 5 or y.min() > EXTENT[3] + 5:
                continue
            ax.fill(x, y, color=pal["thailand"] if th else pal["other"], zorder=0)
            ax.plot(x, y, color=pal["border"], lw=0.6, zorder=1)
    for country, (x, y) in LABEL.items():
        ax.text(x, y, country, ha="center", va="center", fontsize=9, color=pal["label"], style="italic", zorder=2)

    r = st[st.station_code == RING_STATION].iloc[0]
    for km in RINGS_KM:
        x, y = circle(r.latitude, r.longitude, km)
        ax.plot(x, y, color=pal["ring"], lw=0.9, ls="-" if km == 400 else "--", zorder=3)
    for km in (200, 400):                            # labels on the north-west side (over Myanmar)
        x, y = circle(r.latitude, r.longitude, km)
        ax.text(x[157], y[157], f"{km} km", color=pal["ring"], fontsize=8, ha="right", va="bottom", zorder=4)

    ax.scatter(st.longitude, st.latitude, s=pal["size"], marker="o", color=pal["station"],
               edgecolor=pal["station_edge"], lw=0.8,
               zorder=5, label=f"PCD station (n = {len(st)})")
    ax.plot([], [], color=pal["ring"], lw=0.9, ls="--", label="Fire rings 25–200 km (Chiang Mai)")
    ax.plot([], [], color=pal["ring"], lw=0.9, label="Outer ring, 400 km")
    ax.legend(loc="lower left", fontsize=8, frameon=True)

    ax.set_xlim(EXTENT[:2])
    ax.set_ylim(EXTENT[2:])
    ax.set_aspect(1 / math.cos(math.radians(18.5)))
    ax.set_xticks(range(94, 106, 2))
    ax.set_yticks(range(14, 25, 2))
    ax.set_xticklabels([f"{v}°E" for v in range(94, 106, 2)], fontsize=8)
    ax.set_yticklabels([f"{v}°N" for v in range(14, 25, 2)], fontsize=8)
    ax.tick_params(length=2)
    out.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close()
    print("written:", out / f"{name}.png")


def main(db):
    con = dbs.connect(db)
    st = pd.read_sql("SELECT station_code, latitude, longitude FROM station", con)
    con.close()
    draw(st)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default=str(config.DB))
    main(ap.parse_args().db)
