"""Study-area map: the 17 PCD stations, the five fire rings around one station, country borders and the
mean haze-season (January-April) density of VIIRS active-fire detections, 2019-2026.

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
from matplotlib import patheffects  # noqa: E402
import pandas as pd              # noqa: E402
import requests                  # noqa: E402

from common import config        # noqa: E402
import database as dbs           # noqa: E402

NE_URL = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/"
          "geojson/ne_10m_admin_0_countries.geojson")
NE_FILE = config.DATA / "raw" / "naturalearth" / "ne_10m_admin_0_countries.geojson"
OUT = config.RESULTS / "figures"
EXTENT = (93.5, 105.0, 12.5, 24.5)                  # lon_min, lon_max, lat_min, lat_max
LABEL = {"Thailand": (99.9, 15.4), "Myanmar": (95.6, 23.3), "Laos": (102.5, 20.75),
         "China": (101.2, 23.9), "Vietnam": (104.25, 21.9)}   # Cambodia lies under the fire legend
HALO = [patheffects.withStroke(linewidth=1.5, foreground="white")]   # keeps labels readable over the fire layer
RING_STATION, RING_NAME = "57T", "Chiang Rai"       # rings drawn around this station only
RINGS_KM = [25, 50, 100, 200, 400]
FIRE_YEARS, FIRE_MONTHS, FIRE_RES = range(2019, 2027), (1, 2, 3, 4), 0.5   # haze seasons, grid (deg)
FIRE_LEVELS = [10, 25, 50, 75]                       # detections per 100 km2 and season (class edges)
FIRE_COLOURS = ["#fde4c8", "#f9b98a", "#ef8a4f", "#cf5a26"]
FIRE_SMOOTH_RES, FIRE_SIGMA = 0.05, 0.15             # display grid and Gaussian smoothing (deg)
PALETTE = dict(fire="#D55E00", other="#e6e6e6", thailand="#f3efe6", border="#3d3d3d", ring="#5b2a86",
               station="#1f4e79", station_edge="white", label="#2b2b2b", sea="#e8f1f8", size=18)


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


def fire_density(raw=None, years=FIRE_YEARS, months=FIRE_MONTHS, res=FIRE_RES):
    """Mean number of VIIRS detections per grid cell and haze season (same filters as hotspot.py);
    drawn as smoothed classes of detections per 100 km2.
    Returns (lon_edges, lat_edges, density) or None if no FIRMS files are present."""
    import hotspot as hs
    files = hs.list_files(raw or hs.RAW)
    if not files:
        return None
    d = pd.concat([hs.read_firms(p, c) for p, y, c in files if y in years], ignore_index=True)
    d = d.drop_duplicates(["latitude", "longitude", "acq_dt"])
    t = pd.to_datetime(d.obs_date)
    d = d[t.dt.month.isin(months) & t.dt.year.isin(years)]
    xe = np.arange(EXTENT[0], EXTENT[1] + res / 2, res)
    ye = np.arange(EXTENT[2], EXTENT[3] + res / 2, res)
    H, _, _ = np.histogram2d(d.longitude, d.latitude, bins=[xe, ye])
    n_seasons = pd.to_datetime(d.obs_date).dt.year.nunique()
    print(f"fire density: {len(d):,} detections, {n_seasons} haze seasons")
    return xe, ye, H.T / n_seasons


def draw(st, out=OUT, ne=None, pal=None, name="fig_study_area", dens=None):
    """st: DataFrame with station_code, latitude, longitude; dens: output of fire_density() or None."""
    ne = ne or borders()
    pal = {**PALETTE, **(pal or {})}
    fig, ax = plt.subplots(figsize=(5.2, 5.2))     # printed size (about the text width)
    ax.set_facecolor(pal["sea"])
    for f in ne["features"]:
        country = f["properties"].get("NAME") or f["properties"].get("ADMIN")
        th = country == "Thailand"
        for poly in polygons(f["geometry"]):
            x, y = np.array(poly[0]).T
            if x.max() < EXTENT[0] - 5 or x.min() > EXTENT[1] + 5 or y.max() < EXTENT[2] - 5 or y.min() > EXTENT[3] + 5:
                continue
            ax.fill(x, y, color=pal["thailand"] if th else pal["other"], zorder=0)
            ax.plot(x, y, color=pal["border"], lw=0.75, zorder=1)
    if dens is not None:                             # smoothed classes of fire density (per 100 km2)
        from matplotlib.patches import Patch
        xe, ye, D = dens
        xc, yc = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2
        res = xe[1] - xe[0]
        area = (res * 111.32) ** 2 * np.cos(np.radians(yc))[:, None]       # km2 per cell
        P = D / area * 100
        levels, colours = FIRE_LEVELS, FIRE_COLOURS
        from scipy.ndimage import gaussian_filter, zoom
        f = max(1, int(round(res / FIRE_SMOOTH_RES)))          # resample to a fine grid and smooth, so the
        Pp = np.pad(P, 1, mode="edge")                          # one extra cell on each side, so the shading
        Ps = gaussian_filter(np.clip(zoom(Pp, f, order=3), 0, None), sigma=FIRE_SIGMA / FIRE_SMOOTH_RES)
        xs = np.linspace(xc[0] - res, xc[-1] + res, Ps.shape[1])  # reaches the map frame (clipped by the axes)
        ys = np.linspace(yc[0] - res, yc[-1] + res, Ps.shape[0])  # class boundaries are curves, not cell edges
        ax.contourf(xs, ys, Ps, levels=levels + [np.inf], colors=colours, alpha=0.9, zorder=0.5)
        labels = [f"{a}–{b}" for a, b in zip(levels[:-1], levels[1:])] + [f"> {levels[-1]}"]
        handles = [Patch(facecolor=c, alpha=0.9, edgecolor="none") for c in colours]
        leg = ax.legend(handles[::-1], labels[::-1], loc="lower right", fontsize=7, frameon=True,
                        title="Fire detections per\n100 km² and season", title_fontsize=6.5, framealpha=1,
                        handlelength=1.2, borderpad=0.5)
        leg.get_title().set_multialignment("center")
        leg.set_zorder(10)
        ax.add_artist(leg)
    for country, (x, y) in LABEL.items():
        ax.text(x, y, country.upper(), ha="center", va="center", fontsize=7.5, color=pal["label"],
                fontweight="bold", fontstretch="expanded", zorder=2,
                path_effects=HALO)

    r = st[st.station_code == RING_STATION].iloc[0]
    for km in RINGS_KM:
        x, y = circle(r.latitude, r.longitude, km)
        solid = km == 400
        ax.plot(x, y, color=pal["ring"], lw=1.1 if solid else 1.0, ls="-" if solid else (0, (4, 2)), zorder=3)
    for km in (200, 400):                            # labels on the north-west side (over Myanmar)
        x, y = circle(r.latitude, r.longitude, km)
        ax.text(x[157], y[157], f"{km} km", color=pal["ring"], fontsize=6.5, ha="right", va="bottom", zorder=4,
                fontweight="bold", fontstretch="expanded", path_effects=HALO)

    ax.scatter(st.longitude, st.latitude, s=pal["size"], marker="o", color=pal["station"],
               edgecolor=pal["station_edge"], lw=0.35,
               zorder=5, label=f"PCD station (n = {len(st)})")
    ax.plot([], [], color=pal["ring"], lw=1.0, ls=(0, (4, 2)), label=f"Fire rings 25–200 km ({RING_NAME})")
    ax.plot([], [], color=pal["ring"], lw=1.1, label="Outer ring, 400 km")
    ax.legend(loc="lower left", fontsize=7.5, framealpha=1, frameon=True).set_zorder(10)

    ax.set_xlim(EXTENT[:2])
    ax.set_ylim(EXTENT[2:])
    ax.set_aspect(1 / math.cos(math.radians(18.5)))
    ax.set_xticks(range(94, 106, 2))
    ax.set_yticks(range(14, 25, 2))
    ax.set_xticklabels([f"{v}°E" for v in range(94, 106, 2)], fontsize=7.5)
    ax.set_yticklabels([f"{v}°N" for v in range(14, 25, 2)], fontsize=7.5)
    ax.tick_params(length=2)
    out.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close()
    print("written:", out / f"{name}.png")


DENS_FILE = OUT / "fire_density.npz"      # cached grid, so the map can be redrawn without the FIRMS files


def main(db):
    con = dbs.connect(db)
    st = pd.read_sql("SELECT station_code, latitude, longitude FROM station", con)
    con.close()
    if DENS_FILE.exists():
        z = np.load(DENS_FILE)
        dens = (z["xe"], z["ye"], z["d"])
    else:
        dens = fire_density()
        if dens is not None:
            OUT.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(DENS_FILE, xe=dens[0], ye=dens[1], d=dens[2])
    draw(st, dens=dens)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default=str(config.DB))
    main(ap.parse_args().db)
