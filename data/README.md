# Data

Raw data and the database (`pm25.db`) are not included. Place the files as below and build the database with
`notebooks/01_build_database.ipynb`.

```
data/
  stations_pcd_north17.csv    17 PCD stations (code, subdistrict, province, subregion, site); included
  pm25.db                     SQLite database built by the notebook (not tracked)
  raw/
    pcd_pm25/                 PCD daily PM2.5 Excel files
    openmeteo/                cache of Open-Meteo responses (written automatically)
    cds/                      ERA5 boundary-layer height NetCDF files (written automatically)
    firms/                    FIRMS yearly country CSV files
```

## PM2.5 (Pollution Control Department, Thailand)

Daily mean PM2.5 (µg/m³) for stations 35T, 36T, 37T, 38T, 39T, 40T, 57T, 58T, 67T, 68T, 69T, 70T, 73T, 75T,
76T, 86T and 92T.
- Recent years can be downloaded from the historical-data section of the Air4Thai website
  (air4thai.pcd.go.th).
- Earlier years (2016–2020) were obtained by a formal data request to the Pollution Control Department.

The data may not be redistributed, so they are not part of this repository. Each Excel file needs a sheet
with a `Date` column and one column per station code. Station 70T was relocated in 2019; only the new site
(from 1 July 2019) is used.

## Meteorology (Open-Meteo archive of ERA5 / ERA5-Land)

Downloaded automatically by `src/weather.py` (no key required). Station coordinates are taken from the
Air4Thai station API by `weather.fetch_air4thai_coords`.

## Boundary-layer height gap (Copernicus Climate Data Store)

The Open-Meteo archive has no ERA5 boundary-layer height for 2 January – 30 June 2024. `src/fill_blh.py`
downloads it from the CDS (dataset `reanalysis-era5-single-levels`). It needs a free CDS account and the
API key in `~/.cdsapirc` in your home directory. Do not copy this file into the repository.

## Active fires (NASA FIRMS)

Download the VIIRS S-NPP yearly files for Thailand, Myanmar, Lao PDR, China, Vietnam and Cambodia from
FIRMS → Download → Yearly summary by country (firms.modaps.eosdis.nasa.gov), and save them as
`viirs-snpp_{year}_{country}.csv`, e.g. `viirs-snpp_2025_Thailand.csv`. For the current year use the FIRMS
archive download; if both archive and near-real-time files exist, name them `..._archive.csv` and
`..._nrt.csv` (duplicates are removed). A FIRMS MAP_KEY is only needed for the API; keep it out of the
repository.

## ENSO (NOAA CPC)

The Oceanic Niño Index is downloaded automatically by `hotspot.run_enso()`.
