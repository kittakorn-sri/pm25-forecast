# Explainable multi-horizon PM2.5 forecasting in northern Thailand

Code for the paper *Explainable multi-horizon PM2.5 forecasting in northern Thailand: the role of regional
and upwind biomass burning* (K. Sriwanna, submitted to *Remote Sensing Applications: Society and Environment*).

Daily PM2.5 is forecast at 17 Pollution Control Department (PCD) stations 1, 3 and 7 days ahead from
information available at issue time: lagged PM2.5, ERA5 / ERA5-Land meteorology, VIIRS active-fire counts
in five rings up to 400 km, a wind-weighted upwind-fire index, and the ENSO index. The final forecast is
the average of a ridge regression and a tree model (LightGBM at 1 day, XGBoost at 3 days, random forest at
7 days). Models are compared with expanding-window walk-forward validation (2022–2025) and evaluated once
on January–June 2026. Predictor importance is reported with SHAP values aggregated to 21 concepts.

## Repository layout

```
src/                     library code
  config.py              study period, splits, lead times, output folders
  pm25_data.py           PCD PM2.5 -> SQLite (create / add Excel files)
  database.py            schema of the weather, fire and ENSO tables; the v_training view
  weather.py             ERA5 / ERA5-Land from the Open-Meteo archive -> daily weather
  fill_blh.py            fills a 2024 gap in boundary-layer height from the Copernicus CDS
  hotspot.py             NASA FIRMS fire counts by ring, country and upwind sector; NOAA ONI
  features.py            127 predictors, walk-forward folds, concept mapping for SHAP
  models.py              models, metrics, target/loss variants
  evaluate.py            Diebold–Mariano test (HLN correction, Newey–West variance)
  explain.py             SHAP for ridge and tree models, concept-level importance
  cpu.py                 CPU / memory limits inside containers
experiments/             command-line scripts (each is resumable)
  run_walkforward.py     main factorial experiment; --legacy for the earlier predictor set
  run_sensitivity.py     log fire predictors, departure targets, no country-level fire counts
  run_tuning.py          Optuna tuning of the ensemble members
  final_selected.csv     the locked configuration used for the test period
  run_final_test.py      one-off evaluation on January–June 2026
  run_shap.py            feature importance (validation 2025 and test 2026)
  paper_figures.py       paper figures as vector PDF (study-area map, SHAP bar charts)
  make_map.py            study-area map (Natural Earth borders, downloaded once)
  make_report.py         collects everything into results/REPORT.md
  migrate_results.py     copies results of the earlier notebook-based code into this layout
notebooks/
  01_build_database.ipynb   download and assemble the data, step by step
data/                    station list; raw data and the database are not included (see data/README.md)
results/                 written by the experiments (REPORT.md and figures are tracked)
```

## Setup

Python 3.11 or later (required by the pinned NumPy and pandas versions). The results in the paper were
produced with Python 3.13.14 and the library versions pinned in `requirements.txt`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 1. Data

The PM2.5 data are not included (download them from Air4Thai); `data/README.md` explains how to obtain every source.
Build the database with `notebooks/01_build_database.ipynb` (PM2.5 → coordinates → weather → BLH gap fill
→ fires → ONI). The result is `data/pm25.db`. The study-area map (Fig. 2) also needs the FIRMS country
files in `data/raw/firms/` (the fire-density grid is then cached in `results/figures/fire_density.npz`).

Credentials: `fill_blh.py` reads the Copernicus CDS key from `~/.cdsapirc`. Keep that file in your home
directory; never copy it or any other key into the repository.

## 2. Experiments

```bash
make walkforward     # main experiment            -> results/walkforward/
make legacy          # sensitivity (i)            -> results/legacy/
make sensitivity     # sensitivity (iv), (v), (viii) -> results/sensitivity/
make tuning          # sensitivity (vii)          -> results/tuning/
make final           # test period, run once      -> results/final_test/
make shap            # feature importance         -> results/shap/
make figures         # paper figures (PDF)        -> results/figures/
make report          # -> results/REPORT.md
```

`ARGS` passes options to a script, e.g. `make walkforward ARGS="--horizons 1 --models ridge lgbm"`.
Long runs can be started in the background and restarted at any time; finished runs are skipped:

```bash
nohup python -u experiments/run_walkforward.py > results/walkforward.log 2>&1 &
tail -f results/walkforward.log
```

Run time on 16 cores is roughly: walk-forward 3–5 h, legacy 1 h, sensitivity 1 h, tuning 6–10 h,
final test 10 min, SHAP 1–2 h. Thread use follows the container's CPU limit (`PM25_THREADS` overrides it;
`PM25_SHAP_JOBS` limits the processes used for random-forest SHAP).

## 3. Results

`results/REPORT.md` lists, for each lead time:

1. walk-forward RMSE (mean ± SD of four folds), skill against persistence, haze-season scores, POD/FAR/CSI
   and Diebold–Mariano tests of the ensemble;
2. the sensitivity experiments (i)–(viii) of the paper as % RMSE change with DM tests;
3. the test-period scores and DM tests;
4. concept-level and coarse SHAP importance, haze vs non-haze magnitudes, and figures.

Main walk-forward result (RMSE, µg/m³): ensemble 7.49 / 13.47 / 16.75 at 1 / 3 / 7 days, against
persistence 9.09 / 16.19 / 20.55. On the test period the ensemble reduced RMSE relative to persistence by
17 %, 26 % and 26 %.

### Results from the earlier code

Results produced with the earlier notebooks (`results/05b_*`, `05c_*`, `05d_*`, `06_*`, `07_*`) can be
copied into this layout instead of being recomputed:

```bash
python experiments/migrate_results.py /path/to/old/results
python experiments/make_report.py
```

| Earlier | This repository |
|---|---|
| `05b_metrics.csv`, `05b_preds/` | `results/walkforward/` |
| `05c_metrics.csv`, `05c_preds/` | `results/sensitivity/` |
| `05d_*` | `results/tuning/` |
| `07_test_metrics.csv`, `07_test_preds/` | `results/final_test/` |
| `06_*.csv`, `figs/06_*.png` | `results/shap/` |
| `05_*` (earlier predictor set) | rerun `make legacy` |

## Data sources

| Data | Source | Licence / access |
|---|---|---|
| Daily PM2.5, 17 stations | Pollution Control Department, Thailand (Air4Thai) | free download from the Air4Thai website; not redistributed here |
| Meteorology | ERA5 and ERA5-Land (Hersbach et al., 2023; Muñoz Sabater, 2019) via Open-Meteo (Zippenfenig, 2023) | CC BY 4.0 |
| Boundary-layer height 2024 gap | ERA5 single levels, Copernicus Climate Data Store | free account |
| Active fires | NASA FIRMS, VIIRS S-NPP 375 m (VNP14IMG) | free; MAP_KEY not needed for country files |
| ENSO | NOAA CPC Oceanic Niño Index | public domain |

## Citation

If you use this code, please cite the paper (reference to be added on publication).

## Licence

MIT (see `LICENSE`). The licence covers the code only, not the data.
