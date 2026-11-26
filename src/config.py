"""Study period, data splits and project paths. Every script and notebook imports from here."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DB = DATA / "pm25.db"
RESULTS = ROOT / "results"

# Study period (target dates). Days before STUDY_START are used only as lag inputs.
STUDY_START = "2019-01-01"
STUDY_END = "2026-06-30"
LAG_WARMUP_START = "2018-10-01"

# Splits by target date
TRAIN = ("2019-01-01", "2024-12-31")
VALID = ("2025-01-01", "2025-12-31")
TEST = ("2026-01-01", "2026-06-30")          # untouched until the final test

# Expanding-window walk-forward folds: (last training year, test year)
WALK_FORWARD = [(2021, 2022), (2022, 2023), (2023, 2024), (2024, 2025)]

HORIZONS = [1, 3, 7]                          # forecast lead times (days)
THRESHOLD = 37.5                              # Thai 24-h PM2.5 standard (µg/m³)
HAZE_MONTHS = [1, 2, 3, 4]                    # January–April

# Output locations
OUT = {
    "walkforward": RESULTS / "walkforward",   # main factorial experiment
    "legacy": RESULTS / "legacy",             # same models without the new predictors
    "sensitivity": RESULTS / "sensitivity",   # log-fire, departure targets, combination weights
    "tuning": RESULTS / "tuning",             # hyperparameter search
    "final_test": RESULTS / "final_test",     # one-off evaluation on the 2026 test period
    "shap": RESULTS / "shap",                 # feature importance
}
FINAL_SELECTED = ROOT / "experiments" / "final_selected.csv"   # locked configuration

STATION_NOTES = {
    "70T": "Relocated in 2019; only the new site (from 2019-07-01) is used",
    "86T": "Starts 2021-01-01",
    "92T": "Starts 2021-06-23",
}


def split_name(dates):
    """Label each date as train / valid / test / warmup / out."""
    d = pd.to_datetime(pd.Series(dates))
    out = pd.Series("out", index=d.index)
    out[(d >= LAG_WARMUP_START) & (d < STUDY_START)] = "warmup"
    for name, (a, b) in (("train", TRAIN), ("valid", VALID), ("test", TEST)):
        out[(d >= a) & (d <= b)] = name
    return out.values
