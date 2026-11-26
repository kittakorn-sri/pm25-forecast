# Reproduce the study:  make setup && make database (interactive, see notebooks/01) && make all
PY ?= python
DB ?= data/pm25.db
ARGS ?=

.PHONY: setup walkforward legacy sensitivity tuning final shap figures report all

setup:            ## install dependencies into the current environment
	$(PY) -m pip install -r requirements.txt

walkforward:      ## main experiment, 2022-2025 folds (several hours on 16 cores)
	$(PY) -u experiments/run_walkforward.py --db $(DB) $(ARGS)

legacy:           ## sensitivity (i): earlier predictor set
	$(PY) -u experiments/run_walkforward.py --legacy --db $(DB) $(ARGS)

sensitivity:      ## sensitivity (iv), (v), (viii); needs walkforward
	$(PY) -u experiments/run_sensitivity.py --db $(DB) $(ARGS)

tuning:           ## sensitivity (vii): Optuna
	$(PY) -u experiments/run_tuning.py --db $(DB) $(ARGS)

final:            ## one-off evaluation on January-June 2026
	$(PY) -u experiments/run_final_test.py --db $(DB) $(ARGS)

shap:             ## feature importance (validation 2025 and test 2026)
	$(PY) -u experiments/run_shap.py --db $(DB) $(ARGS)

figures:          ## paper figures as PDF (map + SHAP bar charts) -> results/figures/
	$(PY) experiments/paper_figures.py --db $(DB)

report:           ## results/REPORT.md
	$(PY) experiments/make_report.py

all: walkforward legacy sensitivity tuning final shap figures report
