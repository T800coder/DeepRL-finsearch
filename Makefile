# Run from repository root inside the project venv.
PY ?= .venv/bin/python

.PHONY: setup test test-fast lint typecheck probe fetch-data fetch-stage2 baselines eval-agents ablations report verify-report

setup:
	/opt/homebrew/bin/python3 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[data,rl,baselines,dev]"
	$(PY) -m pip install "lightgbm>=4.5" || echo "lightgbm optional install skipped; HistGradientBoosting fallback active"
	$(PY) -m pip freeze --exclude-editable > requirements-lock.txt

test:
	$(PY) -m pytest -m "not live"

test-fast:
	$(PY) -m pytest -m "not live and not slow"

lint:
	$(PY) -m ruff check src tests

typecheck:
	$(PY) -m mypy src

probe:
	$(PY) -m finrl.probe

fetch-data:
	$(PY) -m finrl.cli fetch-data

fetch-stage2:
	$(PY) -m finrl.cli fetch-stage2

baselines:
	$(PY) -m finrl.cli baselines

eval-agents:
	$(PY) -m finrl.cli eval-agents

ablations:
	$(PY) -m finrl.cli ablations

report:
	$(PY) -m finrl.cli report

verify-report:
	$(PY) -m finrl.cli report --verify-only
